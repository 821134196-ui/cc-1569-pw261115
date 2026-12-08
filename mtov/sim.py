"""Synthetic network simulation.

:class:`Simulator` owns the live forwarders, injects frames from tenant
hosts, follows tunnels to their current destination, delivers at local
egress ports and records every edge's treatment of every frame.  A
:class:`Trace` is the per-tenant ground truth used by scenarios and tests:
which path a packet actually took, which edge each hop ran on, and -- if it
was dropped -- why.

A forwarder is created lazily per live node with that node's own
:class:`CostLedger`.  Replacing a node therefore yields a genuinely fresh
forwarder with an empty table, while a retired identity still resolves to
its successor, so configuration delivered to the old identity lands on the
new instance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .edge import AttributionPolicy, Forwarder, Hop
from .model import (
    Frame,
    OVERLAY,
    Route,
    TenantId,
    fmt_addr,
)
from .plane import AccessHost, ControlPlane, Network
from .table import CostLedger

__all__ = ["Arrival", "Trace", "Simulator"]


@dataclass
class Arrival:
    host: str
    segment: str
    port: str
    frame: Frame
    tenant: Optional[TenantId]
    egress_port: str = ""

    def describe(self) -> str:
        return (
            f"{self.host}@{self.segment}:{self.port} (via {self.egress_port}) "
            f"T{self.tenant} {fmt_addr(self.frame.src)}->"
            f"{fmt_addr(self.frame.dst)}"
        )


@dataclass
class Trace:
    """Ground truth for one injection."""

    label: str
    expected_tenant: Optional[TenantId] = None
    expected_host: Optional[str] = None
    hops: List[Hop] = field(default_factory=list)
    arrivals: List[Arrival] = field(default_factory=list)
    failures: List[Tuple[str, str, str]] = field(default_factory=list)
    #: (node, destination description) for frames that left through a tunnel
    tunnels: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def dropped(self) -> bool:
        return any(f[1] == "drop" for f in self.failures)

    @property
    def quarantined(self) -> bool:
        return any(f[1] == "quarantine" for f in self.failures)

    @property
    def delivered(self) -> bool:
        return bool(self.arrivals)

    @property
    def drop_reason(self) -> Optional[str]:
        for failure in self.failures:
            if failure[1] == "drop":
                return failure[2]
        return None

    @property
    def failure_reason(self) -> Optional[str]:
        return self.failures[0][2] if self.failures else None

    @property
    def path(self) -> List[str]:
        """Node sequence, with consecutive repeats folded into one entry."""
        out: List[str] = []
        for hop in self.hops:
            if out and out[-1] == hop.node:
                continue
            out.append(hop.node)
        return out

    @property
    def hop_count(self) -> int:
        return len(self.hops)

    @property
    def delivered_to(self) -> List[str]:
        return [a.host for a in self.arrivals]

    @property
    def taken_tenants(self) -> List[Tuple[str, Optional[TenantId]]]:
        """(host, tenant) for each arrival: the per-tenant audit."""
        return [(a.host, a.tenant) for a in self.arrivals]

    def arrived_tenants(self) -> List[Optional[TenantId]]:
        return [a.tenant for a in self.arrivals]

    def attributed_at(self, node: str) -> Optional[TenantId]:
        for hop in self.hops:
            if hop.node == node and hop.action in ("ingress", "decap"):
                return hop.tenant
        return None

    @property
    def tunneled(self) -> bool:
        return bool(self.tunnels)

    def hop_lines(self) -> List[str]:
        return [h.describe() for h in self.hops]

    def describe(self) -> str:
        lines = [f"== {self.label} =="]
        lines.extend("  " + line for line in self.hop_lines())
        for failure in self.failures:
            lines.append(f"  !! {failure[0]}: {failure[1]} {failure[2]}")
        for arrival in self.arrivals:
            lines.append(f"  => {arrival.describe()}")
        if not self.arrivals and not self.failures:
            lines.append("  (no terminal event)")
        return "\n".join(lines)


class Simulator:
    """Runs frames through live forwarders over a :class:`Network`."""

    MAX_HOPS = 12

    def __init__(self, network: Network, control: ControlPlane, *,
                 strategy: str = "ingress-bound",
                 policy: Optional[AttributionPolicy] = None) -> None:
        self.network = network
        self.control = control
        self.strategy = strategy
        self.policy = policy or AttributionPolicy()
        self.ledgers: Dict[str, CostLedger] = {}
        self.forwarders: Dict[str, Forwarder] = {}
        self.traces: List[Trace] = []

    # ------------------------------------------------------------------
    # Forwarder lifecycle
    # ------------------------------------------------------------------

    def forwarder(self, node) -> Forwarder:
        """Live forwarder for ``node``; rebuilt if the instance changed."""
        existing = self.forwarders.get(node.node_id)
        if existing is not None and existing.node is node \
                and not node.retired:
            return existing
        ledger = self.ledgers.get(node.node_id)
        if ledger is None:
            ledger = self.ledgers[node.node_id] = CostLedger(self.strategy)
        forwarder = Forwarder(
            node, self.network, ledger, self.policy,
            known_tenants=set(self.control.tenants),
        )
        self.forwarders[node.node_id] = forwarder
        return forwarder

    def refresh(self) -> None:
        """Rebuild forwarders for every live node."""
        self.forwarders.clear()
        for node in self.network.nodes.values():
            if not node.retired:
                self.forwarder(node)

    def _forwarders(self) -> Dict[str, Forwarder]:
        return {nid: self.forwarder(node)
                for nid, node in self.network.nodes.items()
                if not node.retired}

    # ------------------------------------------------------------------
    # Route delivery
    # ------------------------------------------------------------------

    def install(self, routes: Sequence[Tuple[str, Route]]
                ) -> List[Tuple[Route, str]]:
        """Deliver ``(target identity, route)`` pairs in the given order.

        The target may be a retired identity: it resolves to the successor.
        """
        results = []
        for target, route in routes:
            try:
                node = self.network.resolve(target)
            except KeyError:
                results.append((route, "no-target"))
                continue
            results.append((route, self.forwarder(node).install(route)))
        return results

    def install_via_control(self, routes: Sequence[Tuple[str, Route]]
                            ) -> List[Tuple[Route, str]]:
        """Queue updates, then drain the control plane in FIFO order."""
        for target, route in routes:
            self.control.send(target, route)
        drained = self.control.drain(self._forwarders())
        return [(update.route, outcome) for update, outcome in drained]

    def deliver_late(self, target: str, route: Route) -> str:
        """Deliver one update now, to whoever serves ``target``."""
        try:
            node = self.network.resolve(target)
        except KeyError:
            return "no-target"
        return self.forwarder(node).install(route)

    # ------------------------------------------------------------------
    # Injection
    # ------------------------------------------------------------------

    def build_frame(self, host: AccessHost, dst: int, *,
                    ethertype: int = 0x0800, payload: int = 64,
                    tag: Optional[int] = None,
                    tag_status: Optional[str] = None,
                    src_mac: Optional[str] = None,
                    dst_mac: str = "00:00:00:00:00:01",
                    ttl: int = 6, meta: Optional[dict] = None) -> Frame:
        if tag_status is None:
            tag_status = "ok" if tag is not None else "no-header"
        return Frame(
            src_mac=src_mac or host.mac, dst_mac=dst_mac,
            ethertype=ethertype, payload=payload,
            src=host.overlay_addr, dst=dst, space=OVERLAY,
            tenant_tag=tag, tag_status=tag_status, ttl=ttl,
            meta=dict(meta or {}),
        )

    def inject(self, host: AccessHost, dst: int, *, label: str = "",
               expected_tenant: Optional[TenantId] = None,
               expected_host: Optional[str] = None, **frame_kw) -> Trace:
        frame = self.build_frame(host, dst, **frame_kw)
        return self.run(host, frame, label=label,
                        expected_tenant=expected_tenant,
                        expected_host=expected_host)

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run(self, host: AccessHost, frame: Frame, *, label: str = "",
            expected_tenant: Optional[TenantId] = None,
            expected_host: Optional[str] = None) -> Trace:
        trace = Trace(
            label=label or f"{host.name}->{fmt_addr(frame.dst)}",
            expected_tenant=expected_tenant, expected_host=expected_host,
        )
        self.traces.append(trace)

        served = self.network.edge_serving_host(host)
        if served is None:
            trace.failures.append((host.name, "drop", "no-edge-attachment"))
            return trace
        node, ingress_port = served

        node_id = node.node_id
        current_frame = frame
        seq = 0
        visited = {(node_id, ingress_port)}

        for _ in range(self.MAX_HOPS):
            live = self._live(node_id)
            if live is None:
                trace.failures.append((node_id, "drop", "node-not-live"))
                return trace
            forwarder = self.forwarder(live)
            egress, hops = forwarder.process(ingress_port, current_frame,
                                             seq_start=seq)
            trace.hops.extend(hops)
            if hops:
                seq = hops[-1].seq + 1

            if egress.action in ("dropped", "quarantined"):
                kind = "drop" if egress.action == "dropped" else "quarantine"
                trace.failures.append((node_id, kind, egress.reason))
                return trace

            if egress.action == "delivered":
                arrival = self._receiver(live, egress.port_out,
                                         egress.frame or current_frame,
                                         egress.tenant)
                if arrival is None:
                    trace.failures.append(
                        (node_id, "drop", "delivered-unattached-port"))
                else:
                    trace.arrivals.append(arrival)
                return trace

            if egress.action != "tunnel":
                trace.failures.append(
                    (node_id, "drop", f"unexpected-egress:{egress.action}"))
                return trace

            outer = egress.frame
            if outer is None:
                trace.failures.append((node_id, "drop", "tunnel-no-frame"))
                return trace
            next_live = self._live(egress.next_node)
            if next_live is None:
                trace.failures.append(
                    (node_id, "drop",
                     f"tunnel-target-not-live:{egress.next_node}"))
                return trace
            key = (next_live.node_id, egress.next_port)
            if key in visited:
                trace.failures.append((node_id, "drop", "tunnel-loop"))
                return trace
            visited.add(key)
            node_id = next_live.node_id
            ingress_port = egress.next_port
            current_frame = outer

        trace.failures.append((node_id, "drop", "hop-limit"))
        return trace

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _live(self, identity: Optional[str]):
        if not identity:
            return None
        try:
            node = self.network.resolve(identity)
        except KeyError:
            return None
        return None if node.retired else node

    def _receiver(self, node, out_port: Optional[str], frame: Frame,
                  tenant: Optional[TenantId]) -> Optional[Arrival]:
        """Host reachable behind the edge port ``out_port`` went out on.

        ``out_port`` is the edge's own port; the host is the single tenant
        host attached to the island that port faces.  If the port faces no
        island or the island carries several hosts, delivery is ambiguous
        and is reported as unattached rather than guessed.
        """
        if not out_port:
            return None
        segment = node.ports.get(out_port)
        if segment is None:
            return None
        hosts = self.network.hosts_on_segment(segment)
        if len(hosts) != 1:
            return None
        host = hosts[0]
        return Arrival(host.name, segment, host.port, frame, tenant,
                       egress_port=out_port)

    def aggregate(self) -> CostLedger:
        """Merge all per-node ledgers into one strategy-level ledger."""
        total = CostLedger(self.strategy)
        for ledger in self.ledgers.values():
            total.merge(ledger)
        return total
