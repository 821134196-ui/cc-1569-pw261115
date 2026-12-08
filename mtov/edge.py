"""The edge forwarder: attribution, routing, egress.

Tenant attribution, in decreasing order of authority:

1. **explicit per-packet tag** from the wire, when the wire format carries
   one and it is intact;
2. **the ingress binding** -- the access port is dedicated to exactly one
   tenant, the tunnel ingress port serves exactly one tenant, or the tunnel
   destination endpoint is registered to exactly one tenant;
3. **the tunnel source**, when several tenants share a tunnel endpoint: the
   outer underlay source is mapped to the sending edge's tenant by the
   sending node's own binding table.

Anything else is *unattributed*.  It is never guessed from the payload, the
source MAC or a neighbouring port.  :class:`AttributionPolicy` decides
between dropping it, mirroring it to a quarantine/probe port with an audit
record, or an explicitly configured default tenant (only legitimate on a
declared single-tenant edge).

A tag that contradicts the ingress binding (T2's tag on T1's dedicated
port) is an isolation event: it is never forwarded, even though the tag
itself is readable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from .model import (
    Frame,
    LocalRoute,
    Route,
    TenantBinding,
    TenantId,
    TunnelRoute,
    UNKNOWN_TENANT,
    fmt_addr,
    UNDERLAY,
)
from .table import new_table

__all__ = [
    "Hop",
    "Egress",
    "Attribution",
    "AttributionPolicy",
    "Forwarder",
]

#: Where a policy may send unattributed frames.
UNATTRIBUTED_MODES = ("drop", "quarantine", "default-tenant")


@dataclass
class Hop:
    """One node's treatment of one frame."""

    seq: int
    node: str
    port_in: str
    port_out: Optional[str]
    space: str
    src: int
    dst: int
    tenant: Optional[TenantId]
    action: str
    note: str = ""

    def describe(self) -> str:
        tenant = f"T{self.tenant}" if self.tenant is not None else "T?"
        return (
            f"{self.seq:02d} {self.node}:{self.port_in}->{self.port_out or '-'} "
            f"{tenant} {self.space} {fmt_addr(self.src)}->{fmt_addr(self.dst)} "
            f"[{self.action}{(' ' + self.note) if self.note else ''}]"
        )


@dataclass
class Egress:
    """Result of one node's processing, for the simulator to continue."""

    action: str                       # delivered | tunnel | dropped | quarantined
    reason: str = ""
    next_node: Optional[str] = None
    next_port: Optional[str] = None
    frame: Optional[Frame] = None
    tenant: Optional[TenantId] = None
    port_out: Optional[str] = None

    @property
    def terminal(self) -> bool:
        return self.next_node is None


@dataclass(frozen=True)
class Attribution:
    tenant: Optional[TenantId]
    reason: str
    #: An isolation event: the evidence actively contradicts itself (a tag
    #: naming another tenant on a dedicated port).  No policy may turn this
    #: into a forwarding decision -- neither quarantine-until-resolved nor a
    #: default tenant -- because either would place the frame on a tenant
    #: the sender did not ask for.
    hard: bool = False

    @property
    def ok(self) -> bool:
        return self.tenant is not None

    def describe(self) -> str:
        return f"T{self.tenant}" if self.ok else f"unattributed({self.reason})"


class AttributionPolicy:
    """How to treat frames whose tenant cannot be established."""

    MODES = UNATTRIBUTED_MODES

    def __init__(self, mode: str = "drop", probe_port: Optional[str] = None,
                 default_tenant: Optional[TenantId] = None) -> None:
        if mode not in self.MODES:
            raise ValueError(f"unknown unattributed policy {mode!r}")
        if mode == "quarantine" and not probe_port:
            raise ValueError("quarantine policy needs a probe port")
        if mode == "default-tenant" and default_tenant is None:
            raise ValueError("default-tenant policy needs a tenant id")
        self.mode = mode
        self.probe_port = probe_port
        self.default_tenant = default_tenant

    def decide(self, attribution: Attribution
               ) -> Tuple[Optional[TenantId], str, str]:
        if attribution.ok:
            return attribution.tenant, "forward", attribution.reason
        if attribution.hard:
            return None, "drop", f"unattributed:{attribution.reason}"
        if self.mode == "quarantine":
            return None, "quarantine", f"unattributed:{attribution.reason}"
        if self.mode == "default-tenant":
            return (self.default_tenant, "forward",
                    f"default-tenant:{attribution.reason}")
        return None, "drop", f"unattributed:{attribution.reason}"


class Forwarder:
    """Forwarding state and logic for one edge instance."""

    def __init__(self, node, network, ledger,
                 policy: Optional[AttributionPolicy] = None,
                 known_tenants: Optional[Set[TenantId]] = None) -> None:
        self.node = node
        self.network = network
        self.ledger = ledger
        self.policy = policy or AttributionPolicy()
        self.table = new_table(node.mode, ledger)
        self.known_tenants: Set[TenantId] = set(known_tenants or ())
        self.bindings: Dict[TenantId, TenantBinding] = dict(node.bindings)
        self._build_port_view()

    # ------------------------------------------------------------------
    # Binding view
    # ------------------------------------------------------------------

    def _build_port_view(self) -> None:
        self.access_port_tenants: Dict[str, Set[TenantId]] = {}
        self.tunnel_port_tenants: Dict[str, Set[TenantId]] = {}
        for binding in self.bindings.values():
            for port in binding.tenant_ports:
                self.access_port_tenants.setdefault(port, set()).add(
                    binding.tenant_id
                )
            self.tunnel_port_tenants.setdefault(
                binding.tunnel_port, set()
            ).add(binding.tenant_id)
        count = len(self.access_port_tenants) + len(self.tunnel_port_tenants)
        self.ledger.add_binding(count)

    @property
    def access_ports(self) -> Set[str]:
        return set(self.access_port_tenants)

    def port_tenant(self, port: str) -> Optional[TenantId]:
        tenants = self.access_port_tenants.get(port, set())
        return next(iter(tenants)) if len(tenants) == 1 else None

    def install(self, route: Route) -> str:
        return self.table.insert(route)

    def cache_entries(self) -> int:
        return self.table.entry_count

    # ------------------------------------------------------------------
    # Attribution
    # ------------------------------------------------------------------

    def attribute(self, port: str, frame: Frame) -> Attribution:
        # 1. explicit per-packet context
        if frame.tag_status == "ok":
            self.ledger.record_tag_read(True)
            tag = frame.tenant_tag
            if tag is None or tag == UNKNOWN_TENANT \
                    or tag not in self.known_tenants:
                return Attribution(None, "unknown-tenant-tag")
            allowed = (self.access_port_tenants.get(port, set())
                       | self.tunnel_port_tenants.get(port, set()))
            if allowed and tag not in allowed:
                return Attribution(None, "tag-port-mismatch", hard=True)
            return Attribution(tag, "tag")

        if frame.tag_status in ("malformed", "unknown-tenant"):
            self.ledger.record_tag_read(False)
            return Attribution(None, f"{frame.tag_status}-tag")

        # 2. ingress binding
        self.ledger.record_binding_probe()
        if frame.meta.get("via_tunnel"):
            return self._attribute_tunnel(port, frame)

        tenants = self.access_port_tenants.get(port, set())
        if len(tenants) == 1:
            return Attribution(next(iter(tenants)), "port")
        if tenants:
            return Attribution(None, "ambiguous-access-port")
        return Attribution(None, "no-ingress-binding")

    def _attribute_tunnel(self, port: str, frame: Frame) -> Attribution:
        endpoint_tenants = list(frame.meta.get("endpoint_tenants") or ())
        serving = self.tunnel_port_tenants.get(port, set())
        if not serving:
            return Attribution(None, "no-tunnel-binding-on-port")
        if len(endpoint_tenants) == 1:
            tenant = endpoint_tenants[0]
            if tenant in serving:
                return Attribution(tenant, "tunnel-endpoint")
            return Attribution(None, "endpoint-not-local")
        if len(endpoint_tenants) > 1:
            # Shared endpoint: the sender's underlay source is the only
            # remaining in-band evidence.  It must name exactly one tenant
            # the receiving binding also serves.
            src_node = frame.meta.get("underlay_src_node")
            src = frame.meta.get("outer_src")
            candidates: Set[TenantId] = set()
            try:
                node = self.network.resolve(src_node) if src_node else None
            except KeyError:
                node = None
            if node is not None:
                for binding in node.bindings.values():
                    if binding.underlay_source == src:
                        candidates.add(binding.tenant_id)
            candidates &= serving
            if len(candidates) == 1:
                return Attribution(next(iter(candidates)), "tunnel-source")
            if not candidates:
                return Attribution(None, "unknown-tunnel-source")
            return Attribution(None, "ambiguous-tunnel-source")
        return Attribution(None, "unknown-tunnel-endpoint")

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def process(self, port: str, frame: Frame, seq_start: int = 0
                ) -> Tuple[Egress, List[Hop]]:
        hops: List[Hop] = []
        self.ledger.packets += 1
        attribution = self.attribute(port, frame)
        tenant, action, reason = self.policy.decide(attribution)

        if action == "drop":
            self._record(hops, seq_start, port, None, frame, None,
                         "drop", reason)
            return Egress("dropped", reason, tenant=None), hops
        if action == "quarantine":
            self._record(hops, seq_start, port, self.policy.probe_port,
                         frame, None, "quarantine", reason)
            return Egress("quarantined", reason, tenant=None,
                          port_out=self.policy.probe_port), hops

        if not self.has_tenant(tenant):
            self._record(hops, seq_start, port, None, frame, tenant,
                         "drop", "tenant-not-bound-here")
            return Egress("dropped", "tenant-not-bound-here",
                          tenant=tenant), hops

        if frame.ttl <= 0:
            self._record(hops, seq_start, port, None, frame, tenant,
                         "drop", "ttl-expired")
            return Egress("dropped", "ttl-expired", tenant=tenant), hops

        self._record(hops, seq_start, port, None, frame, tenant,
                     "ingress", reason)

        if frame.meta.get("via_tunnel"):
            inner = frame.meta.get("inner")
            if not isinstance(inner, Frame):
                self._record(hops, seq_start, port, None, frame, tenant,
                             "drop", "tunnel-without-payload")
                return Egress("dropped", "tunnel-without-payload",
                              tenant=tenant), hops
            # Per-packet context survives decap: an outer tag is handed to
            # the inner frame when the inner frame has no tag of its own.
            if inner.tag_status == "no-header" and frame.tag_status == "ok":
                inner.tenant_tag = frame.tenant_tag
                inner.tag_status = "ok"
            hops.append(Hop(
                seq=seq_start + len(hops), node=self.node.node_id,
                port_in=port, port_out=None, space=inner.space,
                src=inner.src, dst=inner.dst, tenant=tenant,
                action="decap", note=f"outer {fmt_addr(frame.src)}->"
                                     f"{fmt_addr(frame.dst)}",
            ))
            frame = inner

        route = self.table.lookup(tenant, frame.space, frame.dst)
        if route is None:
            self._record(hops, seq_start, port, None, frame, tenant,
                         "drop", "no-route")
            return Egress("dropped", "no-route", tenant=tenant), hops

        if isinstance(route, TunnelRoute):
            return self._egress_tunnel(port, frame, tenant, route, hops,
                                       seq_start)
        if isinstance(route, LocalRoute):
            return self._egress_local(port, frame, tenant, route, hops,
                                      seq_start)
        raise TypeError(f"unknown route {route!r}")

    # ------------------------------------------------------------------

    def _egress_local(self, port: str, frame: Frame, tenant: TenantId,
                      route: LocalRoute, hops: List[Hop], seq_start: int
                      ) -> Tuple[Egress, List[Hop]]:
        out_port = route.out_port
        if out_port not in self.node.ports:
            self._record(hops, seq_start, port, None, frame, tenant,
                         "drop", f"egress-port-missing:{out_port}")
            return Egress("dropped", "egress-port-missing", tenant=tenant), hops
        # Isolation guard: never place a tenant's frame on a port dedicated
        # to a different tenant, even if a route says so.  Overlapping
        # subnets make this reachable through a mis-installed route.
        owner = self.port_tenant(out_port)
        if owner is not None and owner != tenant:
            self._record(hops, seq_start, port, None, frame, tenant,
                         "drop", f"egress-port-owned-by-T{owner}")
            return Egress("dropped", f"egress-port-owned-by-T{owner}",
                          tenant=tenant), hops

        if route.src_mac is not None:
            frame.src_mac = route.src_mac
        if route.dst_mac is not None:
            frame.dst_mac = route.dst_mac
        if self.node.mode == "per-packet" and frame.tag_status != "ok":
            # The deployment's invariant: every delivered frame carries the
            # tenant explicitly, so downstream elements need no binding.
            frame.tenant_tag = tenant
            frame.tag_status = "ok"
            self.ledger.tag_writes += 1
        self._record(hops, seq_start, port, out_port, frame, tenant,
                     "deliver", route.source)
        return Egress("delivered", "local", tenant=tenant,
                      port_out=out_port, frame=frame), hops

    def _egress_tunnel(self, port: str, frame: Frame, tenant: TenantId,
                       route: TunnelRoute, hops: List[Hop], seq_start: int
                       ) -> Tuple[Egress, List[Hop]]:
        endpoint = self.network.resolve_endpoint(route.next_hop, tenant=tenant)
        if endpoint is None:
            if self.network.endpoint_tenants(route.next_hop):
                reason = "tunnel-endpoint-tenant-mismatch"
            else:
                reason = "tunnel-endpoint-unreachable"
            self._record(hops, seq_start, port, None, frame, tenant,
                         "drop", reason)
            return Egress("dropped", reason, tenant=tenant), hops

        binding = self.bindings[tenant]
        tagged = self.node.mode == "per-packet"
        outer = Frame(
            src_mac=frame.src_mac,
            dst_mac=frame.dst_mac,
            ethertype=0x0800,
            payload=frame.payload,
            src=binding.underlay_source,
            dst=route.next_hop,
            space=UNDERLAY,
            tenant_tag=tenant if tagged else None,
            tag_status="ok" if tagged else "no-header",
            ttl=frame.ttl - 1,
            meta={
                "via_tunnel": True,
                "inner": frame,
                "underlay_src_node": self.node.node_id,
                "endpoint_tenants": self.network.endpoint_tenants(
                    route.next_hop),
                "outer_src": binding.underlay_source,
                "tenant": tenant,
            },
        )
        if tagged:
            self.ledger.tag_writes += 1
        self._record(hops, seq_start, port,
                     f"tunnel->{endpoint.node}:{endpoint.port}", outer,
                     tenant, "tunnel", endpoint.describe())
        return Egress("tunnel", "encapsulated", next_node=endpoint.node,
                      next_port=endpoint.port, frame=outer, tenant=tenant,
                      port_out=f"tunnel->{endpoint.node}:{endpoint.port}"), hops

    # ------------------------------------------------------------------

    def has_tenant(self, tenant: TenantId) -> bool:
        return tenant in self.bindings

    def _record(self, hops: List[Hop], seq_start: int, port_in: str,
                port_out: Optional[str], frame: Frame,
                tenant: Optional[TenantId], action: str, note: str) -> None:
        hops.append(Hop(
            seq=seq_start + len(hops), node=self.node.node_id,
            port_in=port_in, port_out=port_out, space=frame.space,
            src=frame.src, dst=frame.dst, tenant=tenant, action=action,
            note=note,
        ))
