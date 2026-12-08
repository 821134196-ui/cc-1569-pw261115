"""Topology, tenants and control plane.

The control plane is explicit rather than event-driven: a scenario chooses
the order in which updates are delivered, so "the old route arrives late" is
a reproducible input instead of a scheduler race.

Updates name a *node identity*, not a live object.  When a node is replaced
on another port the retired identity stays resolvable to its successor, and
in-flight updates or tunnel destinations that still name the old identity
are delivered to the new attachment.  Messages in flight do not know that
the endpoint moved.

Edges have several ports (one per tenant access island, plus a tunnel
ingress), so both ``ports`` and the segment each port faces are explicit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .model import OverlayRule, Route, TenantBinding, TenantId

__all__ = [
    "Tenant",
    "Link",
    "EdgeNode",
    "AccessHost",
    "Endpoint",
    "RouteUpdate",
    "Network",
    "ControlPlane",
]


@dataclass
class Tenant:
    tenant_id: TenantId
    overlay_cidr: str
    underlay_cidr: str
    description: str = ""


@dataclass
class Link:
    """One attachment point on a segment."""

    segment: str
    owner: str          # node id or host name
    port: str
    role: str = "edge"  # "edge" | "host"

    def describe(self) -> str:
        return f"{self.owner}:{self.port}@{self.segment}"


@dataclass
class EdgeNode:
    """A live edge instance.  Identity and attachment are separate."""

    node_id: str
    mode: str
    underlay_addr: int
    #: port name -> segment it faces
    ports: Dict[str, str] = field(default_factory=dict)
    bindings: Dict[TenantId, TenantBinding] = field(default_factory=dict)
    retired: bool = False

    def describe(self) -> str:
        ports = ",".join(f"{p}@{s}" for p, s in sorted(self.ports.items()))
        return (
            f"{self.node_id}[{self.mode}] underlay="
            f"{self.underlay_addr:#x} {ports}"
        )

    @property
    def tunnel_ports(self) -> Set[str]:
        return {
            binding.tunnel_port for binding in self.bindings.values()
        }


@dataclass
class AccessHost:
    """A tenant endpoint attached to one edge access island."""

    name: str
    tenant: TenantId
    segment: str
    port: str
    mac: str
    overlay_addr: int

    def describe(self) -> str:
        return (
            f"{self.name} T{self.tenant} {self.segment}:{self.port} "
            f"mac={self.mac}"
        )


@dataclass
class Endpoint:
    """An underlay address that terminates tunnel traffic for one tenant."""

    addr: int
    tenant: TenantId
    node: str
    port: str

    def describe(self) -> str:
        return f"{self.addr:#x}/T{self.tenant}@{self.node}:{self.port}"


@dataclass
class RouteUpdate:
    msg_id: int
    target_node: str
    route: Route

    def describe(self) -> str:
        return f"#{self.msg_id}->{self.target_node} {self.route.describe()}"


class Network:
    """Segments, edge attachments, hosts and tenant tunnel endpoints."""

    def __init__(self) -> None:
        self.segments: Dict[str, List[Link]] = {}
        self.nodes: Dict[str, EdgeNode] = {}
        self.hosts: Dict[str, AccessHost] = {}
        self.retired_nodes: Dict[str, EdgeNode] = {}
        self.aliases: Dict[str, str] = {}      # retired id -> successor id
        self.endpoints: Dict[int, List[Endpoint]] = {}

    # -- construction --------------------------------------------------

    def add_segment(self, name: str) -> None:
        self.segments.setdefault(name, [])

    def add_node(self, node: EdgeNode) -> EdgeNode:
        if node.node_id in self.nodes:
            raise ValueError(f"node {node.node_id!r} already exists")
        for port, segment in node.ports.items():
            if segment not in self.segments:
                raise ValueError(
                    f"node {node.node_id!r} port {port!r} faces unknown "
                    f"segment {segment!r}"
                )
        self.nodes[node.node_id] = node
        self._register_links(node.node_id, node.ports)
        return node

    def _register_links(self, node_id: str,
                        ports: Dict[str, str]) -> None:
        for port, segment in ports.items():
            self.segments[segment].append(
                Link(segment, node_id, port, "edge")
            )

    def add_host(self, host: AccessHost) -> AccessHost:
        if host.name in self.hosts:
            raise ValueError(f"host {host.name!r} already exists")
        if host.segment not in self.segments:
            raise ValueError(f"unknown segment {host.segment!r}")
        self.hosts[host.name] = host
        self.segments[host.segment].append(
            Link(host.segment, host.name, host.port, "host")
        )
        return host

    def attach(self, node_id: str, port: str, segment: str) -> None:
        node = self.resolve(node_id)
        if segment not in self.segments:
            raise ValueError(f"unknown segment {segment!r}")
        if port in node.ports:
            self.detach_port(node_id, port)
        node.ports[port] = segment
        self._register_links(node_id, {port: segment})

    def detach_port(self, node_id: str, port: str) -> None:
        node = self.resolve(node_id)
        segment = node.ports.pop(port, None)
        if segment is None:
            return
        self.segments[segment] = [
            l for l in self.segments[segment]
            if not (l.owner == node_id and l.port == port)
        ]

    def detach_node(self, node_id: str) -> None:
        for segment in list(self.segments):
            self.segments[segment] = [
                l for l in self.segments[segment] if l.owner != node_id
            ]

    def replace_node(self, old_id: str, new_id: str, *,
                     ports: Optional[Dict[str, str]] = None,
                     underlay_addr: Optional[int] = None,
                     mode: Optional[str] = None,
                     bindings: Optional[Dict[TenantId, TenantBinding]] = None
                     ) -> EdgeNode:
        """Retire ``old_id`` and stand up ``new_id`` with its own ports.

        By default the successor inherits the old node's ports, underlay
        address, mode and bindings.  Pass ``ports`` / ``bindings`` to model
        a rebuild that renumbers its connectors.  Either way the old identity
        remains resolvable through ``aliases``.
        """
        old = self.resolve(old_id)
        self.detach_node(old_id)
        old.retired = True
        self.retired_nodes[old_id] = old
        self.nodes.pop(old_id, None)
        successor = EdgeNode(
            node_id=new_id,
            mode=mode or old.mode,
            underlay_addr=(
                underlay_addr if underlay_addr is not None
                else old.underlay_addr
            ),
            ports=dict(ports if ports is not None else old.ports),
            bindings=dict(bindings if bindings is not None else old.bindings),
        )
        self.add_node(successor)
        self.aliases[old_id] = new_id
        return successor

    def resolve(self, name: str) -> EdgeNode:
        """Resolve a live id or a retired id to the node serving it now."""
        seen: Set[str] = set()
        while name not in self.nodes:
            if name in seen:
                raise KeyError(f"alias cycle at {name!r}")
            seen.add(name)
            try:
                name = self.aliases[name]
            except KeyError:
                raise KeyError(f"no node or alias {name!r}") from None
        return self.nodes[name]

    # -- queries -------------------------------------------------------

    def segment_of_port(self, node: EdgeNode, port: str) -> Optional[str]:
        return node.ports.get(port)

    def hosts_on_segment(self, segment: str) -> List[AccessHost]:
        return [
            self.hosts[l.owner] for l in self.segments.get(segment, [])
            if l.role == "host" and l.owner in self.hosts
        ]

    def edge_link_on(self, segment: str,
                     live_only: bool = True) -> Optional[Link]:
        for link in self.segments.get(segment, []):
            if link.role != "edge":
                continue
            try:
                node = self.resolve(link.owner)
            except KeyError:
                continue
            if live_only and node.retired:
                continue
            return link
        return None

    def edge_serving_host(self, host: AccessHost
                          ) -> Optional[Tuple[EdgeNode, str]]:
        """The live edge and its port on the host's island."""
        link = self.edge_link_on(host.segment)
        if link is None:
            return None
        node = self.resolve(link.owner)
        if node.retired:
            return None
        return node, link.port

    def port_owner(self, segment: str, port: str) -> Optional[Link]:
        for link in self.segments.get(segment, []):
            if link.port == port:
                return link
        return None

    # -- underlay endpoints -------------------------------------------

    def register_endpoint(self, addr: int, tenant: TenantId,
                          node_id: str, port: str) -> Endpoint:
        endpoint = Endpoint(addr, tenant, node_id, port)
        self.endpoints.setdefault(addr, []).append(endpoint)
        return endpoint

    def reclaim_endpoint(self, addr: int, tenant: TenantId) -> None:
        self.endpoints[addr] = [
            e for e in self.endpoints.get(addr, []) if e.tenant != tenant
        ]

    def endpoint_tenants(self, addr: int) -> List[TenantId]:
        return [e.tenant for e in self.endpoints.get(addr, [])]

    def resolve_endpoint(self, addr: int, tenant: Optional[TenantId] = None
                         ) -> Optional[Endpoint]:
        """Resolve ``addr`` to a live attachment.

        A registered endpoint naming a retired node resolves through
        aliases to the successor, and uses the successor's *current* tunnel
        port for that tenant, so a rebuilt edge keeps receiving tunnels
        even though the old registration named the old port.
        """
        bucket = self.endpoints.get(addr, [])
        if tenant is not None:
            bucket = [e for e in bucket if e.tenant == tenant]
        if len(bucket) != 1:
            return None                       # unknown or ambiguous
        endpoint = bucket[0]
        try:
            node = self.resolve(endpoint.node)
        except KeyError:
            return None
        if node.retired or tenant is None and endpoint.tenant not in node.bindings:
            return None
        live_tenant = tenant if tenant is not None else endpoint.tenant
        binding = node.bindings.get(live_tenant)
        if binding is None:
            return None
        return Endpoint(addr, live_tenant, node.node_id, binding.tunnel_port)


class ControlPlane:
    """Tenant registry plus an explicitly ordered update stream."""

    def __init__(self, network: Network) -> None:
        self.network = network
        self.tenants: Dict[TenantId, Tenant] = {}
        self.queue: List[RouteUpdate] = []
        self.delivered: List[Tuple[RouteUpdate, str]] = []
        self._seq = 0

    def add_tenant(self, tenant: Tenant) -> Tenant:
        if tenant.tenant_id in self.tenants:
            raise ValueError(f"tenant {tenant.tenant_id} already registered")
        self.tenants[tenant.tenant_id] = tenant
        return tenant

    def rule(self, tenant_id: TenantId) -> OverlayRule:
        t = self.tenants[tenant_id]
        return OverlayRule(t.overlay_cidr, t.underlay_cidr)

    def make_binding(self, tenant_id: TenantId, *, underlay_endpoint: int,
                     underlay_source: int,
                     tenant_ports: Sequence[str] = (),
                     tunnel_port: str = "tunnel-in") -> TenantBinding:
        return TenantBinding(
            tenant_id=tenant_id,
            overlay_rule=self.rule(tenant_id),
            tunnel_port=tunnel_port,
            underlay_endpoint=underlay_endpoint,
            underlay_source=underlay_source,
            tenant_ports=set(tenant_ports),
        )

    def send(self, target_node: str, route: Route) -> RouteUpdate:
        update = RouteUpdate(self._seq, target_node, route)
        self._seq += 1
        self.queue.append(update)
        return update

    def deliver(self, update: RouteUpdate, forwarders: Dict[str, object]) -> str:
        try:
            node = self.network.resolve(update.target_node)
        except KeyError:
            outcome = "no-target"
        else:
            forwarder = forwarders.get(node.node_id)
            outcome = ("no-forwarder" if forwarder is None
                       else forwarder.install(update.route))
        self.delivered.append((update, outcome))
        return outcome

    def drain(self, forwarders: Dict[str, object]
              ) -> List[Tuple[RouteUpdate, str]]:
        results = []
        while self.queue:
            update = self.queue.pop(0)
            results.append((update, self.deliver(update, forwarders)))
        return results

    def pending(self) -> List[RouteUpdate]:
        return list(self.queue)
