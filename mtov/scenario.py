"""Scenarios over the shared-overlay multi-tenant edge network.

Topology
--------
Two tenants share ``10.0.0.0/24``; the same overlay address exists for both
tenants and maps to a *different physical host* per tenant.  This is the
whole point: a forwarder that resolves an address without resolving the
tenant first leaks T1's traffic into T2's host.

Three edges, each with one dedicated access island per tenant, one shared
access island, and one tunnel ingress::

    edge-a  -- ap-t1  -- access-a-t1 [a-t1]     overlay 10.0.0.11
            -- ap-t2  -- access-a-t2 [a-t2]     overlay 10.0.0.11
            -- ap-shared -- access-a-shared     (no dedicated owner)
            -- tunnel-in (underlay)
    edge-b  -- ap-t1  -- access-b-t1 [b-t1]     overlay 10.0.0.12
            -- ap-t2  -- access-b-t2 [b-t2]     overlay 10.0.0.12
            -- tunnel-in
    edge-c  -- ap-t1  -- access-c-t1 [c-t1]     overlay 10.0.0.13
            -- ap-t2  -- access-c-t2 [c-t2]     overlay 10.0.0.13
            -- tunnel-in

    T1 underlay 10.10.1.0/24 : endpoints a=.1 b=.2 c=.3
    T2 underlay 10.10.2.0/24 : endpoints a=.1 b=.2 c=.3

A route for ``10.0.0.12/32`` exists twice per node -- once under T1 pointing
at edge-b's T1 endpoint, once under T2 pointing at edge-b's T2 endpoint --
and a route for ``10.0.0.11/32`` exists twice too, pointing at edge-a.  No
single flat key can separate them; the tenant must qualify the key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .edge import AttributionPolicy
from .model import (
    Frame,
    OVERLAY,
    TenantId,
    UNDERLAY,
    fmt_addr,
    ip,
)
from .plane import AccessHost, ControlPlane, EdgeNode, Network, Tenant
from .sim import Simulator, Trace
from .table import make_local, make_tunnel

T1, T2 = 1, 2
TENANTS = (T1, T2)
EDGE_LETTERS = ("a", "b", "c")
LOGICAL_EDGES = tuple(f"edge-{x}" for x in EDGE_LETTERS)

OVERLAY_CIDR = "10.0.0.0/24"
UNDERLAYS = {T1: "10.10.1.0/24", T2: "10.10.2.0/24"}

#: logical edge -> edge letter
EDGE_LETTER = {f"edge-{x}": x for x in EDGE_LETTERS}
LETTER_EDGE = {x: f"edge-{x}" for x in EDGE_LETTERS}

#: overlay address per host letter (deliberately identical across tenants)
HOST_ADDR = {"a": "10.0.0.11", "b": "10.0.0.12", "c": "10.0.0.13"}

#: logical edge -> base underlay address (transport leg)
EDGE_UNDERLAY = {"edge-a": 0x0A0A0011, "edge-b": 0x0A0A0012,
                 "edge-c": 0x0A0A0013}


def tenant_endpoint(tenant: TenantId, edge: str) -> int:
    """Tenant ``tenant``'s tunnel endpoint address at logical ``edge``."""
    letter = EDGE_LETTER[edge]
    index = ord(letter) - ord("a") + 1
    base = ip(UNDERLAYS[tenant].split("/")[0])
    return base + index


def host_name(letter: str, tenant: TenantId) -> str:
    return f"{letter}-t{tenant}"


@dataclass
class World:
    net: Network
    control: ControlPlane
    sim: Simulator
    hosts: Dict[str, AccessHost]
    edges: Dict[str, EdgeNode]
    #: logical edge -> tenant -> current access port name
    access_ports: Dict[str, Dict[TenantId, str]] = field(default_factory=dict)
    #: logical edge -> current tunnel ingress port name
    tunnel_ports: Dict[str, str] = field(default_factory=dict)
    #: logical edge -> live node id
    live: Dict[str, str] = field(default_factory=dict)

    # -- lookup --------------------------------------------------------

    def host(self, letter: str, tenant: TenantId) -> AccessHost:
        return self.hosts[host_name(letter, tenant)]

    def node(self, logical: str) -> EdgeNode:
        return self.net.resolve(logical)

    def current_node_id(self, logical: str) -> str:
        """Live identity serving ``logical`` after any replacement."""
        return self.net.resolve(logical).node_id

    def overlay(self, letter: str) -> int:
        return ip(HOST_ADDR[letter])

    def endpoint(self, logical: str, tenant: TenantId) -> int:
        return tenant_endpoint(tenant, logical)

    # -- actions -------------------------------------------------------

    def prime(self, *, epoch: int = 3, legacy_remote: bool = True
              ) -> List[Tuple[object, str]]:
        """Install the full migration route set for every logical edge.

        For each tenant and edge: the old local mappings for remote /32s at
        ``epoch-1`` (the pre-migration table), then the new tunnel mapping
        at ``epoch``.  Delivered in ascending order here; the stale-route
        scenario reverses the two for one prefix.
        """
        results: List[Tuple[object, str]] = []
        for logical in LOGICAL_EDGES:
            for tenant in TENANTS:
                routes = self.routes_for(
                    logical, tenant, epoch, legacy_remote=legacy_remote
                )
                live = self.live[logical]
                results += self.sim.install([(live, r) for r in routes])
        return results

    def routes_for(self, logical: str, tenant: TenantId, epoch: int, *,
                   legacy_remote: bool = True) -> List[object]:
        """Route objects an edge needs for one tenant."""
        routes = []
        port = self.access_ports[logical][tenant]
        for letter in EDGE_LETTERS:
            dst = ip(HOST_ADDR[letter])
            owner = LETTER_EDGE[letter]
            if legacy_remote and owner != logical:
                routes.append(make_local(
                    tenant, f"{fmt_addr(dst)}/32", port,
                    epoch=epoch - 1, source="legacy",
                ))
            if owner == logical:
                routes.append(make_local(
                    tenant, f"{fmt_addr(dst)}/32", port,
                    epoch=epoch, source="local",
                ))
            else:
                routes.append(make_tunnel(
                    tenant, f"{fmt_addr(dst)}/32",
                    tenant_endpoint(tenant, owner),
                    epoch=epoch, source="migrated",
                ))
        return routes

    # -- frame helpers -------------------------------------------------

    def process_at(self, logical: str, port: str, frame: Frame, *,
                   label: str = "") -> Trace:
        """Run one node's processing of ``frame`` on ``port``."""
        node = self.net.resolve(logical)
        forwarder = self.sim.forwarder(node)
        egress, hops = forwarder.process(port, frame, seq_start=0)
        trace = Trace(label=label or f"{logical}:{port}", )
        trace.hops = hops
        if egress.action in ("dropped", "quarantined"):
            kind = "drop" if egress.action == "dropped" else "quarantine"
            trace.failures.append((node.node_id, kind, egress.reason))
        elif egress.action == "delivered":
            arrival = self.sim._receiver(node, egress.port_out, frame,
                                         egress.tenant)
            if arrival is not None:
                trace.arrivals.append(arrival)
            else:
                trace.failures.append((node.node_id, "drop",
                                       "delivered-unattached-port"))
        elif egress.action == "tunnel":
            trace.tunnels.append((node.node_id, egress.reason))
        self.sim.traces.append(trace)
        return trace

    def template_frame(self, *, dst: int, tag: Optional[int] = None,
                       tag_status: Optional[str] = None,
                       space: str = OVERLAY,
                       src: Optional[int] = None,
                       ttl: int = 6, meta: Optional[dict] = None) -> Frame:
        src_host = self.host("a", T1)
        if tag_status is None:
            tag_status = "ok" if tag is not None else "no-header"
        return Frame(
            src_mac=src_host.mac, dst_mac="00:00:00:00:00:01",
            ethertype=0x0800, payload=64,
            src=src_host.overlay_addr if src is None else src,
            dst=dst, space=space, tenant_tag=tag, tag_status=tag_status,
            ttl=ttl, meta=dict(meta or {}),
        )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def build_world(*, strategy: str = "ingress-bound",
                policy: Optional[AttributionPolicy] = None,
                shared_endpoint: bool = False) -> World:
    net = Network()
    control = ControlPlane(net)

    for segment in _segments():
        net.add_segment(segment)

    for tenant, cidr in ((T1, UNDERLAYS[T1]), (T2, UNDERLAYS[T2])):
        control.add_tenant(Tenant(tenant, OVERLAY_CIDR, cidr))

    hosts: Dict[str, AccessHost] = {}
    edges: Dict[str, EdgeNode] = {}
    access_ports: Dict[str, Dict[TenantId, str]] = {}
    tunnel_ports: Dict[str, str] = {}

    for logical in LOGICAL_EDGES:
        ports = _edge_ports(logical)
        node = EdgeNode(
            node_id=logical, mode=strategy,
            underlay_addr=EDGE_UNDERLAY[logical], ports=ports,
        )
        net.add_node(node)
        edges[logical] = node
        access_ports[logical] = {
            tenant: f"ap-t{tenant}" for tenant in TENANTS
        }
        tunnel_ports[logical] = "tunnel-in"

        for letter in EDGE_LETTERS:
            if LETTER_EDGE[letter] != logical:
                continue
            for tenant in TENANTS:
                host = AccessHost(
                    name=host_name(letter, tenant), tenant=tenant,
                    segment=f"access-{letter}-t{tenant}",
                    port=f"h{tenant}",
                    mac=f"02:00:00:00:0{ord(letter) - ord('a') + 1}:"
                        f"0{tenant}",
                    overlay_addr=ip(HOST_ADDR[letter]),
                )
                net.add_host(host)
                hosts[host.name] = host

        _bind_tenant(control, net, node, T1, access_ports[logical][T1],
                     tunnel_ports[logical])
        _bind_tenant(control, net, node, T2, access_ports[logical][T2],
                     tunnel_ports[logical])

        # A shared access island: neither tenant owns it.  Untagged frames
        # arriving here have no attribution; tagged frames do, if the tag
        # is consistent with one of the tenants this port can carry.
        node.ports["ap-shared"] = f"access-{EDGE_LETTER[logical]}-shared"
        if logical == "edge-a":
            for tenant in TENANTS:
                node.bindings[tenant].tenant_ports.add("ap-shared")

    if shared_endpoint:
        # Edge-a receives both tenants on one underlay address; the
        # endpoint alone no longer identifies the tenant, so the sender's
        # underlay source is the only remaining evidence.
        shared = ip("10.10.9.1")
        net.endpoints.pop(shared, None)
        net.register_endpoint(shared, T1, "edge-a", "tunnel-in")
        net.register_endpoint(shared, T2, "edge-a", "tunnel-in")

    live = {logical: logical for logical in LOGICAL_EDGES}
    sim = Simulator(net, control, strategy=strategy, policy=policy)
    sim.refresh()
    return World(net=net, control=control, sim=sim, hosts=hosts,
                 edges=edges, access_ports=access_ports,
                 tunnel_ports=tunnel_ports, live=live)


def _segments() -> List[str]:
    segments = []
    for letter in EDGE_LETTERS:
        for tenant in TENANTS:
            segments.append(f"access-{letter}-t{tenant}")
        segments.append(f"access-{letter}-shared")
    segments.append("underlay")
    return segments


def _edge_ports(logical: str) -> Dict[str, str]:
    letter = EDGE_LETTER[logical]
    ports = {f"ap-t{tenant}": f"access-{letter}-t{tenant}"
             for tenant in TENANTS}
    ports["tunnel-in"] = "underlay"
    ports[f"access-{letter}-shared"] = f"access-{letter}-shared"
    return ports


def _bind_tenant(control: ControlPlane, net: Network, node: EdgeNode,
                 tenant: TenantId, access_port: str, tunnel_port: str) -> None:
    endpoint = tenant_endpoint(tenant, node.node_id)
    binding = control.make_binding(
        tenant,
        underlay_endpoint=endpoint,
        underlay_source=endpoint,
        tenant_ports={access_port},
        tunnel_port=tunnel_port,
    )
    node.bindings[tenant] = binding
    net.register_endpoint(endpoint, tenant, node.node_id, tunnel_port)


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


def scenario_basic(*, strategy: str = "ingress-bound",
                   policy: Optional[AttributionPolicy] = None) -> Tuple[World, List[Trace]]:
    """Same-tenant forwarding; overlapping addresses stay separated."""
    world = build_world(strategy=strategy, policy=policy)
    world.prime()
    traces = [
        world.sim.inject(world.host("a", T1), world.overlay("b"),
                         label="T1 a->b", expected_tenant=T1,
                         expected_host="b-t1"),
        world.sim.inject(world.host("a", T2), world.overlay("b"),
                         label="T2 a->b", expected_tenant=T2,
                         expected_host="b-t2"),
        world.sim.inject(world.host("b", T1), world.overlay("c"),
                         label="T1 b->c", expected_tenant=T1,
                         expected_host="c-t1"),
        world.sim.inject(world.host("b", T2), world.overlay("c"),
                         label="T2 b->c", expected_tenant=T2,
                         expected_host="c-t2"),
    ]
    return world, traces


def scenario_stale_route(*, arrival_order: str = "old-after-new"
                          ) -> Tuple[World, List[object], Trace]:
    """The migrated mapping must survive an old mapping delivered late.

    The two mappings for ``10.0.0.12/32`` under T1 are the same prefix in
    the same tenant, so they collide in the table; only the versioning
    rule decides.  ``arrival_order`` selects which is delivered first, so
    the outcome can be shown to be order independent.
    """
    world = build_world()
    world.prime()
    epoch = 4
    dst = world.overlay("b")
    tenant = T1
    old = make_local(tenant, f"{fmt_addr(dst)}/32",
                     world.access_ports["edge-a"][tenant],
                     epoch=epoch - 1, source="legacy")
    new = make_tunnel(tenant, f"{fmt_addr(dst)}/32",
                      tenant_endpoint(tenant, "edge-b"),
                      epoch=epoch, source="migrated")
    if arrival_order == "old-after-new":
        ordered = [("edge-a", new), ("edge-a", old)]
    else:
        ordered = [("edge-a", old), ("edge-a", new)]
    outcomes = world.sim.install(ordered)
    trace = world.sim.inject(world.host("a", T1), dst,
                             label=f"stale-route ({arrival_order}): a->b",
                             expected_tenant=T1, expected_host="b-t1")
    return world, outcomes, trace


def scenario_node_replace() -> Tuple[World, Dict[str, object]]:
    """Rebuild edge-b on new ports; late updates follow the successor."""
    world = build_world()
    world.prime()
    before = world.sim.inject(world.host("a", T1), world.overlay("b"),
                              label="before replace", expected_tenant=T1,
                              expected_host="b-t1")

    old_ports = {
        "ap2-t1": "access-b-t1",
        "ap2-t2": "access-b-t2",
        "tunnel-in2": "underlay",
        "access-b-shared": "access-b-shared",
    }
    new_bindings = {}
    for tenant in TENANTS:
        endpoint = tenant_endpoint(tenant, "edge-b")
        new_bindings[tenant] = world.control.make_binding(
            tenant,
            underlay_endpoint=endpoint,
            underlay_source=endpoint,
            tenant_ports={f"ap2-t{tenant}"},
            tunnel_port="tunnel-in2",
        )
    world.net.replace_node(
        "edge-b", "edge-b2", ports=old_ports, bindings=new_bindings,
    )
    world.edges["edge-b"] = world.net.resolve("edge-b2")
    world.access_ports["edge-b"] = {t: f"ap2-t{t}" for t in TENANTS}
    world.tunnel_ports["edge-b"] = "tunnel-in2"
    world.live["edge-b"] = "edge-b2"
    # The rebuilt instance starts empty; the simulator knows only the
    # successor.  Rebuild forwarders without delivering anything.
    # edge-b2 gets a fresh forwarder (and ledger) under its new identity;
    # edge-a's and edge-c's tables are untouched by the rebuild.
    world.sim.forwarders.pop("edge-b", None)

    # Updates still addressed to the *old* identity.  They must land on
    # edge-b2 and use its new port names.
    late: List[Tuple[object, str]] = []
    for tenant in TENANTS:
        late += world.sim.install(
            [("edge-b", route)
             for route in world.routes_for("edge-b", tenant, epoch=4,
                                           legacy_remote=False)]
        )
    endpoint_fixup = world.net.resolve_endpoint(
        tenant_endpoint(T1, "edge-b"), tenant=T1
    )
    after = world.sim.inject(world.host("a", T1), world.overlay("b"),
                             label="after replace", expected_tenant=T1,
                             expected_host="b-t1")
    back = world.sim.inject(world.host("b", T1), world.overlay("a"),
                            label="after replace b->a", expected_tenant=T1,
                            expected_host="a-t1")
    return world, {
        "before": before, "after": after, "back": back, "late": late,
        "endpoint": endpoint_fixup,
    }


def scenario_return_path() -> Tuple[World, List[Trace]]:
    """Frames injected at one edge, returned through a third edge."""
    world = build_world()
    world.prime()
    forward = world.sim.inject(world.host("c", T1), world.overlay("a"),
                               label="return-path c->a", expected_tenant=T1,
                               expected_host="a-t1")
    forward_t2 = world.sim.inject(world.host("c", T2), world.overlay("a"),
                                  label="return-path c->a T2",
                                  expected_tenant=T2, expected_host="a-t2")
    reverse = world.sim.inject(world.host("a", T1), world.overlay("c"),
                               label="forward a->c", expected_tenant=T1,
                               expected_host="c-t1")
    return world, [forward, forward_t2, reverse]


def scenario_unattributed(*, policy_mode: str = "drop"
                          ) -> Tuple[World, Dict[str, Trace]]:
    """Frames whose tenant cannot be established are never guessed.

    The fixture is the ``per-packet`` deployment: every egress emits a tag,
    so the wire format genuinely carries tenant context.  Even there, an
    untagged frame with no authoritative ingress binding is unattributed.
    """
    policy = (AttributionPolicy(mode="quarantine", probe_port="probe")
              if policy_mode == "quarantine"
              else AttributionPolicy(mode=policy_mode,
                                    default_tenant=T1
                                    if policy_mode == "default-tenant" else None))
    world = build_world(strategy="per-packet", policy=policy)
    world.prime()
    dst = world.overlay("a")          # a destination local to edge-a
    # Drops must happen before any route is consulted, so this scenario
    # runs on an edge whose table is deliberately emptied.  Otherwise a
    # no-route drop and an attribution drop look identical in a trace.
    edge_forwarder = world.sim.forwarder(world.net.resolve("edge-a"))
    edge_forwarder.table.clear()
    # Restore only the routes that let a *correctly attributed* probe finish
    # locally; the unattributed probes never reach the table at all.
    for tenant in TENANTS:
        edge_forwarder.install(make_local(
            tenant, f"{fmt_addr(dst)}/32", "ap-t1", epoch=5, source="local"))
    edge_a = "edge-a"
    traces: Dict[str, Trace] = {}

    # (a) untagged on the shared island: no ingress binding, no tag
    traces["untagged-shared"] = world.process_at(
        edge_a, "ap-shared", world.template_frame(dst=dst),
        label="untagged on shared port")

    # (b) tagged on the shared island: readable and consistent -> attributed
    traces["tagged-shared"] = world.process_at(
        edge_a, "ap-shared", world.template_frame(dst=dst, tag=T1),
        label="T1 tag on shared port")

    # (c) T2's tag on T1's dedicated port: contradiction -> isolation
    traces["cross-tenant-tag"] = world.process_at(
        edge_a, "ap-t1", world.template_frame(dst=dst, tag=T2),
        label="T2 tag on T1 port")

    # (d) a tag naming no tenant in the cluster
    traces["unknown-tenant-tag"] = world.process_at(
        edge_a, "ap-t1", world.template_frame(dst=dst, tag=99),
        label="unknown tenant tag")

    # (e) a tag header that is present but unreadable
    traces["malformed-tag"] = world.process_at(
        edge_a, "ap-shared",
        world.template_frame(dst=dst, tag_status="malformed"),
        label="malformed tag on shared port")

    # (f) a tag on the wrong-but-not-forbidden port: a tunnel ingress
    #     that serves both tenants cannot validate it, so the tag stands.
    traces["tag-on-tunnel"] = world.process_at(
        edge_a, "tunnel-in", world.template_frame(dst=dst, tag=T1),
        label="tag arriving on the tunnel ingress")

    # (g) a tunnel whose endpoint names exactly one tenant is attributed
    #     from the endpoint even with no source evidence.
    inner = world.template_frame(dst=dst)
    outer = Frame(
        src_mac=inner.src_mac, dst_mac=inner.dst_mac, ethertype=0x0800,
        payload=64, src=ip("10.10.9.9"), dst=tenant_endpoint(T1, edge_a),
        space=UNDERLAY, tenant_tag=T1, tag_status="ok", ttl=5,
        meta={
            "via_tunnel": True, "inner": inner,
            "underlay_src_node": None, "outer_src": ip("10.10.9.9"),
            "endpoint_tenants": [T1],
        },
    )
    traces["tunnel-endpoint-wins"] = world.process_at(
        edge_a, "tunnel-in", outer,
        label="tunnel from unknown source, endpoint names T1")
    return world, traces


def scenario_shared_endpoint() -> Tuple[World, Dict[str, Trace]]:
    """Both tenants share one tunnel endpoint at edge-a.

    The endpoint alone then names two tenants, so the sender's underlay
    source is the only remaining in-band evidence; an explicit tag outranks
    it.  An unclaimed source is unattributed and dropped.
    """
    world = build_world(shared_endpoint=True)
    world.prime()
    dst = world.overlay("a")
    shared = ip("10.10.9.1")
    traces: Dict[str, Trace] = {}

    def outer(src: int, src_node: Optional[str], *, tag: Optional[int] = None,
              label: str) -> Trace:
        inner = world.template_frame(dst=dst)
        frame = Frame(
            src_mac=inner.src_mac, dst_mac=inner.dst_mac, ethertype=0x0800,
            payload=64, src=src, dst=shared, space=UNDERLAY,
            tenant_tag=tag, tag_status="ok" if tag is not None else "no-header",
            ttl=5, meta={
                "via_tunnel": True, "inner": inner,
                "underlay_src_node": src_node, "outer_src": src,
                "endpoint_tenants": [T1, T2],
            },
        )
        return world.process_at("edge-a", "tunnel-in", frame, label=label)

    traces["source-t1"] = outer(
        tenant_endpoint(T1, "edge-b"), "edge-b",
        label="shared endpoint, known T1 source")
    traces["source-t2"] = outer(
        tenant_endpoint(T2, "edge-b"), "edge-b",
        label="shared endpoint, known T2 source")
    traces["source-unknown"] = outer(
        ip("10.99.0.1"), None, label="shared endpoint, unknown source")
    traces["tagged-shared-endpoint"] = outer(
        ip("10.99.0.1"), None, tag=T2,
        label="shared endpoint, explicit T2 tag")
    return world, traces


# ---------------------------------------------------------------------------
# Cost comparison
# ---------------------------------------------------------------------------

def scenario_isolation_guard() -> Tuple[World, List[Tuple[str, Trace]]]:
    """A mis-installed route must not bridge tenants over a dedicated port.

    The guard is deliberately *later* than the route: the table is
    authoritative for reachability, but a route that points a tenant's
    frame at another tenant's dedicated access port is refused at egress.
    Without the guard, overlapping subnets would leak across tenants the
    moment a single route was mis-tagged.
    """
    world = build_world()
    world.prime()
    edge_a_port = world.access_ports["edge-a"]
    traces: List[Tuple[str, Trace]] = []

    # T1 destination that edge-a would normally tunnel to edge-b.  Replace
    # the tunnel mapping with a mis-installed local mapping pointing at
    # edge-a's *T2* access port.
    dst = world.overlay("b")
    world.sim.install([
        ("edge-a", make_local(T1, f"{fmt_addr(dst)}/32",
                              edge_a_port[T2], epoch=5, source="misinstalled")),
    ])
    guarded = world.sim.inject(
        world.host("a", T1), dst,
        label="misinstalled route to T2 port", expected_tenant=T1,
        expected_host="b-t1",
    )
    traces.append(("to-other-tenant-port", guarded))

    # Contrast: a route in the same table to the tenant's own port is fine.
    local_dst = world.overlay("a")
    world.sim.install([
        ("edge-a", make_local(T1, f"{fmt_addr(local_dst)}/32",
                              edge_a_port[T1], epoch=5, source="misinstalled")),
    ])
    traces.append(("to-own-port", world.sim.inject(
        world.host("a", T1), local_dst,
        label="route to own port", expected_tenant=T1,
        expected_host="a-t1",
    )))
    return world, traces


#: Identical traffic replayed under both strategies: same hosts, same
#: overlay addresses, same route plan, so the only difference is where the
#: tenant context lives.
DEFAULT_TRAFFIC: List[Tuple[str, str, TenantId, str]] = [
    ("a", "b", T1, "cross-edge T1"),
    ("a", "b", T2, "cross-edge T2"),
    ("b", "a", T1, "reverse T1"),
    ("b", "a", T2, "reverse T2"),
    ("c", "a", T1, "third edge T1"),
    ("c", "a", T2, "third edge T2"),
    ("a", "a", T1, "local T1"),
    ("b", "b", T2, "local T2"),
]


def compare_costs(*, traffic: Sequence[Tuple[str, str, TenantId, str]]
                  = DEFAULT_TRAFFIC) -> Dict[str, Dict[str, object]]:
    """Replay the same traffic under both strategies; return their ledgers."""
    out: Dict[str, Dict[str, object]] = {}
    for strategy in ("ingress-bound", "per-packet"):
        world = build_world(strategy=strategy)
        world.prime(epoch=3)
        for src_letter, dst_letter, tenant, label in traffic:
            trace = world.sim.inject(
                world.host(src_letter, tenant),
                world.overlay(dst_letter),
                label=f"{strategy}:{label}",
                expected_tenant=tenant,
                expected_host=f"{dst_letter}-t{tenant}",
            )
            if trace.dropped or not trace.delivered or \
                    trace.delivered_to != [f"{dst_letter}-t{tenant}"]:
                raise AssertionError(
                    f"{strategy} {label}: unexpected trace\n"
                    + trace.describe()
                )
        ledger = world.sim.aggregate()
        out[strategy] = ledger.as_dict()
    return out
