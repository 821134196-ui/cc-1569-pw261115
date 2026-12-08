"""Data model: tenants, bindings, frames, routes.

Coordinates
-----------
* *Overlay* addresses are tenant-facing addresses (VPN/EID space).  Two
  tenants may legitimately use the same overlay address; every lookup is
  therefore qualified by tenant.
* *Underlay* addresses are the shared transport addresses.  An edge has one
  underlay address per tunnel endpoint it registers.

Tenant context reaches an edge in one of two ways:

* implicitly, via the ingress binding: a dedicated access port belongs to
  exactly one tenant, and a tunnel endpoint address belongs to exactly one
  tenant (or, if shared, to a known set);
* explicitly, via a per-packet tag.  ``tenant_tag`` is ``None`` when the
  wire format has no tenant field, and ``UNKNOWN_TENANT`` when a tenant was
  expected but could not be read.  The two are deliberately distinct, so a
  malformed tag is never silently replaced by the ingress port's tenant.

Routes
------
Both route families match *overlay* destinations, qualified by tenant:

* :class:`LocalRoute` -- the old mapping: deliver out a local port.
* :class:`TunnelRoute` -- the new mapping: encapsulate to an underlay
  endpoint belonging to the tenant.

Each route carries an ``epoch`` plus a kind priority.  Install order is
irrelevant: newest epoch wins, and at an equal epoch the migrated mapping
wins.  A late old route can therefore never roll a node back.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass, field
from typing import Dict, Optional, Set, Tuple

__all__ = [
    "TenantId",
    "OverlayAddr",
    "UnderlayAddr",
    "UNKNOWN_TENANT",
    "OVERLAY",
    "UNDERLAY",
    "OverlayRule",
    "TenantBinding",
    "Frame",
    "LocalRoute",
    "TunnelRoute",
    "Route",
]

TenantId = int
OverlayAddr = int
UnderlayAddr = int

UNKNOWN_TENANT: TenantId = -1

OVERLAY = "overlay"
UNDERLAY = "underlay"

#: At equal epoch the migrated (tunnel) mapping is authoritative.
KIND_PRIORITY = {"local": 0, "tunnel": 1}


def ip(text: str) -> int:
    return int(ipaddress.ip_address(text))


def fmt_addr(addr: Optional[int]) -> str:
    if addr is None:
        return "-"
    return str(ipaddress.ip_address(addr))


def cidr_range(cidr: str) -> Tuple[int, int]:
    net = ipaddress.ip_network(cidr)
    return int(net.network_address), int(net.broadcast_address)


@dataclass(frozen=True)
class OverlayRule:
    """Maps one tenant's overlay space onto its underlay space."""

    overlay_cidr: str
    underlay_cidr: str

    def __post_init__(self) -> None:
        ov = ipaddress.ip_network(self.overlay_cidr)
        un = ipaddress.ip_network(self.underlay_cidr)
        if ov.prefixlen != un.prefixlen:
            raise ValueError(
                f"overlay/underlay prefix lengths differ: {ov} vs {un}"
            )

    def to_underlay(self, overlay: OverlayAddr) -> Optional[UnderlayAddr]:
        ov = ipaddress.ip_network(self.overlay_cidr)
        un = ipaddress.ip_network(self.underlay_cidr)
        if overlay not in ov:
            return None
        return int(un.network_address) + (overlay - int(ov.network_address))

    def to_overlay(self, underlay: UnderlayAddr) -> Optional[OverlayAddr]:
        ov = ipaddress.ip_network(self.overlay_cidr)
        un = ipaddress.ip_network(self.underlay_cidr)
        if underlay not in un:
            return None
        return int(ov.network_address) + (underlay - int(un.network_address))

    def describe(self) -> str:
        return f"{self.overlay_cidr}->{self.underlay_cidr}"


@dataclass
class TenantBinding:
    """A tenant's presence at one edge instance.

    ``tenant_ports`` are dedicated access ports: untagged frames arriving
    there are attributed to the tenant.  ``tunnel_port`` / ``underlay_endpoint``
    describe where this edge receives the tenant's tunnels and under which
    underlay source it sends them.  If several tenants share one tunnel
    endpoint address, that binding cannot attribute traffic on its own and
    the deployment must carry per-packet tags.
    """

    tenant_id: TenantId
    overlay_rule: OverlayRule
    tunnel_port: str
    underlay_endpoint: UnderlayAddr
    underlay_source: UnderlayAddr
    tenant_ports: Set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.tenant_id == UNKNOWN_TENANT:
            raise ValueError("UNKNOWN_TENANT cannot be bound to a real tenant")
        if not self.tunnel_port:
            raise ValueError("binding needs a tunnel ingress port")

    def describe(self) -> str:
        ports = ",".join(sorted(self.tenant_ports)) or "-"
        return (
            f"T{self.tenant_id}[{self.overlay_rule.describe()} "
            f"endpoint={fmt_addr(self.underlay_endpoint)} "
            f"src={fmt_addr(self.underlay_source)} "
            f"tunnel={self.tunnel_port} access={ports}]"
        )


@dataclass
class Frame:
    """A frame on the wire."""

    src_mac: str
    dst_mac: str
    ethertype: int
    payload: int
    src: int
    dst: int
    space: str = OVERLAY
    tenant_tag: Optional[TenantId] = None
    #: "no-header" | "ok" | "malformed" | "unknown-tenant"
    tag_status: str = "no-header"
    ttl: int = 6
    meta: Dict[str, object] = field(default_factory=dict)

    def copy(self, **changes) -> "Frame":
        meta = dict(self.meta)
        changes.setdefault("meta", meta)
        return Frame(
            src_mac=changes.get("src_mac", self.src_mac),
            dst_mac=changes.get("dst_mac", self.dst_mac),
            ethertype=changes.get("ethertype", self.ethertype),
            payload=changes.get("payload", self.payload),
            src=changes.get("src", self.src),
            dst=changes.get("dst", self.dst),
            space=changes.get("space", self.space),
            tenant_tag=changes.get("tenant_tag", self.tenant_tag),
            tag_status=changes.get("tag_status", self.tag_status),
            ttl=changes.get("ttl", self.ttl),
            meta=changes.get("meta", meta),
        )

    def describe(self) -> str:
        tag = (
            f"/T{self.tenant_tag}"
            if self.tag_status == "ok"
            else f"/{self.tag_status}"
        )
        return (
            f"{self.src_mac}->{self.dst_mac} {self.space} "
            f"{fmt_addr(self.src)}->{fmt_addr(self.dst)} tag={tag.strip('/')}"
        )


@dataclass
class LocalRoute:
    """Old mapping: matched overlay destination delivered on a local port."""

    tenant: TenantId
    dst_lo: OverlayAddr
    dst_hi: OverlayAddr
    out_port: str
    src_mac: Optional[str] = None
    dst_mac: Optional[str] = None
    source: str = "legacy"
    epoch: int = 0
    install_seq: int = 0

    kind = "local"

    def covers(self, addr: OverlayAddr) -> bool:
        return self.dst_lo <= addr <= self.dst_hi

    @property
    def span(self) -> int:
        return self.dst_hi - self.dst_lo + 1

    def describe(self) -> str:
        lo, hi = fmt_addr(self.dst_lo), fmt_addr(self.dst_hi)
        return (
            f"local T{self.tenant} {lo}..{hi} out={self.out_port} "
            f"epoch={self.epoch} src={self.source}"
        )


@dataclass
class TunnelRoute:
    """New mapping: matched overlay destination encapsulated to an endpoint."""

    tenant: TenantId
    dst_lo: OverlayAddr
    dst_hi: OverlayAddr
    next_hop: UnderlayAddr
    source: str = "migrated"
    epoch: int = 0
    install_seq: int = 0

    kind = "tunnel"

    def covers(self, addr: OverlayAddr) -> bool:
        return self.dst_lo <= addr <= self.dst_hi

    @property
    def span(self) -> int:
        return self.dst_hi - self.dst_lo + 1

    def describe(self) -> str:
        lo, hi = fmt_addr(self.dst_lo), fmt_addr(self.dst_hi)
        return (
            f"tunnel T{self.tenant} {lo}..{hi} nh={fmt_addr(self.next_hop)} "
            f"epoch={self.epoch} src={self.source}"
        )


Route = object  # LocalRoute | TunnelRoute


def route_rank(route) -> Tuple[int, int]:
    """Ordering used for conflict resolution: (epoch, kind priority)."""
    return (route.epoch, KIND_PRIORITY[route.kind])


def route_install_seq(route) -> int:
    """Tie-breaker for identical-rank redelivery: arrival order is not
    authoritative, so this is only used for reporting."""
    return route.install_seq
