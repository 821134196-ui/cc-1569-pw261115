"""Tenant-qualified longest-prefix route tables plus cost accounting.

Two layouts implement identical routing but place tenant context differently:

* :class:`PerTenantTable` -- one LPM table per tenant; the tenant is not
  part of any key.  The caller resolved the tenant from the ingress binding
  (or tunnel endpoint), and that id selects the table.  *Ingress-bound*.
* :class:`FlatTable` -- a single LPM table for the node, every key qualified
  by tenant.  The tenant must be carried into each lookup.  *Per-packet*.

Cost model
----------
:class:`CostLedger` is a deterministic accounting model, not a benchmark.
Static state: entries, entry key bits, table roots.  Dynamic state: LPM
probes and key bits per lookup.  Key bits per probe:

======================  =====  ===============================================
field                   bits   charged when
======================  =====  ===============================================
tenant id                  8  tenant is part of the lookup key (flat only)
address space              1  always
prefix length              6  always
matched prefix bits     plen   per probe
======================  =====  ===============================================

Each table also costs a root: 64 bits for a trie/hash root.  A per-tenant
layout has one root per (node, tenant) while a flat layout has one per node,
which is the static-cost trade against the flat layout's wider keys.

Wire-side reads and writes (port id, tenant tag) are charged in
:mod:`mtov.edge`, which knows the ingress context.  Those counters live in
the same ledger so a comparison can report both table lookup cost and
tenant-context transport cost separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .model import (
    LocalRoute,
    OVERLAY,
    Route,
    TenantId,
    TunnelRoute,
    cidr_range,
    route_rank,
)

#: Bits each key field costs in the accounting model.
TENANT_BITS = 8
SPACE_BITS = 1
PREFIX_LEN_BITS = 6
PORT_ID_BITS = 7
TENANT_TAG_BITS = 16
TABLE_ROOT_BITS = 64


def prefix_len_of(lo: int, hi: int) -> int:
    """Prefix length if ``[lo, hi]`` is an aligned CIDR block."""
    if lo > hi or lo < 0 or hi > 0xFFFFFFFF:
        raise ValueError(f"bad range {lo:#x}..{hi:#x}")
    span = hi - lo + 1
    if span & (span - 1) or lo % span:
        raise ValueError(f"range {lo:#x}..{hi:#x} is not an aligned CIDR block")
    return 32 - (span.bit_length() - 1)


def make_local(tenant: TenantId, cidr: str, out_port: str, *,
               epoch: int = 0, source: str = "legacy",
               src_mac: Optional[str] = None,
               dst_mac: Optional[str] = None) -> LocalRoute:
    lo, hi = cidr_range(cidr)
    return LocalRoute(
        tenant=tenant, dst_lo=lo, dst_hi=hi, out_port=out_port,
        src_mac=src_mac, dst_mac=dst_mac, source=source, epoch=epoch,
    )


def make_tunnel(tenant: TenantId, cidr: str, next_hop: int, *,
                epoch: int = 0, source: str = "migrated") -> TunnelRoute:
    lo, hi = cidr_range(cidr)
    return TunnelRoute(
        tenant=tenant, dst_lo=lo, dst_hi=hi, next_hop=next_hop,
        source=source, epoch=epoch,
    )


# ---------------------------------------------------------------------------
# Cost ledger
# ---------------------------------------------------------------------------


@dataclass
class CostLedger:
    """Counters for one strategy across one or more nodes."""

    strategy: str = ""
    # per packet / per lookup
    packets: int = 0
    lookups: int = 0
    route_probes: int = 0
    route_key_bits: int = 0
    binding_probes: int = 0
    tag_reads: int = 0
    tag_compare_bits: int = 0
    wire_bits: int = 0            # tenant-context bits read from the wire
    tag_writes: int = 0           # frames whose egress emits a tenant tag
    installs: int = 0
    superseded: int = 0
    stale_ignored: int = 0
    duplicates: int = 0
    # static
    route_entries: int = 0
    route_entry_bits: int = 0
    table_roots: int = 0
    root_bits: int = 0
    binding_entries: int = 0
    binding_entry_bits: int = 0

    # -- static --------------------------------------------------------

    def add_route(self, entry_bits: int) -> None:
        self.route_entries += 1
        self.route_entry_bits += entry_bits

    def add_root(self, bits: int = TABLE_ROOT_BITS) -> None:
        self.table_roots += 1
        self.root_bits += bits

    def add_binding(self, count: int = 1) -> None:
        self.binding_entries += count
        self.binding_entry_bits += count * (PORT_ID_BITS + TENANT_BITS)

    # -- dynamic -------------------------------------------------------

    def record_binding_probe(self) -> None:
        self.binding_probes += 1
        self.wire_bits += PORT_ID_BITS

    def record_tag_read(self, valid: bool) -> None:
        self.tag_reads += 1
        self.wire_bits += TENANT_TAG_BITS
        if valid:
            self.tag_compare_bits += TENANT_BITS

    def record_lookup(self, probes: int, bits: int) -> None:
        self.lookups += 1
        self.route_probes += probes
        self.route_key_bits += bits

    # -- derived -------------------------------------------------------

    def _per_packet(self, value: int) -> float:
        return value / self.packets if self.packets else 0.0

    @property
    def route_probes_per_packet(self) -> float:
        return self._per_packet(self.route_probes)

    @property
    def route_key_bits_per_packet(self) -> float:
        return self._per_packet(self.route_key_bits)

    @property
    def wire_bits_per_packet(self) -> float:
        return self._per_packet(self.wire_bits)

    @property
    def tag_write_bits_per_packet(self) -> float:
        return self._per_packet(self.tag_writes * TENANT_TAG_BITS)

    @property
    def per_packet_bits(self) -> float:
        """All tenant-context work per packet, in bit-equivalents."""
        total = (self.route_key_bits + self.tag_compare_bits + self.wire_bits
                 + self.tag_writes * TENANT_TAG_BITS)
        return self._per_packet(total)

    @property
    def static_bits(self) -> int:
        return (self.route_entry_bits + self.root_bits
                + self.binding_entry_bits)

    def merge(self, other: "CostLedger") -> None:
        for name in (
            "packets", "lookups", "route_probes", "route_key_bits",
            "binding_probes", "tag_reads", "tag_compare_bits", "wire_bits",
            "tag_writes", "installs", "superseded", "stale_ignored",
            "duplicates", "route_entries", "route_entry_bits", "table_roots",
            "root_bits", "binding_entries", "binding_entry_bits",
        ):
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def reset_dynamic(self) -> None:
        for name in (
            "packets", "lookups", "route_probes", "route_key_bits",
            "binding_probes", "tag_reads", "tag_compare_bits", "wire_bits",
            "tag_writes", "installs", "superseded", "stale_ignored",
            "duplicates",
        ):
            setattr(self, name, 0)

    def as_dict(self) -> Dict[str, object]:
        return {
            "strategy": self.strategy,
            "packets": self.packets,
            "lookups": self.lookups,
            "route_entries": self.route_entries,
            "route_entry_bits": self.route_entry_bits,
            "table_roots": self.table_roots,
            "root_bits": self.root_bits,
            "binding_entries": self.binding_entries,
            "binding_entry_bits": self.binding_entry_bits,
            "static_bits": self.static_bits,
            "binding_probes": self.binding_probes,
            "tag_reads": self.tag_reads,
            "tag_writes": self.tag_writes,
            "wire_bits": self.wire_bits,
            "tag_compare_bits": self.tag_compare_bits,
            "route_probes": self.route_probes,
            "route_key_bits": self.route_key_bits,
            "route_probes_per_packet": round(self.route_probes_per_packet, 3),
            "route_key_bits_per_packet": round(
                self.route_key_bits_per_packet, 3),
            "wire_bits_per_packet": round(self.wire_bits_per_packet, 3),
            "tag_write_bits_per_packet":
                round(self.tag_write_bits_per_packet, 3),
            "per_packet_bits": round(self.per_packet_bits, 3),
            "installs": self.installs,
            "superseded": self.superseded,
            "stale_ignored": self.stale_ignored,
        }


# ---------------------------------------------------------------------------
# Installation with versioning
# ---------------------------------------------------------------------------


def _install(slot: Dict[object, Route], key: object, route: Route,
             ledger: CostLedger, entry_bits: int) -> str:
    """Install ``route`` respecting (epoch, kind priority).

    Order independent: a lower-ranked route is rejected as stale, an
    equal-ranked redelivery is a duplicate no-op, a higher-ranked route
    replaces the current entry.  A node that holds the migrated mapping
    cannot be rolled back by a route replayed with an older generation or
    with the legacy kind at the same generation.
    """
    current = slot.get(key)
    if current is not None:
        if route_rank(route) < route_rank(current):
            ledger.stale_ignored += 1
            return "stale"
        if route_rank(route) == route_rank(current):
            ledger.duplicates += 1
            ledger.stale_ignored += 1
            return "duplicate"
        ledger.superseded += 1
        ledger.installs += 1
        # Replacement of the same prefix keeps the entry count: the old
        # key width already accounted for it.
        slot[key] = route
        return "superseded"
    ledger.installs += 1
    slot[key] = route
    ledger.add_route(entry_bits)
    return "installed"


class BaseTable:
    kind = "base"

    def __init__(self, ledger: CostLedger, *, tenant_in_key: bool) -> None:
        self.ledger = ledger
        self.tenant_in_key = tenant_in_key
        self._levels: Dict[int, Dict[object, Route]] = {}
        self._plens: Tuple[int, ...] = ()
        self._extra = TENANT_BITS if tenant_in_key else 0

    def _key(self, tenant: TenantId, space: str, network: int) -> object:
        if self.tenant_in_key:
            return (tenant, space, network)
        return (space, network)

    def insert(self, route: Route) -> str:
        plen = prefix_len_of(route.dst_lo, route.dst_hi)
        space = OVERLAY
        slot = self._levels.setdefault(plen, {})
        key = self._key(route.tenant, space, route.dst_lo)
        entry_bits = self._extra + SPACE_BITS + PREFIX_LEN_BITS + plen
        outcome = _install(slot, key, route, self.ledger, entry_bits)
        if outcome in ("installed", "superseded"):
            self._plens = tuple(sorted(self._levels, reverse=True))
        return outcome

    def lookup(self, tenant: TenantId, space: str, addr: int
               ) -> Tuple[Optional[Route], int, int]:
        probes = 0
        bits = 0
        for plen in self._plens:
            probes += 1
            bits += self._extra + SPACE_BITS + PREFIX_LEN_BITS + plen
            span = 1 << (32 - plen)
            key = self._key(tenant, space, addr & ~(span - 1))
            route = self._levels[plen].get(key)
            if route is not None:
                return route, probes, bits
        return None, probes, bits

    @property
    def entry_count(self) -> int:
        return sum(len(level) for level in self._levels.values())


class PerTenantTable:
    """Ingress-bound layout: one LPM table per tenant."""

    kind = "ingress-bound"

    def __init__(self, ledger: CostLedger) -> None:
        self.ledger = ledger
        self._tables: Dict[TenantId, BaseTable] = {}

    def insert(self, route: Route) -> str:
        table = self._tables.get(route.tenant)
        if table is None:
            table = self._tables[route.tenant] = BaseTable(
                self.ledger, tenant_in_key=False
            )
            self.ledger.add_root()
        return table.insert(route)

    def lookup(self, tenant: TenantId, space: str, addr: int
               ) -> Optional[Route]:
        table = self._tables.get(tenant)
        if table is None:
            self.ledger.record_lookup(0, 0)
            return None
        route, probes, bits = table.lookup(tenant, space, addr)
        self.ledger.record_lookup(probes, bits)
        return route

    @property
    def entry_count(self) -> int:
        return sum(t.entry_count for t in self._tables.values())

    def clear(self) -> None:
        self._tables.clear()


class FlatTable:
    """Per-packet layout: one LPM table, tenant in every key."""

    kind = "per-packet"

    def __init__(self, ledger: CostLedger) -> None:
        self.ledger = ledger
        self._table = BaseTable(ledger, tenant_in_key=True)
        ledger.add_root()

    def insert(self, route: Route) -> str:
        return self._table.insert(route)

    def lookup(self, tenant: TenantId, space: str, addr: int
               ) -> Optional[Route]:
        route, probes, bits = self._table.lookup(tenant, space, addr)
        self.ledger.record_lookup(probes, bits)
        return route

    @property
    def entry_count(self) -> int:
        return self._table.entry_count

    def clear(self) -> None:
        self._table = BaseTable(self.ledger, tenant_in_key=True)


STRATEGIES = {
    "ingress-bound": PerTenantTable,
    "per-packet": FlatTable,
}


def new_table(strategy: str, ledger: CostLedger):
    try:
        cls = STRATEGIES[strategy]
    except KeyError:
        raise ValueError(f"unknown strategy {strategy!r}") from None
    ledger.strategy = strategy
    return cls(ledger)
