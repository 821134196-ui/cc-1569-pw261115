"""Table-level behaviour: LPM, tenant qualification, versioning, cost."""

from __future__ import annotations

import unittest

from mtov.model import OVERLAY, ip, route_rank
from mtov.table import (
    CostLedger,
    FlatTable,
    PerTenantTable,
    make_local,
    make_tunnel,
    new_table,
    prefix_len_of,
)


class PrefixLenTest(unittest.TestCase):
    def test_aligned_blocks(self):
        self.assertEqual(prefix_len_of(ip("10.0.0.0"), ip("10.0.0.255")), 24)
        self.assertEqual(prefix_len_of(ip("10.0.0.10"), ip("10.0.0.10")), 32)

    def test_unaligned_rejected(self):
        with self.assertRaises(ValueError):
            prefix_len_of(ip("10.0.0.1"), ip("10.0.0.2"))


class TenantQualificationTest(unittest.TestCase):
    """Overlapping prefixes under two tenants must never collide."""

    def _tables(self):
        ledger = CostLedger()
        return PerTenantTable(ledger), FlatTable(CostLedger())

    def test_overlap_is_separate_in_both_layouts(self):
        per_tenant, flat = self._tables()
        for table in (per_tenant, flat):
            table.insert(make_local(1, "10.0.0.0/24", "p1", epoch=1))
            table.insert(make_local(2, "10.0.0.0/24", "p2", epoch=1))
            self.assertEqual(
                table.lookup(1, OVERLAY, ip("10.0.0.5")).out_port, "p1")
            self.assertEqual(
                table.lookup(2, OVERLAY, ip("10.0.0.5")).out_port, "p2")
            self.assertIsNone(table.lookup(3, OVERLAY, ip("10.0.0.5")))

    def test_longest_prefix_wins_within_tenant(self):
        per_tenant, flat = self._tables()
        for table in (per_tenant, flat):
            table.insert(make_local(1, "10.0.0.0/16", "wide", epoch=1))
            table.insert(make_local(1, "10.0.0.0/26", "narrow", epoch=1))
            self.assertEqual(
                table.lookup(1, OVERLAY, ip("10.0.0.5")).out_port, "narrow")
            self.assertEqual(
                table.lookup(1, OVERLAY, ip("10.0.1.5")).out_port, "wide")

    def test_tenant_absent_has_no_route(self):
        per_tenant, flat = self._tables()
        for table in (per_tenant, flat):
            table.insert(make_local(1, "10.0.0.0/24", "p1", epoch=1))
            self.assertIsNone(table.lookup(2, OVERLAY, ip("10.0.0.5")))


class VersioningTest(unittest.TestCase):
    def test_old_route_after_new_is_stale(self):
        table = PerTenantTable(CostLedger())
        new = make_tunnel(1, "10.0.0.0/24", ip("10.10.1.1"), epoch=3)
        old = make_local(1, "10.0.0.0/24", "p1", epoch=2)
        self.assertEqual(table.insert(new), "installed")
        self.assertEqual(table.insert(old), "stale")
        self.assertEqual(
            table.lookup(1, OVERLAY, ip("10.0.0.5")).kind, "tunnel")

    def test_new_route_after_old_supersedes(self):
        table = PerTenantTable(CostLedger())
        old = make_local(1, "10.0.0.0/24", "p1", epoch=2)
        new = make_tunnel(1, "10.0.0.0/24", ip("10.10.1.1"), epoch=3)
        self.assertEqual(table.insert(old), "installed")
        self.assertEqual(table.insert(new), "superseded")
        self.assertEqual(
            table.lookup(1, OVERLAY, ip("10.0.0.5")).kind, "tunnel")

    def test_equal_epoch_new_kind_beats_old_kind(self):
        table = PerTenantTable(CostLedger())
        new = make_tunnel(1, "10.0.0.0/24", ip("10.10.1.1"), epoch=3)
        old = make_local(1, "10.0.0.0/24", "p1", epoch=3)
        self.assertEqual(route_rank(new), (3, 1))
        self.assertEqual(route_rank(old), (3, 0))
        table.insert(new)
        self.assertEqual(table.insert(old), "stale")
        self.assertEqual(
            table.lookup(1, OVERLAY, ip("10.0.0.5")).kind, "tunnel")

    def test_redelivery_is_duplicate(self):
        table = PerTenantTable(CostLedger())
        route = make_local(1, "10.0.0.0/24", "p1", epoch=3)
        self.assertEqual(table.insert(route), "installed")
        self.assertEqual(table.insert(route), "duplicate")
        self.assertEqual(table.entry_count, 1)

    def test_replacement_does_not_inflate_entry_count(self):
        table = PerTenantTable(CostLedger())
        table.insert(make_local(1, "10.0.0.0/24", "p1", epoch=2))
        table.insert(make_tunnel(1, "10.0.0.0/24", ip("10.10.1.1"), epoch=3))
        self.assertEqual(table.entry_count, 1)


class CostModelTest(unittest.TestCase):
    def test_flat_keys_are_wider_and_roots_are_fewer(self):
        per_ledger = CostLedger()
        flat_ledger = CostLedger()
        per = new_table("ingress-bound", per_ledger)
        flat = new_table("per-packet", flat_ledger)
        for tenant in (1, 2):
            for table in (per, flat):
                for cidr in ("10.0.0.0/24", "10.0.1.0/24"):
                    table.insert(make_local(tenant, cidr, f"p{tenant}"))

        self.assertEqual(per_ledger.route_entries, flat_ledger.route_entries)
        self.assertGreater(flat_ledger.route_entry_bits,
                           per_ledger.route_entry_bits)
        self.assertEqual(per_ledger.table_roots, 2)
        self.assertEqual(flat_ledger.table_roots, 1)

    def test_lookup_cost_is_per_packet_accounted(self):
        ledger = CostLedger()
        table = new_table("per-packet", ledger)
        table.insert(make_local(1, "10.0.0.0/24", "p1", epoch=1))
        for _ in range(10):
            ledger.packets += 1
            table.lookup(1, OVERLAY, ip("10.0.0.5"))
        self.assertEqual(ledger.lookups, 10)
        self.assertGreater(ledger.route_key_bits_per_packet, 0)
        self.assertEqual(ledger.route_probes_per_packet, 1.0)

    def test_unknown_strategy_rejected(self):
        with self.assertRaises(ValueError):
            new_table("nonsense", CostLedger())


if __name__ == "__main__":
    unittest.main()
