"""Behavioural tests for the scenarios: paths, drops, isolation."""

from __future__ import annotations

import unittest

from mtov import scenario as S
from mtov.edge import AttributionPolicy
from mtov.model import UNDERLAY, Frame, ip


class BasicForwardingTest(unittest.TestCase):
    def test_same_tenant_only_over_overlapping_addresses(self):
        world, traces = S.scenario_basic()
        for trace, tenant, host in zip(
            traces, (S.T1, S.T2, S.T1, S.T2),
            ("b-t1", "b-t2", "c-t1", "c-t2"),
        ):
            self.assertTrue(trace.delivered, trace.describe())
            self.assertEqual(trace.delivered_to, [host])
            self.assertEqual(trace.arrived_tenants(), [tenant])
            # the frame crosses exactly one tunnel and one decap per hop
            self.assertIn("tunnel", [h.action for h in trace.hops])

    def test_identical_overlay_address_reaches_different_hosts(self):
        world, traces = S.scenario_basic()
        t1, t2 = traces[0], traces[1]
        self.assertEqual(world.host("a", S.T1).overlay_addr,
                         world.host("a", S.T2).overlay_addr)
        self.assertEqual(t1.delivered_to, ["b-t1"])
        self.assertEqual(t2.delivered_to, ["b-t2"])

    def test_path_visits_expected_edges(self):
        world, traces = S.scenario_basic()
        self.assertEqual(traces[0].path, ["edge-a", "edge-b"])
        self.assertEqual(traces[2].path, ["edge-b", "edge-c"])


class StaleRouteTest(unittest.TestCase):
    def test_outcome_is_arrival_order_independent(self):
        results = []
        for order in ("old-after-new", "new-after-old"):
            world, outcomes, trace = S.scenario_stale_route(
                arrival_order=order)
            self.assertTrue(trace.delivered, trace.describe())
            self.assertEqual(trace.delivered_to, ["b-t1"])
            self.assertEqual(trace.arrived_tenants(), [S.T1])
            outcomes_repr = [o for _, o in outcomes]
            self.assertIn("stale", outcomes_repr)
            results.append(trace.path)
        self.assertEqual(results[0], results[1])

    def test_stale_old_route_would_have_wrong_path(self):
        """Guard against a vacuous pass: the rejected route really is local."""
        world, outcomes, trace = S.scenario_stale_route()
        old = [r for r, o in outcomes if r.kind == "local"][0]
        self.assertEqual(old.out_port, "ap-t1")
        # the tunnel path was taken instead of a direct local port
        self.assertIn("tunnel", [h.action for h in trace.hops])


class NodeReplaceTest(unittest.TestCase):
    def test_tunnel_reaches_new_port_after_rebuild(self):
        world, data = S.scenario_node_replace()
        after = data["after"]
        self.assertTrue(after.delivered, after.describe())
        self.assertEqual(after.delivered_to, ["b-t1"])
        self.assertIn("edge-b2", after.path)
        self.assertNotIn("edge-b", after.path)
        decap = [h for h in after.hops if h.action == "decap"][0]
        self.assertEqual(decap.port_in, "tunnel-in2")

    def test_retired_identity_resolves_to_successor(self):
        world, data = S.scenario_node_replace()
        self.assertEqual(world.net.resolve("edge-b").node_id, "edge-b2")
        endpoint = world.net.resolve_endpoint(
            S.tenant_endpoint(S.T1, "edge-b"), tenant=S.T1)
        self.assertIsNotNone(endpoint)
        self.assertEqual(endpoint.node, "edge-b2")
        self.assertEqual(endpoint.port, "tunnel-in2")

    def test_late_updates_to_old_identity_land_on_successor(self):
        world, data = S.scenario_node_replace()
        self.assertTrue(all(o in ("installed", "superseded", "duplicate")
                            for _, o in data["late"]))
        # and they were installed under the *new* port names
        forwarder = world.sim.forwarders["edge-b2"]
        local = forwarder.table.lookup(S.T1, "overlay", S.ip("10.0.0.12"))
        self.assertEqual(local.out_port, "ap2-t1")
        remote = forwarder.table.lookup(S.T1, "overlay", S.ip("10.0.0.11"))
        self.assertEqual(remote.kind, "tunnel")
        self.assertEqual(remote.next_hop, S.tenant_endpoint(S.T1, "edge-a"))

    def test_old_node_stays_retired(self):
        world, data = S.scenario_node_replace()
        self.assertNotIn("edge-b", world.net.nodes)
        self.assertTrue(world.net.retired_nodes["edge-b"].retired)


class ReturnPathTest(unittest.TestCase):
    def test_both_directions_between_third_edges(self):
        world, traces = S.scenario_return_path()
        for trace, host in zip(traces, ("a-t1", "a-t2", "c-t1")):
            self.assertTrue(trace.delivered, trace.describe())
            self.assertEqual(trace.delivered_to, [host])

    def test_return_enters_through_tunnel_port(self):
        world, traces = S.scenario_return_path()
        enter = [h for h in traces[0].hops if h.node == "edge-a"][0]
        self.assertEqual(enter.port_in, "tunnel-in")
        self.assertEqual(enter.action, "ingress")


class UnattributedTest(unittest.TestCase):
    def setUp(self):
        self.world, self.traces = S.scenario_unattributed()

    def test_untagged_on_shared_port_is_dropped(self):
        trace = self.traces["untagged-shared"]
        self.assertFalse(trace.delivered)
        self.assertEqual(trace.drop_reason,
                         "unattributed:ambiguous-access-port")

    def test_tagged_on_shared_port_is_attributed(self):
        trace = self.traces["tagged-shared"]
        self.assertTrue(trace.delivered, trace.describe())
        self.assertEqual(trace.arrived_tenants(), [S.T1])

    def test_contradictory_tag_is_isolation_event(self):
        trace = self.traces["cross-tenant-tag"]
        self.assertFalse(trace.delivered)
        self.assertEqual(trace.drop_reason, "unattributed:tag-port-mismatch")
        self.assertEqual(trace.arrived_tenants(), [])

    def test_unknown_tenant_tag_dropped(self):
        trace = self.traces["unknown-tenant-tag"]
        self.assertEqual(trace.drop_reason, "unattributed:unknown-tenant-tag")

    def test_malformed_tag_is_not_filled_from_port(self):
        trace = self.traces["malformed-tag"]
        self.assertEqual(trace.drop_reason, "unattributed:malformed-tag")

    def test_quarantine_policy_mirrors_instead_of_dropping(self):
        world, traces = S.scenario_unattributed(policy_mode="quarantine")
        trace = traces["untagged-shared"]
        self.assertFalse(trace.dropped)
        self.assertTrue(trace.quarantined)
        self.assertEqual(trace.failures[0][1], "quarantine")

    def test_default_tenant_policy_is_explicit_and_audited(self):
        world, traces = S.scenario_unattributed(policy_mode="default-tenant")
        trace = traces["untagged-shared"]
        self.assertTrue(trace.delivered, trace.describe())
        self.assertEqual(trace.arrived_tenants(), [S.T1])
        # the reason records that no attribution was established
        reason = [h.note for h in trace.hops if h.action == "ingress"][0]
        self.assertTrue(reason.startswith("default-tenant:"), reason)
        # a contradictory tag is still an isolation event under this policy
        self.assertEqual(traces["cross-tenant-tag"].drop_reason,
                         "unattributed:tag-port-mismatch")


class SharedEndpointTest(unittest.TestCase):
    def test_source_attributes_when_endpoint_is_shared(self):
        world, traces = S.scenario_shared_endpoint()
        self.assertTrue(traces["source-t1"].delivered)
        self.assertEqual(traces["source-t1"].arrived_tenants(), [S.T1])
        self.assertTrue(traces["source-t2"].delivered)
        self.assertEqual(traces["source-t2"].arrived_tenants(), [S.T2])

    def test_unknown_source_dropped(self):
        world, traces = S.scenario_shared_endpoint()
        self.assertEqual(traces["source-unknown"].drop_reason,
                         "unattributed:unknown-tunnel-source")

    def test_explicit_tag_resolves_shared_endpoint(self):
        world, traces = S.scenario_shared_endpoint()
        self.assertEqual(traces["tagged-shared-endpoint"].arrived_tenants(),
                         [S.T2])


class IsolationGuardTest(unittest.TestCase):
    def test_route_to_other_tenant_port_is_refused(self):
        world, pairs = S.scenario_isolation_guard()
        trace = dict(pairs)["to-other-tenant-port"]
        self.assertFalse(trace.delivered)
        self.assertEqual(trace.drop_reason, "egress-port-owned-by-T2")
        self.assertEqual(trace.arrived_tenants(), [])

    def test_route_to_own_port_still_works(self):
        world, pairs = S.scenario_isolation_guard()
        trace = dict(pairs)["to-own-port"]
        self.assertTrue(trace.delivered)
        self.assertEqual(trace.delivered_to, ["a-t1"])


class CostComparisonTest(unittest.TestCase):
    def test_both_strategies_deliver_identical_traffic(self):
        results = S.compare_costs()
        self.assertEqual(set(results), {"ingress-bound", "per-packet"})
        for strategy, ledger in results.items():
            self.assertEqual(ledger["packets"], results["ingress-bound"]["packets"])

    def test_ingress_bound_is_cheaper_per_packet(self):
        results = S.compare_costs()
        self.assertLess(results["ingress-bound"]["per_packet_bits"],
                        results["per-packet"]["per_packet_bits"])

    def test_per_packet_pays_key_width_and_wire_tags(self):
        results = S.compare_costs()
        self.assertEqual(results["per-packet"]["tag_writes"], 8)
        self.assertEqual(results["ingress-bound"]["tag_writes"], 0)
        self.assertGreater(results["per-packet"]["route_key_bits_per_packet"],
                           results["ingress-bound"]["route_key_bits_per_packet"])

    def test_ingress_bound_pays_more_roots(self):
        results = S.compare_costs()
        self.assertEqual(results["ingress-bound"]["table_roots"], 6)
        self.assertEqual(results["per-packet"]["table_roots"], 3)


if __name__ == "__main__":
    unittest.main()
