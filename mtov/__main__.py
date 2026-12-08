"""Run the full scenario suite: per-tenant audit and cost comparison."""

from __future__ import annotations

import argparse
import sys

from . import scenario as S
from .report import audit, format_audit, format_costs


def _section(title: str) -> None:
    print()
    print("=" * len(title))
    print(title)
    print("=" * len(title))


def run_basic() -> None:
    _section("basic: same-tenant forwarding over overlapping addresses")
    world, traces = S.scenario_basic()
    print(format_audit(audit(traces)))


def run_stale() -> None:
    _section("stale route: old mapping delivered after the migrated one")
    for order in ("old-after-new", "new-after-old"):
        world, outcomes, trace = S.scenario_stale_route(arrival_order=order)
        print(f"\nupdate delivery order: {order}")
        for route, outcome in outcomes:
            print(f"  {route.describe():62s} -> {outcome}")
        print()
        print(trace.describe())


def run_replace() -> None:
    _section("node replacement: new port, late updates, re-pointed tunnels")
    world, data = S.scenario_node_replace()
    for key in ("before", "after", "back"):
        print()
        print(data[key].describe())
    print("\nupdates addressed to the retired identity 'edge-b':")
    for route, outcome in data["late"]:
        print(f"  {route.describe():62s} -> {outcome}")
    print(f"\nresolved T1 endpoint at edge-b: "
          f"{data['endpoint'].describe()}")


def run_return_path() -> None:
    _section("return path: three edges, two tenants, both directions")
    world, traces = S.scenario_return_path()
    print(format_audit(audit(traces)))


def run_attribution(policy_mode: str = "drop") -> None:
    _section(f"unattributed frames (policy={policy_mode})")
    world, traces = S.scenario_unattributed(policy_mode=policy_mode)
    print(format_audit(audit(list(traces.values()))))
    print()
    print("not delivered, and why:")
    for name, trace in traces.items():
        if trace.dropped or trace.quarantined:
            print(f"  {name}: {trace.failure_reason}")


def run_shared_endpoint() -> None:
    _section("shared tunnel endpoint: attribution from the underlay source")
    world, traces = S.scenario_shared_endpoint()
    print(format_audit(audit(list(traces.values()))))


def run_isolation() -> None:
    _section("isolation guard: route pointing at the other tenant's port")
    world, pairs = S.scenario_isolation_guard()
    print(format_audit(audit([trace for _, trace in pairs])))


def run_costs() -> None:
    _section("cost comparison: ingress-bound vs per-packet tenant context")
    results = S.compare_costs()
    print(format_costs(results))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mtov", description=__doc__)
    parser.add_argument(
        "only", nargs="?", default="all",
        choices=["all", "basic", "stale", "replace", "return", "attribution",
                 "shared", "isolation", "costs"],
        help="run a single section",
    )
    parser.add_argument("--policy", default="drop",
                        choices=["drop", "quarantine", "default-tenant"],
                        help="unattributed policy for the attribution section")
    args = parser.parse_args(argv)
    sections = {
        "basic": run_basic,
        "stale": run_stale,
        "replace": run_replace,
        "return": run_return_path,
        "attribution": run_attribution,
        "shared": run_shared_endpoint,
        "isolation": run_isolation,
        "costs": run_costs,
    }
    if args.only == "all":
        sections["attribution"] = lambda: run_attribution(args.policy)
        for fn in sections.values():
            fn()
    elif args.only == "attribution":
        run_attribution(args.policy)
    else:
        sections[args.only]()
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
