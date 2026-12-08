"""mtov -- multi-tenant overlay forwarder simulator.

Public entry points are in :mod:`mtov.scenario` (fixtures and scenarios) and
:mod:`mtov.report` (audit and cost reports).  ``python -m mtov`` runs the
whole suite and prints the per-tenant audit and the strategy comparison.
"""

from .scenario import (  # noqa: F401
    T1,
    T2,
    World,
    build_world,
    compare_costs,
    scenario_basic,
    scenario_isolation_guard,
    scenario_node_replace,
    scenario_return_path,
    scenario_shared_endpoint,
    scenario_stale_route,
    scenario_unattributed,
)

from .report import audit, format_audit, format_costs  # noqa: F401

__all__ = [
    "T1", "T2", "World", "build_world", "compare_costs",
    "scenario_basic", "scenario_isolation_guard", "scenario_node_replace",
    "scenario_return_path", "scenario_shared_endpoint",
    "scenario_stale_route", "scenario_unattributed",
    "audit", "format_audit", "format_costs",
]
