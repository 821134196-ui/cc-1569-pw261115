"""Per-tenant auditing and cost reports.

The audit is the part a test can assert on: for every injected frame it
lists, per tenant, the path the frame actually walked, which tenant each
edge attributed it to, what finally received it, and -- when nothing did --
the precise reason.  A trace whose ``expected_tenant`` disagrees with any
arrival tenant, or that is reported delivered to the wrong tenant's host,
is an isolation failure regardless of how plausible the route looked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .sim import Trace

__all__ = [
    "AuditRow",
    "audit_trace",
    "audit",
    "format_audit",
    "format_costs",
]


@dataclass
class AuditRow:
    label: str
    expected_tenant: Optional[int]
    expected_host: Optional[str]
    status: str                       # delivered | dropped | quarantined | partial
    path: List[str]
    tenant_attribution: List[Tuple[str, Optional[int]]]
    arrived: List[Tuple[str, Optional[int]]]
    reason: Optional[str]

    @property
    def ok(self) -> bool:
        return self.status == "delivered"


def audit_trace(trace: Trace) -> AuditRow:
    arrived = trace.taken_tenants
    if trace.delivered and trace.expected_host is not None \
            and trace.delivered_to != [trace.expected_host]:
        status = "wrong-host"
    elif trace.delivered:
        status = "delivered"
    elif trace.quarantined:
        status = "quarantined"
    elif trace.dropped:
        status = "dropped"
    else:
        status = "partial"
    attribution = [
        (hop.node, hop.tenant)
        for hop in trace.hops
        if hop.action == "ingress"
    ]
    return AuditRow(
        label=trace.label,
        expected_tenant=trace.expected_tenant,
        expected_host=trace.expected_host,
        status=status,
        path=trace.path,
        tenant_attribution=attribution,
        arrived=arrived,
        reason=trace.failure_reason,
    )


def audit(traces: Sequence[Trace]) -> List[AuditRow]:
    return [audit_trace(t) for t in traces]


def format_audit(rows: Sequence[AuditRow]) -> str:
    width = max([len(r.label) for r in rows] + [12])
    lines = []
    header = (
        f"{'label'.ljust(width)}  {'status':12s}  {'expected':9s}  "
        f"{'path':32s}  {'arrived':28s}  reason"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for row in rows:
        expected = (f"T{row.expected_tenant}"
                    if row.expected_tenant is not None else "-")
        path = " -> ".join(row.path)
        arrived = ", ".join(
            f"{host}/T{tenant}" if tenant is not None else f"{host}/T?"
            for host, tenant in row.arrived
        ) or "-"
        lines.append(
            f"{row.label.ljust(width)}  {row.status:12s}  "
            f"{expected.ljust(9)}  {path:32s}  {arrived:28s}  "
            f"{row.reason or '-'}"
        )
    return "\n".join(lines)


def format_costs(results: Dict[str, Dict[str, object]]) -> str:
    """Side-by-side cost comparison for the two tenant-context strategies."""
    keys = [
        ("packets", "packets processed"),
        ("route_entries", "route entries (all nodes)"),
        ("route_entry_bits", "route entry key bits"),
        ("table_roots", "table roots"),
        ("root_bits", "table root bits"),
        ("static_bits", "static table bits"),
        ("binding_probes", "ingress binding probes"),
        ("tag_reads", "tenant tag reads"),
        ("tag_writes", "tenant tag writes"),
        ("route_probes_per_packet", "LPM probes / packet"),
        ("route_key_bits_per_packet", "route key bits / packet"),
        ("wire_bits_per_packet", "tenant bits read from wire / packet"),
        ("per_packet_bits", "total context bits / packet"),
    ]
    strategies = list(results)
    width = max(len(label) for _, label in keys) + 2
    line = f"{'metric'.ljust(width)}"
    for strategy in strategies:
        line += f"  {strategy:>16s}"
    out = [line, "-" * len(line)]
    for key, label in keys:
        row = f"{label.ljust(width)}"
        for strategy in strategies:
            value = results[strategy].get(key, "-")
            row += f"  {str(value):>16s}"
        out.append(row)
    ingress = results.get("ingress-bound", {})
    per_packet = results.get("per-packet", {})
    out.append("")
    out.append(
        "Lower is cheaper.  Both layouts share the same attribution rules "
        "and the same LPM semantics; the difference measured here is"
    )
    out.append(
        "the table layout and the tag transport.  Ingress-bound avoids "
        "the tenant id in the key and the per-packet tag,"
    )
    out.append(
        "at the price of one table root per (node, tenant).  Per-packet "
        "keeps a single root and pays 8 bits in every route key"
    )
    out.append(
        "plus 16 bits on each frame it emits with a tag -- work that is "
        "only worth it when frames actually carry tags."
    )
    if ingress and per_packet:
        out.append("")
        out.append(
            f"per-packet / ingress-bound per-packet cost ratio: "
            f"{per_packet.get('per_packet_bits', 0) / max(1e-9, ingress.get('per_packet_bits', 1)):.2f}x"
        )
    return "\n".join(out)
