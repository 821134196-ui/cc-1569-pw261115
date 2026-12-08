# mtov — local multi-tenant overlay forwarder

A simulator and reference implementation of an edge forwarder for a local
multi-tenant overlay network, plus a synthetic network that reproduces the
operational cases the forwarder has to survive.

No third-party dependencies; Python 3.10+.

```bash
python3 -m mtov            # whole suite: audits + cost comparison
python3 -m unittest discover -s tests -v
```

---

## The problem this models

Two tenants use **overlapping overlay subnets** — both are configured with
`10.0.0.0/24`, and the same address `10.0.0.11` is a different physical host
for each tenant. Each tenant is mapped onto its own underlay range
(`10.10.1.0/24`, `10.10.2.0/24`), so the same overlay address resolves to
different tunnel endpoints depending on the tenant.

An edge receives two kinds of frames:

* **tagged frames** from tenant hosts that carry the tenant per packet;
* **untagged frames** from ports dedicated to one tenant, where the port
  itself is the attribution.

During migration the control plane sends both the **old** mapping (deliver
to a local port) and the **new** mapping (tunnel to the destination edge),
and either may arrive first or late.

## Structure

| module | responsibility |
| --- | --- |
| `mtov/model.py` | `Frame`, `LocalRoute`, `TunnelRoute`, `TenantBinding`, version rank |
| `mtov/table.py` | tenant-qualified LPM tables, two layouts, cost ledger |
| `mtov/plane.py` | topology, node identity/retirement, control-plane queue |
| `mtov/edge.py` | attribution, routing, egress and isolation guards |
| `mtov/sim.py` | traces: path, arrivals, drop reasons |
| `mtov/scenario.py` | the shared-overlay fixture and the six scenarios |
| `mtov/report.py` | per-tenant audit and cost comparison |
| `mtov/__main__.py` | CLI |

## Attribution

The tenant is resolved from the most authoritative source available, in
this order:

1. **per-packet tag** — if the wire format carries one and it is intact.
2. **ingress binding** — the access port is dedicated to exactly one tenant;
   or the tunnel destination endpoint is registered to exactly one tenant.
3. **tunnel source** — if several tenants share one endpoint, the outer
   underlay source is matched against the *sending edge's* bindings.
4. otherwise **unattributed**.

Unattributed is a distinct state from "belongs to tenant X". It is never
guessed from the payload, the source MAC, or a neighbouring port. The
policy decides what happens to it:

* `drop` (default) — discard with an audit reason;
* `quarantine` — mirror to a probe port and count it separately;
* `default-tenant` — explicitly configured fallback, only legitimate on a
  single-tenant edge.

A tag that *contradicts* the ingress binding (T2's tag on T1's dedicated
port) is an isolation event (`Attribution.hard`) and is dropped even though
the tag is readable. It is not a routing decision, so no unattributed
policy can soften it: neither quarantine nor a configured default tenant
may place the frame on a tenant the sender did not ask for.

### Why malformed ≠ untagged

`Frame.tenant_tag is None` means the wire format has **no** tenant field
(untagged access frame, or a frame inside an underlay tunnel).
`UNKNOWN_TENANT` means a vendor was expected on the wire but could not be
read. Collapsing the two would silently assign a malformed-tag frame to the
ingress port's tenant — exactly the leak the design is trying to prevent.

## Route tables: the two layouts

Both implement identical longest-prefix matching and identical versioning.
They differ only in where the tenant context lives:

* **ingress-bound** (`PerTenantTable`) — one LPM table per tenant; the
  tenant is resolved once from the ingress and selects the table. No tenant
  field in any key.
* **per-packet** (`FlatTable`) — one LPM table for the node; every key is
  `(tenant, space, prefix)` and the tenant must be carried into every
  lookup.

### Versioning

Every route carries an `epoch` and a kind. Installation order is
irrelevant:

```
rank = (epoch, {"local": 0, "tunnel": 1}[kind])
```

Newest epoch wins; at equal epoch the migrated (tunnel) mapping wins. A
lower-ranked arrival is rejected as `stale`; an equal-ranked redelivery is
a `duplicate` no-op. This is what makes a late old route harmless, and it
is asserted to be independent of arrival order in
`test_scenarios.StaleRouteTest`.

## Cost comparison

`mtov.report.format_costs` replays *identical* traffic through both
strategies and prints a deterministic accounting model — not a wall-clock
benchmark. It counts static state (entries, entry key bits, table roots)
and per-packet work (LPM probes, key bits, tag reads/writes, underlay
source reads).

Current fixture (`python3 -m mtov costs`):

| metric | ingress-bound | per-packet |
| --- | --- | --- |
| route entries | 18 | 18 |
| route entry key bits | 702 | 846 |
| table roots | 6 | 3 |
| static table bits | 1236 | 1188 |
| ingress binding probes | 14 | 8 |
| tenant tag reads / writes | 0 / 0 | 6 / 8 |
| route key bits / packet | 39.0 | 47.0 |
| tenant bits read / packet | 7.0 | 10.9 |
| **total context bits / packet** | **46.0** | **70.4** |

Reading:

* **per-packet** pays **+8 bits in every route key** and **16 bits on every
  tagged frame**, so it is ~1.5× the per-packet context work here;
* **ingress-bound** pays **one table root per tenant per node** (6 roots vs
  3) — a small fixed cost that vanishes against per-packet work at any
  realistic traffic rate;
* both strategies share the same attribution rules; the measured difference
  is the table layout plus tag transport;
* ingress-bound is cheaper when attribution comes from port ownership, which
  is the common case on dedicated access ports;
* per-packet pays for tags on every frame it emits. That transport is what
  lets an unattributed-looking frame (shared island, shared tunnel endpoint)
  still be attributed correctly, and it does not depend on which port a
  node happens to own.

Both strategies route the same traffic to the same hosts; the comparison
asserts that before reporting costs.

## Scenarios

`python3 -m mtov` runs all of them; each prints the per-tenant audit
(actual path, attribution at each edge, arrival, and drop reason).

| scenario | what it reproduces |
| --- | --- |
| `basic` | T1/T2 same-tenant forwarding over the *same* overlay address; each tenant reaches its own host |
| `stale` | old local mapping delivered **after** the migrated tunnel mapping; both orders give the same path |
| `replace` | edge-b rebuilt with new access/tunnel ports; in-flight updates addressed to the old identity land on the successor; tunnels re-point to the new port |
| `return` | traffic from edge-c into edge-a over the tunnel ingress, both tenants, and the reverse direction |
| `attribution` | untagged-on-shared (drop), tagged-on-shared (ok), cross-tenant tag (drop), unknown tag, malformed tag, tag on the tunnel ingress |
| `shared` | one underlay endpoint shared by both tenants; attribution falls back to the underlay source; unclaimed source is dropped |
| `isolation` | a mis-installed route pointing T1's frame at T2's dedicated port is refused at egress |

`--policy drop|quarantine|default-tenant` selects the unattributed policy for
the attribution section (`python3 -m mtov attribution --policy quarantine`).

### Isolation guard

Reachability and isolation are checked separately. The table is
authoritative for *can I reach this*, but `_egress_local` refuses to place a
tenant's frame on a port dedicated to another tenant, and the simulator's
arrival record keeps the tenant so an audit can prove which tenant actually
received each frame (`Trace.taken_tenants`). This matters precisely because
overlapping subnets make a wrong-but-plausible route look correct.

## Tests

40 tests, `unittest` only:

* `tests/test_table.py` — LPM, tenant qualification under overlap, the
  versioning matrix, static accounting, cost-model sanity.
* `tests/test_scenarios.py` — paths, attribution reasons, drop reasons,
  node replacement, return path, isolation, and identical outcomes across
  strategies.

Every assertion about a path also asserts the tenant of every arrival, so a
"successful" delivery to the wrong tenant's host fails the test.  The
attribution matrix is exercised under all three unattributed policies.

## Deliberate non-goals

* No real sockets, no timers, no concurrency: the control plane delivers
  updates when the scenario says so, so ordering cases are reproducible
  rather than racy.
* The cost model is an accounting model, not measured latency or memory.
* LPM is a per-prefix-length dict of aligned CIDR blocks. It is correct and
  easy to audit; a production forwarder would use a trie or TCAM and the
  ledger lines up with those key widths.
