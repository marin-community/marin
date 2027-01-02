# Source queue

Turns the burn-down list in marin-community/marin#12649 into a working queue:
every source the issue names, split into an RL queue and an independent SFT
queue, editable in the browser, reconciled against the Atlas catalog.

The app is a Marina package with a FastAPI backend and plain HTML/JavaScript
frontend. Its state lives in the application's own Postgres schema.

## Queues

- **RL queue** — every RL source, with a Marin development priority (P0–P3) and
  an order that a drag or the "Order by priority" button rewrites.
- **SFT queue** — every SFT source, ordered on its own, without priorities.

Each row shows its name and link, kind, queue state, priority and reason, the
issue's category or blocking reason, licence notes, owner, notes, the issue row
it came from, and the Atlas source id with the Atlas status that the last
reconciliation recorded.

Queue states are `not started`, `in progress`, `blocked`, `ingested` and
`rejected`. Checking a source off records who did it and when; reopening clears
both. Every change, including the ones the seed and the reconciliation make,
appends a row to `source_events`, and the UI exposes that history per source and
globally.

## Where the rows come from

`seed.py` parses `tests/fixtures/issue-12649.md`, the snapshot of the issue body
and all its comments. Sources come from the tables in that text; a table row
that names several datasets (for example the grouped eval-only and FineEnvs
rows) becomes one queue row per dataset. `tests/test_seed.py` fails when the
snapshot names a source the queue does not hold.

```bash
# refresh the snapshot and regenerate the committed rows against the live catalog
curl -sSL https://atlas.oa.dev/api/sources -o /tmp/atlas-sources.json
uv run --no-project python seed.py --atlas /tmp/atlas-sources.json --write
```

The parsed state comes from the issue's own grouping: repair sections are `in
progress`, the blocked candidates are `blocked`, terminal sections are
`rejected`, and everything not started is `not started`. The issue's priority
column is preserved as `issue_priority`.

## Priorities

`server/priorities.py` holds the approved Marin-development priority (P0–P3) and
its one-line reason for every RL source, and the migration applies them once.
Rows whose domain or verifier the issue never states carry a `needs_review`
reason instead of silent confidence: the row shows a **needs review** badge, and
a person clears it with **Reviewed**, which the audit history records. SFT
sources are ordered rather than prioritised.

Closed sources (terminal closures, eval-only, skip, rejected) are `rejected` and
carry P3; their priority only matters if someone reopens the row.

## Atlas reconciliation

The regeneration step reconciles against `https://atlas.oa.dev/api/sources`: it
checks off every row whose Atlas source is `Available`, records `atlas-reconcile`
as the actor, and keeps the Atlas status on the row. The released app repeats the reconciliation on demand
from the browser ("Reconcile with Atlas"); it never demotes a row and never
reverses a rejection, it only reports the conflict.

`POST /api/reconcile` needs no arguments and returns how many rows were newly
ingested.

## Develop

```bash
uv run marina validate infra/marina/apps/source_queue
uv run marina release infra/marina/apps/source_queue --dry-run --json
uv run marina release infra/marina/apps/source_queue --local --json
```

Then, against the revision URL the local release prints:

```bash
curl -sS "$ORIGIN/a/fd307791-de6e-4d59-b89d-721a2ad64f8a/api/board" | head -c 400
```

`uv run pytest infra/marina/apps/source_queue` runs the parser, parity and queue
tests against a disposable database.
