# Difficulty v2

Difficulty v2 samples the active Atlas v2 population, runs resumable trials, and
publishes SQL aggregates into Atlas's existing Difficulty seal tables. Its only
code dependencies are `main` and the Atlas v2 stack in PR #12948. It does not
read any legacy Difficulty ledger or change running campaigns.

## Population and identity

D1 reads `atlas_v2_current` and the `Available` rows of `atlas_v2_load_sources`.
The final parquet URI, SHA-256, and row count are verified before sampling.
Task payloads use #12948's `TaskSpec.from_row` and embedded
`taskcompendium_spec`; absent or inconsistent canonical payloads fail the stage.
Every selected identity uses `taskcompendium.task_key.TaskKey`, including task
IDs that themselves contain `::`.

A panel is addressed by `(source_id, final_tasks_sha256, sample_size, seed)`.
D1 uses TaskCompendium's hashed cohort ordering within each `task_subset`,
then round-robins sorted subsets. The default sample is 100 tasks with seed 0;
smaller populations select all tasks. An unchanged panel survives a load flip
without reading its parquet again. Changing content, sample size, or seed creates
a new panel.

## Execution and resume

Run D1 and D2 on an Iris worker in the same region as the task and trace bucket.
The CLI requires Linux and canonical Iris job metadata matching `--region`.
The operator must declare the actual bucket region; the CLI does not discover
bucket locations. The module does not launch jobs or move artifacts between regions.

D2 acquires a `(panel_id, solver_id)` SQL lease with an atomic conditional
upsert. Another worker cannot claim a live lease, including with the same run ID.
The worker renews and checks ownership in the same transaction as each trial
receipt. Choose a lease TTL longer than the maximum individual trial duration;
expired workers cannot publish. There is no background heartbeat or polling.

Only missing or `infra_error` slots run on resume. Completed scores and
`invalid_task` receipts carry forward. Solver request parameters, protocol ID,
and attempt count are fingerprinted; changing them requires a new solver ID.
Each trace is a SHA-addressed JSONL object uploaded before its SQL receipt.
An interruption between these operations can leave an unreferenced trace;
resume still cannot duplicate a completed SQL slot.

Rollouts use `OpenAIChatClient` through the canonical `RolloutEngine` and
`ShellHarness`. The engine owns tool calls, task-machine setup, captured outputs,
placed grading, and cleanup on one event loop. TaskCompendium supplies
`grade_answer`/verifyit, fresh grading machines, and grading in the still-live
agent machine. Task environments and resource declarations are preserved.
Unsupported main-runtime capabilities fail preflight before solver dispatch.

Execution limits and machine budgets are explicit `runtime` settings included
in the solver fingerprint. The attempt plus cleanup deadline must fit inside
the cell lease. A remote judge needs a pinned `judge_base_url` and explicit
`--judge-token-env`; credentials are never serialized. Judge tasks without a
connection fail before dispatch, including answers that a deterministic judge
gate could otherwise decide. Infrastructure interruptions preserve partial
transcripts and never supply solver rewards. Binary workspace outputs are
base64-encoded in the immutable trace.

`DifficultyGap` is mandatory for unscored receipts, validated at the Python
write boundary and by a SQL check containing every enum member name. Free-text
errors stay in traces. Rewards must be finite and normalized to `[0, 1]`.

## Seals and status

D3 reads a consistent SQL snapshot and aggregates only the configured panel
and solver fingerprint. It counts scored tasks, scored and solved attempts,
mean reward, and missing slots. A solved attempt has reward exactly 1;
partial-credit rewards contribute to the mean but not the solve rate. Wilson
95% intervals reuse FineStore's implementation over scored attempts. No task
or trace objects are read during sealing.

A compact immutable manifest is uploaded before seals, cells, and the load
binding commit together. Repeating an unchanged seal returns the same snapshot;
progress creates a new immutable snapshot and replaces the load binding.
A failed upload leaves the previous binding intact.

The live schema contract supplied for `sealed_difficulty.py` is:

- `atlas_difficulty_seals(snapshot_id, manifest_uri, manifest_sha256, created_at)`
- `atlas_difficulty_seal_loads(load_id, snapshot_id)`
- `atlas_difficulty_seal_cells(snapshot_id, source_id, solver, cell JSONB)`

The reader itself is absent from both `main` and #12948. Tests exercise the
supplied table and JSON contract rather than importing code from a legacy
branch. Cell JSON preserves `protocol_id`, `registry_revision`, coverage,
rates, gaps, `measured`, and `state`. The persisted `measurement_status` uses
FineStore's `MeasurementStatus`: complete coverage is `measured`; terminal
unscored coverage is `blocked`; incomplete coverage is `pending`.
The UI states are `MEASURED`, `BLOCKED`, `PARTIAL`, and `NEEDS_ATTEMPTS`.

Protocol IDs are explicit configuration. Use a distinct ID for a new request
policy; this worker does not claim canonical v3 qualification for
arbitrary models or decoding settings.

D4 uses SQL aggregates only and is safe on a Mac. `--since 24h` counts currently
scored receipts committed during the last 24 hours, alongside total coverage,
per-solver cell states, and top gap counts. It includes Available sources with
no sampled panel as `NEEDS_ATTEMPTS`. This is a receipt delta, not a historical
reconstruction of earlier seals.

## Commands

Initialize against an Atlas v2 database. `schema.sql` is generated from the SQLAlchemy metadata and includes the existing seal tables with `IF NOT EXISTS`.
Initialization adds provenance columns and an index to existing PostgreSQL
prototype tables. Existing SQLite prototypes require a fresh staging database.

```bash
uv run python -m experiments.post_training.difficulty_v2.cli --dsn "$ATLAS_DSN" init
```

Supply a JSON solver list, for example:

```json
[{
  "solver_id": "small", "model": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
  "max_tokens": 16384, "temperature": 0.7, "attempts": 2,
  "protocol_id": "difficulty-v2-runtime-v1",
  "runtime": {
    "limits": {
      "max_turns": 32, "max_total_tokens": 131072,
      "model_turn_timeout": 600, "tool_turn_timeout": 120,
      "total_turn_timeout": 2400, "attempt_timeout": 3000,
      "verifier_timeout": 300, "cleanup_timeout": 30
    },
    "machine": {
      "network": "deny", "cpus": null, "memory_mb": null, "storage_mb": null,
      "gpus": 0, "startup_timeout": 300, "cleanup_timeout": 30
    },
    "command_timeout": 60, "judge_base_url": null, "judge_model": null
  }
}]

```

Inside the regional Iris worker, with task and output buckets in that region:

```bash
uv run python -m experiments.post_training.difficulty_v2.cli --dsn "$ATLAS_DSN" sample_panel \
  --region "$REGION" --sample-size 100 --seed 0
uv run python -m experiments.post_training.difficulty_v2.cli --dsn "$ATLAS_DSN" run_trials \
  --region "$REGION" --panel-id "$PANEL_ID" --solvers solvers.json \
  --base-url "$SOLVER_URL" --token-env SOLVER_TOKEN --timeout 600 \
  --shellbox-config shellbox.json --trace-root "$REGIONAL_TRACE_ROOT"
```

`run_trials` takes exactly one solver. `shellbox.json` is a canonical
`ShellboxConfig` document (`{"order":[]}` for in-process graders).
Seal and status accept the full solver list. Sealing refuses a list that would
unbind any solver in the current seal:

```bash
uv run python -m experiments.post_training.difficulty_v2.cli --dsn "$ATLAS_DSN" seal \
  --solvers solvers.json --manifest-root "$REGIONAL_MANIFEST_ROOT"
uv run python -m experiments.post_training.difficulty_v2.cli --dsn "$ATLAS_DSN" status \
  --solvers solvers.json --since 24h
```

## Import a frozen v17b seal

`import-seal` reads only `manifest.json` and the manifest-pinned compact
`attempts.jsonl`. It never opens ledger pointers, inventories, queues, provenance
files, or the partition ledger. Remote imports require a Linux Iris worker in
the bucket's actual region; GCS location and configured S3 signing region are
checked before reading. Small local fixtures are supported for offline tests.

The importer verifies the complete compact file's size and SHA-256, the scored
count, unique original attempt IDs, and task-version consistency before committing.
Panels, scored trials and the import receipt commit together. Repeating the same
snapshot is a no-op; changed content or conflicting task identities fail. Batches
preserve every scored record, including repeated observations of a task.
Unscored legacy reason strings are not written into the new taxonomy.

The e760ce2f seal manifest was verified against the live registry SHA-256
`4baffc09bb4d56fd915ae7f5a3285742363c8d4d42f7d62710d23e8605fca572`.
Its summary declares 67,388 scored outcomes. This implementation was checked
against bounded row samples; the full production archive has not been imported.

```bash
uv run python -m experiments.post_training.difficulty_v2.cli import-seal \
  --dsn "$ATLAS_DSN" --manifest-uri "$FROZEN_SEAL_MANIFEST" \
  --manifest-sha256 4baffc09bb4d56fd915ae7f5a3285742363c8d4d42f7d62710d23e8605fca572
uv run python -m experiments.post_training.difficulty_v2.cli --dsn "$ATLAS_DSN" seal \
  --import-snapshot-id e760ce2f7bcb12c3b83e2bf7098bffc01979099a9bb5025dd9f42f7001645270 \
  --manifest-root "$REGIONAL_MANIFEST_ROOT"
```

Historical panels have unknown sampling seed (`NULL`), preserve their original
protocol/registry/queue context, and hash the observed `(task_id, task_sha256)`
inventory. Original attempt IDs are retained; `attempt_idx` is a stable ordinal
within each task/solver ordered by `(recorded_at, attempt_id)`. The compact file
URI and checksum supply immutable evidence; unavailable token/latency metrics use
zero placeholders. No legacy trace objects are read.

These inventory hashes are distinct from Atlas v2 final-parquet pins. Active-load
sampling, status and sealing exclude historical panels. Historical D3 aggregation
uses the namespace `frozen:<original snapshot_id>` and discovers solvers from SQL.
It preserves raw outcome counts and observed rates under `frozen-history-v1`, with
`origin=frozen_archive` and `MeasurementStatus.NOT_MEASURED`. It does not claim v3
qualification or population equivalence. This leaves the active Atlas load and
its seal binding untouched. A cutover still needs an explicit check that task
versions, admission and grading protocols match; the importer does not invent
that equivalence or replay legacy qualification policies.

## Local verification

```bash
uv run pytest tests/post_training/difficulty_v2/ -q
uv run pytest tests/post_training/difficulty_v2/ -q \
  --difficulty-postgres-dsn postgresql+psycopg2://localhost/difficulty_test
uv run python -m experiments.post_training.difficulty_v2.db > /tmp/difficulty-schema.sql
diff -u experiments/post_training/difficulty_v2/schema.sql /tmp/difficulty-schema.sql
uv run pyrefly check
uv run pyrefly check experiments/post_training/difficulty_v2/*.py
./infra/pre-commit.py --all-files --fix
./infra/pre-commit.py --review --calling-agent=codex
```

The PostgreSQL test option uses a fresh schema per test and drops that schema
on completion. It requires a disposable local database with schema-creation
privileges. Performance targets require measurement on the production-sized
population; the small offline suite does not establish them.
