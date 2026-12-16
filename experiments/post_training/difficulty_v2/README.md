# Difficulty v2

Difficulty v2 samples the active Atlas v2 population, runs resumable trials, and
publishes SQL aggregates into Atlas's Difficulty seal tables. The pipeline
builds on the Atlas v2 stack in PR #12948.

## Population and identity

D1 reads `atlas_v2_current` and the `Available` rows of `atlas_v2_load_sources`.
Before sampling, D1 verifies the parquet digest and row count against the source pin.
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

Rollouts use `rolloutengine.chat.ChatModel` over `openai.AsyncOpenAI` through the canonical `RolloutEngine` and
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

D3 aggregates the configured panel and solver fingerprint from SQL receipts.
Direct PostgreSQL uses one snapshot, and Marina reads one snapshot per solver.
Sealing counts scored tasks, scored and solved attempts,
mean reward, and missing slots. A solved attempt has reward exactly 1.
All scored rewards contribute to the mean. The solve rate weights each scored
attempt equally. FineStore computes an approximate Wilson 95% interval
using independent tasks and full correlation within each task. The effective
sample size is the square of the scored attempt count divided by the sum of
squared per-task counts. [Cluster design effect derivation](https://www150.statcan.gc.ca/n1/en/pub/12-001-x/1999001/article/4718-eng.pdf).

A compact immutable manifest is uploaded before SQL publication. Direct
PostgreSQL connections commit the seal, its cells, and the load binding
together. Marina commits each statement separately and updates the binding
only after writing the seal and every cell. A concurrent publisher that changes
the binding to a different snapshot causes the older publication to fail and
requires a retry. Repeating an unchanged seal returns the same snapshot.
A failed upload leaves the previous binding intact.

Atlas preview’s `/api/difficulty` reads the requested, pinned, or active
load binding and returns its published seal and cells from SQL. Cell JSON preserves
`protocol_id`, `registry_revision`, coverage, rates, gaps, `measured`, and
`state`. The persisted `measurement_status` is `measured` for complete coverage,
`blocked` for terminal unscored coverage, and `pending` for incomplete coverage.
The UI states are `MEASURED`, `BLOCKED`, `PARTIAL`, and `NEEDS_ATTEMPTS`.
The deployed Track 1 applet needs a separate cutover that maps Atlas v2
source pins to legacy declaration digests, reconciles the seal table columns,
and consumes the published interval.

Protocol IDs are explicit configuration. Use a distinct ID for a new request
policy; this worker does not claim canonical v3 qualification for
arbitrary models or decoding settings.

D4 uses SQL aggregates only and is safe on a Mac. `--since 24h` counts currently
scored receipts committed during the last 24 hours, alongside total coverage,
per-solver cell states, and top gap counts. It includes Available sources with
no sampled panel as `NEEDS_ATTEMPTS`.

## Commands

Initialize against an Atlas v2 database. The generated [SQL schema](schema.sql)
creates the Difficulty tables and the Atlas v2 seal tables.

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
The importer stores outcomes in `atlas_difficulty_frozen_outcomes`, keyed by
snapshot and original attempt ID. The import is atomic on direct PostgreSQL
connections and resumes by batch over `marina://`. Repeating a completed
snapshot is a no-op. Changed content or conflicting task versions fail.
Each stored row preserves its original task digest, reward, timestamp,
solver protocol, registry revision, and queue digest.

```bash
uv run python -m experiments.post_training.difficulty_v2.cli import-seal \
  --dsn "$ATLAS_DSN" --manifest-uri "$FROZEN_SEAL_MANIFEST" \
  --manifest-sha256 "$FROZEN_SEAL_SHA256"
uv run python -m experiments.post_training.difficulty_v2.cli --dsn "$ATLAS_DSN" seal \
  --import-snapshot-id "$FROZEN_SEAL_SNAPSHOT_ID" \
  --manifest-root "$REGIONAL_MANIFEST_ROOT"
```

Historical sealing writes a standalone manifest with observed counts and rates
grouped by source, solver, protocol, registry revision, and queue. The manifest
references the original import receipt. Active-load publication uses only
trials collected against Atlas v2 final-parquet pins. If a prototype previously
imported this snapshot into its trial tables, re-run `import-seal` with the same
pinned manifest to populate the archive before sealing.

## Local verification

```bash
uv run pytest tests/post_training/difficulty_v2/ -q
uv run pytest tests/post_training/difficulty_v2/ -q \
  --difficulty-postgres-dsn postgresql+psycopg2://localhost/difficulty_test
```

The PostgreSQL test option uses a fresh schema per test and drops that schema
on completion. It requires a disposable local database with schema-creation
privileges. Performance targets require measurement on the production-sized
population; the small offline suite does not establish them.
