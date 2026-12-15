# Atlas v2

Fresh, DB-first RL data ingestion and release pipeline built around isolated `atlas_v2_*` SQL tables, immutable write-once object storage, and receipt-gated stage execution.

## Architecture (9 + 3 Stages)

### Stage 0 — Spec Sync (`stages/spec_sync.py`)
Reconciles `origin/main` `RlDataSource` declarations into `atlas_v2_source_registry`. Computes component digests (`upstream`, `converter`, `env_spec`, `grader`), performs targeted downstream revocation via `DOWNSTREAM_CASCADE` when a component changes, and marks removed declarations `Removed`.

### Per-Source Loop (`runner.py`)
Every source advances through one unified loop from its earliest missing valid stage receipt:

1. `license_check` — Resolves SPDX licenses via `finestore.rl.licenses.license_verdict` (`LICENSE_RESOLVER_VERSION`).
2. `archive` — Resolves mutable upstream refs to immutable 40-char SHAs and writes raw files + manifest with inline SHA-256 verification.
3. `convert` — Converts archived raw files into schema-validated `TaskSpec` Parquet (reusing `origin/main` `CurationRecipe.convert` via `adapters/main_converter.py`).
4. `dedup` — Performs within-source deduplication, 63-bit MinHash fingerprinting, and static Atlas metadata extraction.
5. `build_env` — Runs multi-platform (`amd64` + `arm64`) Shellbox admission and launch-readiness hygiene checks (network policies, execution-user aliases, `AgentMachine`/`GraderMachine` placement, image pinning, POSIX `sh` setup-command compatibility), Dockerfile static checks + Daytona build/startup-timeout validation, and live backend start + setup smoke probes (`BackendStartProber`, including Daytona's 5 GB snapshot size limit) (`permissive` or `strict`).
6. `runtime_check` — Executes no-op and oracle controls concurrently (`MainTaskGraderBackend` / `ConcurrentRuntimeControlExecutor`) with LLM failure triage that holds infra failures `Pending` without revoking prior receipts.
7. `qc_review` — Samples tasks for LLM quality review; never excludes a source.
8. `decontaminate` — Scans retained tasks against pinned evaluation benchmarks (`permissive` remediates; `strict` excludes).
9. `commit_db` — Verifies all 8 prior receipts and that `spec_commit_sha` is an ancestor of `main`, then atomically flips the source to `Available`.

### Release Pipeline (`release/`)
1. `snapshot_db` — Freezes immutable load rows in `atlas_v2_loads` and `atlas_v2_load_sources`.
2. `compat_probe` — Validates `dist/measurements/*.json`, launches an ephemeral localhost `AtlasPreviewServer` pinned to the staged `load_id`, probes all API endpoints (`HttpApiProber`), and runs headless Chromium Playwright smoke (`HeadlessPlaywrightSmokeRunner`) across `/`, `/status.html`, `/difficulty.html`, and `/curriculum.html`.
3. `flip_live` — Atomically swaps `atlas_v2_current` to the staged `load_id` (decoupled from Marina code deploys) and rolls back automatically if post-flip smoke fails.

### Decoupled Async Enrichments (`enrichment/`)
- `env_condense` — Forks an `Available` parent with condensed Dockerfiles, enforcing exact prompt/answer/grader subset integrity, inheriting Stages `1/2/7/8`, and running fresh `5/6/9`.
- `grader_normalize` — Clusters duplicate graders across `Available` sources and queues targeted revocations.
- `cross_source_overlap` — Computes cross-source MinHash/prompt overlap clusters for UI deduplication groups.
- `qc_drop` — Prunes known-defective task rows from an `Available` source via either `--approach qc_panel` (stored Stage 7 QC panel verdicts joined strictly by canonical `TaskKey`) or `--approach math_grader_replies` (PR #12956 per-task math-grader reply checks over in-process Verifyit math tasks), and hands off to `atlas improve`: revokes `dedup` (cascading through `commit_db`, demoting to `Pending`), records a fresh `dedup` receipt over the pruned `tasks.parquet` with full qc_drop provenance, and leaves Stages `5..9` due for the next worker pass. Prompts, answers, and graders are never edited — retained rows must be exact members of the parent `tasks.parquet` — and the prior frozen Available load keeps serving until the next release cut.

## Core Invariants
1. **Single valid receipt per `(source_id, stage)`** enforced by a partial unique index (`WHERE revoked_at IS NULL`).
2. **Exclusive per-source and per-release TTL leases** with background heartbeat renewal and expiry takeover.
3. **Immutable write-once object storage** (`BaseObjectStore`: `LocalObjectStore` and `S3ObjectStore`) with SHA-256 verification on every read and write.
4. **Targeted revocation cascade** (`DOWNSTREAM_CASCADE`): fixing a container/runtime issue in Stage 5/6 never revokes `qc_review`.
5. **Merge-gated `Available` status**: `commit_db` refuses unmerged `spec_commit_sha`.
6. **Isolated `atlas_v2_*` schema**: never mutates live Atlas tables; clean-room CLI commands reject PostgreSQL DSNs.
7. **Globally unique task identity `(source_id, task.id)`**: `task.id` is unique only within its source; cross-source joins, difficulty/curriculum tables, and RL training consume the canonical `<source_id>::<task_id>` composite key from `taskcompendium.task_key` (`TaskKey`, `format_task_key`, `parse_task_key`), splitting on the first `::` (`source_id` never contains `::`).

## CLI Commands

```bash
# Sync origin/main source declarations into a local SQLite DB
uv run python -m experiments.post_training.atlas_v2.cli spec-sync --dsn /tmp/atlas_v2.db

# Show next-stage execution plan
uv run python -m experiments.post_training.atlas_v2.cli plan --dsn /tmp/atlas_v2.db

# Run one real origin/main source end-to-end through Stages 0..9 + snapshot_db + compat_probe (with Playwright)
uv run python -m experiments.post_training.atlas_v2.cli run-source --source AI-MO:numina_math --playwright

# Inspect status or revoke a stage with downstream cascade
uv run python -m experiments.post_training.atlas_v2.cli status --dsn /tmp/atlas_v2.db
uv run python -m experiments.post_training.atlas_v2.cli revoke --dsn /tmp/atlas_v2.db --source AI-MO:numina_math --stage convert --reason "converter update"

# Revoke from a stage (selective cascade) and re-queue a source through its remaining stages.
# Against PostgreSQL the revocation stands and the due stages are picked up by the next
# iris-worker pass; against a local SQLite DSN the due stages also execute locally.
uv run python -m experiments.post_training.atlas_v2.cli improve --dsn /tmp/atlas_v2.db --source AI-MO:numina_math --from-stage build_env --reason "qc_drop re-run"

# Prune known-defective task rows from the stored Stage 7 QC panel (verdicts bad/some_issues
# by default) and hand off to atlas-improve; --apply-improve also re-runs the due stages.
uv run python -m experiments.post_training.atlas_v2.cli qc-drop --dsn /tmp/atlas_v2.db --source Marin:thoughtcrime

# Verify 100% status/exclusion parity against live Atlas (read-only SELECT -> isolated local SQLite)
uv run python -m experiments.post_training.atlas_v2.cli verify-parity

# Project API read-model JSON for a load
uv run python -m experiments.post_training.atlas_v2.cli project-load --dsn /tmp/atlas_v2.db
```

## Verification

```bash
uv run pytest -o addopts="" tests/post_training/atlas_v2/ -v
uv run --with pyrefly pyrefly check experiments/post_training/atlas_v2 tests/post_training/atlas_v2
./infra/pre-commit.py $(find experiments/post_training/atlas_v2 tests/post_training/atlas_v2 -type f)
```
