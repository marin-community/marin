# Eval policy

An eval policy fixes a reproducible benchmark matrix—baseline models, curated
benchmarks, settings, and compliance thresholds—so model comparisons stay
comparable over time. Policies move through three stages across three layers:
**declare and run** (`experiments/evaluation/policy/`), **release and freeze**
(`lib/evalrecords/src/evalrecords/policy_release.py`), and **serve verified
cohorts** (`infra/marina/apps/evaldash/`).

```mermaid
flowchart LR
    subgraph Declare["Declare, Launch & Verify"]
        P["versions/<version>/\npolicy.py + evaluations.yaml"]
        PLAN["plan.py\ncompatibility, discovery,\nlaunch decisions"]
        LAUNCH["cli.py launch\nIris jobs via launch.py"]
        VERIFY["verify.py\ncompliance + thresholds"]
        REC[("Object storage:\nrecord.json + archive")]
        P --> PLAN --> LAUNCH --> REC
        REC --> VERIFY
    end

    subgraph Release["Release & Patch"]
        REL["cli.py release\n(release.py)"]
        TAG["Git tag\neval-policy-<version>\n(manifest + SHA-256)"]
        MAN[("Object storage:\npolicy-releases/<version>.json")]
        ADM["evalrecords.policy_release\nPolicyRelease + ReleaseAdmission"]
        REC --> REL
        REL -->|"1. tag & push first"| TAG
        TAG -->|"2. write immutable JSON"| MAN
        MAN --> ADM
    end

    subgraph Serve["EvalDash Cohorts"]
        ING["PostgresIngestor / Ingestor\n(app.py, results_db.py)"]
        DB[("Postgres:\npolicy_releases +\npolicy_releases_state")]
        VIEW["ScoredRecords & RunCatalog\n(metrics.py, catalog.py)"]
        UI["Panel, Compare,\nModel Detail, Models"]
        MAN --> ING --> DB --> VIEW --> UI
        ADM -.->|"shared admission rules"| VIEW
    end
```

## Layering

- **`lib/evalrecords/`** owns portable data models and compliance logic
  (`PolicyRunId`, `PolicyRelease`, `ReleaseAdmission`, archive checks). It does
  not import from `experiments/` or `infra/marina/`.
- **`experiments/evaluation/policy/`** owns policy version declarations, Git
  checkout inspection, compatibility checks, launch planning, release
  publishing, and the `policy` CLI.
- **`infra/marina/apps/evaldash/`** ingests `PolicyRelease` manifests from
  object storage into Postgres and applies `ReleaseAdmission` directly, without
  importing `experiments/` or checking out historical Git commits.

## Developing and releasing a policy

Creating a new policy (or patching an existing one) follows a linear path from
local declaration to a tagged release that EvalDash serves automatically:

```mermaid
flowchart TD
    D["1. Declare version\nversions/<version>/policy.py + evaluations.yaml\n(set base=... when patching)"] --> V["2. Validate & smoke test\npolicy show\npolicy launch --baselines --limit 20"]
    V -->|"fix config / exclusions"| D
    V --> M["3. Run full baselines from a clean commit\npolicy launch --baselines --priority batch"]
    M --> S{"4. Check status\npolicy status / verify"}
    S -->|"failed or unfinished"| M
    S -->|"flagged or invalid"| R["Fix & relaunch\npolicy launch --rerun RUN_ID"]
    R --> S
    S -->|"matrix complete"| PR["5. Merge policy PR to origin/main\n(if not already merged)"]
    PR --> DR["6. Dry-run release on origin/main\npolicy release --dry-run [--runs-from SHA]\n(inspect warnings & code diffs)"]
    DR --> PUB["7. Publish release\npolicy release [--runs-from SHA]\n(pushes tag, writes S3 manifest)"]
    PUB --> USE["8. Live in EvalDash & future evals\n• EvalDash ingests verified cohort\n• New models launch from tag eval-policy-<version>"]
```

1. **Declare the version**: Add `experiments/evaluation/policy/versions/<version>/`
   with `policy.py`, `evaluations.yaml`, and a short `README.md`, then register
   it in `versions/__init__.py`. Every baseline model must pin Hugging Face
   weight and tokenizer commit SHAs in the model catalog. If you are patching a
   released policy, set `base="<released-version>"` so unchanged evaluations
   carry forward automatically.
2. **Validate and smoke test**: Run `policy show --policy <version>` to inspect
   resolved context windows, thinking modes, output caps, and judges, then run
   a small smoke pass (`policy launch --policy <version> --baselines --limit 20
   --priority interactive`) to catch serving or grading issues before scaling
   up.
3. **Run full baselines from a clean commit**: Full runs must launch from a
   clean Git tree (dirty checkouts get `-dirty<tree>` and cannot be pinned).
   Either merge the policy declaration to `main` first and launch from
   `origin/main`, or launch from a clean commit pushed to `origin` and pass
   `--runs-from <sha>` when releasing.
4. **Monitor and resolve gaps**: Track progress with `policy status --policy
   <version>` and inspect individual runs with `policy verify`. Re-running
   `policy launch` automatically skips compliant, carried, and in-flight runs
   and resumes failed or unfinished attempts at the current commit; replacing
   an invalid or flagged run requires explicit `--rerun RUN_ID`.
5. **Dry-run and publish on `origin/main`**: From a clean checkout on
   `origin/main`, run `policy release --policy <version> --dry-run` (plus
   `--runs-from <sha>` if baseline runs came from another commit on `origin`)
   to confirm the matrix is complete and review any threshold warnings or
   evaluation-code diffs since earlier run commits. Then run without
   `--dry-run` to push `eval-policy-<version>` and write
   `policy-releases/<version>.json`.
6. **Serve and evaluate new models**: EvalDash picks up the new manifest on its
   next ingest pass and exposes `<version>` as a verified cohort with frozen
   baseline scores. To evaluate new checkpoints against the released policy,
   check out `eval-policy-<version>` and run `policy launch --policy <version>
   --model ...` (or `--model-config ...`).

## Commit-pinned run IDs and `inputs_digest`

Every policy run uses a deterministic ID parsed by `PolicyRunId`
(`lib/evalrecords/src/evalrecords/policy_runs.py`):

```text
policy-<version>-<model>-<evaluation>-<inputs_digest>-<commit>[-dirty<tree>]-a<attempt>
```

- **`inputs_digest`** hashes the model config, resolved evaluation settings,
  eval runtime, inference build pins, accelerator, and checkpoint digest,
  excluding the policy version. Because it is version-independent, a patch
  policy can detect unchanged baseline evaluations and carry forward the base
  release's run instead of re-running it.
- **`commit` and `attempt`** isolate runs across commits and retries. Completed
  runs are never overwritten; rerunning increments `a<attempt>`.
- **Dirty checkouts** carry a `-dirty<tree>` suffix for local testing. They
  fail compliance and cannot be pinned into a release.

## Launch decisions

For each `(model, evaluation)` pair, `experiments/evaluation/policy/plan.py`
performs a single object-storage listing (`discover_runs`) and picks one
explicit action in `decide()`:

```mermaid
flowchart TD
    START["(model, evaluation)"] --> C{"Carried from\nbase release?"}
    C -->|Yes| SC["SkipCarried\n(reuse base run)"]
    C -->|No| COMP{"Compliant run exists\nfor same inputs_digest?\n(restricted to release commit\nfor post-release models)"}
    COMP -->|Yes| SK["SkipCompliant\n(already done)"]
    COMP -->|No| RUN{"Active step lock\non latest attempt?"}
    RUN -->|Yes| SR["SkipRunning\n(in flight)"]
    RUN -->|No| ATT{"Latest attempt\nstate?"}
    ATT -->|"No attempt yet"| SUB1["SubmitRun (attempt 1)"]
    ATT -->|"Failed or unfinished\nat current commit"| SUB2["SubmitRun (resume same attempt)"]
    ATT -->|"Invalid or flagged\nwithout --rerun"| BLK["BlockedInvalid\n(refuse until --rerun ID)"]
    ATT -->|"Invalid or flagged\nwith --rerun ID"| SUB3["SubmitRun (next attempt)"]
```

A baseline whose served context window is below a benchmark's declared
`protocol.context_window` (or whose output cap exceeds the context window)
fails planning unless excluded in `Policy.exclusions`. Supplied models
auto-exclude incompatible benchmarks.

## Release manifests and patch chains

Once every non-excluded baseline evaluation has a compliant full run,
`policy release` (`experiments/evaluation/policy/release.py`) runs from a clean
commit on `origin/main` and writes a self-contained `PolicyRelease` manifest
containing:

1. **`runs`**: one pinned baseline run per `(baseline, evaluation)` with its
   `run_id`, `commit`, `inputs_digest`, `record_sha256`, `archive_version`,
   frozen `scores`, and optional `carried_from`.
2. **`evaluations`**: per-prompt-format evaluation identity, eval runtime,
   protocol context window, and agent token caps used to verify post-release
   runs directly.

Publishing writes the Git tag before object storage so releases stay atomic and
retryable:

1. Create and push annotated Git tag `eval-policy-<version>` containing the
   manifest JSON and its SHA-256 (passed via `git tag -F <tempfile>`).
2. Upload the immutable manifest to `policy-releases/<version>.json`. If upload
   is interrupted after the tag is pushed, retrying `policy release` recovers
   the manifest from the tag (`pending_release_from_tag`) and finishes writing
   it even if `origin/main` has moved on.

Once released, `policy launch` only runs that version from its tagged commit.
To patch a released policy, declare a new version with `base="<version>"`:
matching `inputs_digest` values let `launch` skip unchanged baseline runs and
`release` carry their pinned entries forward across patch chains.

## EvalDash ingestion and cohort overlays

```mermaid
sequenceDiagram
    participant CLI as policy release (v1.1, base=v1.0)
    participant S3 as policy-releases/
    participant ING as PostgresIngestor
    participant DB as Postgres (evaldash)
    participant VIEW as EvalDash Views

    CLI->>S3: Read v1.0.json and carry unchanged baselines (same inputs_digest)
    CLI->>S3: Push tag eval-policy-v1.1 and write v1.1.json
    ING->>S3: load_releases()
    ING->>DB: store_releases() under _lock_catalog
    Note over DB: Ignores stale probed_at and bumps serving<br/>generation only when manifests change
    DB->>VIEW: CatalogSnapshot(records, ReleaseAdmission)
    Note over VIEW: cohort_record(record, "v1.1") overlays<br/>version="v1.1" and pinned scores<br/>without mutating stored records or v1.0
```

- **Storage**: Migration `0005_policy_releases.py` adds `policy_releases` (one
  row per version) and `policy_releases_state` (probe timestamps and error,
  surfaced in `/status`). Scheduled Postgres ingest syncs manifests under
  `_lock_catalog` with monotonic `probed_at` guards so overlapping passes cannot
  roll back newer releases.
- **Pinned and carried runs**: `ReleaseAdmission.cohort_record(record, version)`
  overlays the selected cohort version and frozen manifest scores in memory.
  Underlying `record.json` objects and base cohorts stay unmodified, and carried
  runs appear under the patch cohort in panels, comparisons, model detail, and
  the Models directory.
- **Post-release runs**: Runs launched against a released policy commit are
  verified directly against `PolicyRelease.evaluations` (commit, clean tree,
  eval runtime, evaluation identity, served context window, and archive
  completeness).
- **Unreleased and legacy cohorts**: Versions without a release manifest fall
  back to `evalrecords.eval_policy.record_policy_violations`.

## Module map

| Path | Responsibility |
| --- | --- |
| `lib/evalrecords/src/evalrecords/policy_runs.py` | `PolicyRunId`, `Verdict`, served context window, token budgets, archive checks |
| `lib/evalrecords/src/evalrecords/policy_release.py` | `PolicyRelease`, `load_releases`, `release_violations`, `ReleaseAdmission` |
| `lib/evalrecords/src/evalrecords/rollout_results.py` | `score_curated_record` and `archive_context_window` |
| `experiments/evaluation/policy/schema.py` | `Policy`, `ComplianceThresholds`, catalog and HF-commit-pin validation |
| `experiments/evaluation/policy/versions/` | Policy version declarations (`policy.py` + `evaluations.yaml`) |
| `experiments/evaluation/policy/identity.py` | `CheckoutState`, `TargetModel`, version-independent `inputs_digest` |
| `experiments/evaluation/policy/plan.py` | Compatibility checks, single-listing `discover_runs`, `decide`, batching |
| `experiments/evaluation/policy/verify.py` | Compliance checks (`check_record`) and warning threshold evaluation |
| `experiments/evaluation/policy/release.py` | `release_candidate`, `publish`, `pending_release_from_tag`, `read_release` |
| `experiments/evaluation/policy/cli.py` | `show`, `launch`, `status`, `verify`, and `release` CLI commands |
| `infra/marina/apps/evaldash/migrations/0005_policy_releases.py` | `policy_releases` and `policy_releases_state` tables |
| `infra/marina/apps/evaldash/results_db.py` | Monotonic release sync, probe status, and atomic snapshot loading |
| `infra/marina/apps/evaldash/app.py`, `metrics.py`, `catalog.py` | Manifest ingestion, per-cohort score overlays, curated rejections, carried views |

## CLI reference

```bash
# Inspect resolved benchmarks, context windows, thinking modes, and caps
uv run python -m experiments.evaluation.policy.cli show --policy <version> [--model NAME]

# Launch baselines or supplied models (skips compliant, carried, or running)
uv run python -m experiments.evaluation.policy.cli launch --policy <version> \
  --baselines --priority batch [--evaluations a,b] [--limit 20] [--dry-run]

# Check matrix completion, compliance verdicts, and warnings
uv run python -m experiments.evaluation.policy.cli status --policy <version>

# Inspect specific run IDs in detail
uv run python -m experiments.evaluation.policy.cli verify --policy <version> RUN_ID...

# Freeze and publish from a clean origin/main commit
uv run python -m experiments.evaluation.policy.cli release --policy <version> [--runs-from SHA] [--dry-run]
```

See also [evaluation overview](evaluation.md) and `experiments/evaluation/policy/README.md`.
