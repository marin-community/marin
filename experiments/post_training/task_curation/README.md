# Task data curation

[Dataset declarations](datasets/README.md) feed TaskSpec conversion and the RL
Data Atlas through [all_sources()](sources.py). See the
[reference](../../../docs/references/task-curation.md) for source fields, grading,
reviewed SAMPLE/FULL campaigns and artifact outputs.

## Task sets

[Define and lock a task set](../../../docs/references/task-curation.md#define-and-lock-a-task-set)
from a FULL campaign's admitted corpus. The definition records selection policy,
and the lock pins source manifests and the version used by the RL launcher.

## EvalLite

[EvalLite](../../../docs/references/task-curation.md#evallite) is a heldout panel
graded during RL runs. Its published manifest records its sources, active
membership and reference-model measurements.

## Snowball training selections

Snowball and Mochi read the Snowball 100K training lock and the EvalLite
evaluation lock. The [mixed selection's release record](https://github.com/marin-community/marin/pull/11728)
includes its run evidence.

## Source collapse

The cross-source duplicate map also decides which sources Atlas folds under a
canonical parent. `experiments/post_training/task_curation/cross_source_dedup.py`
attributes every duplicate task to the canonical source that holds it, and
`taskcompendium.source_fingerprints.collapse_contained_sources` folds a source
under the owner that holds at least `CONTAINMENT_COLLAPSE_THRESHOLD` (0.95) of
its tasks, electing one canonical parent per containment component. The fold is
written to `atlas_v2_duplicate_groups`, the table the catalog already nests rows
with, so a folded source keeps its own row for provenance and stops counting as
a separate Available source.

Selection consumes the same map through `DuplicateMapIndex`; bind it with
`task_selection_step(curated, recipe, duplicate_map=step)`. The rule, the API
surface, the drift `collapsed_sources` bucket and the operational commands are in
the [Atlas reference](../../../docs/references/rl-data-atlas.md#collapsed-duplicate-sources).

## Local conversion loop

From the repository root:

```bash
uv run --with-editable './lib/taskcompendium[pipeline]' python \
  -m experiments.post_training.task_curation.driver --mode quick --run \
  --source tasktrove-calendar --source tasktrove-math_prism \
  --output-root /tmp/task-curation-pass-1
```

QUICK uses local Zephyr, downloads pinned inputs once, and converts every selected
row. It preserves converter rejections and known reviewed defects; it skips
review, grader execution, resource admission and deduplication. Outputs are
`normalize/*.parquet`, `manifest.json` and `campaign.json`, with no admitted
`final/` view. Failed sources are recorded while the rest continue.

Evaluation sources also use QUICK, with stricter publication checks that preserve
the complete benchmark population. They publish canonical TaskSpec rows and
evaluation protocol sidecars. See [evaluation tasks](../../../docs/references/evaluation-tasks.md)
for declarations, outputs and the standard evaluation driver.
`experiments.evaluation.preparation` binds `EvaluationCorpusRecipe` inputs to
`taskcompendium.pipeline.evaluation.publish_evaluation_corpus`. Evaluation
configuration and prompt compilation belong to `experiments/evaluation/`;
shot counts are recorded with the resulting immutable tasks. Shared curation
provides acquisition and inventory/catalog integration. Evaluation
protocols use schema version 3 from `taskcompendium.evaluation.spec`; source
adapters live under `taskcompendium.importers` and `taskcompendium.convert`,
including reusable benchmark modules in `taskcompendium.importers.evalchemy`.

Select `--mode quick`, `sample` or `full`, or resume with `--corpus` as described
below. Omit `--run` to print a plan without downloading, converting or starting
workers. QUICK preserves named sources in request order, ignoring repeated names.
SAMPLE/FULL select sources in catalog order. Omitting `--source` selects runnable
training sources. Select evaluation sources explicitly with `--mode quick`.
Local QUICK needs no review model, controller, worker image or
coordinator settings.

Remote artifacts default to `s3://marin-us-east-02a/marin` on CW, independently
of the ambient `MARIN_PREFIX`. Use `--artifact-root URL` for an explicit override;
local `--cache-dir` takes precedence. Keep each retained campaign's
`--output-root` or `--report-path` in a new versioned directory in that bucket.

Repeat `--source` for a cohort and use a fresh output root each pass. Downloads
are cached under `~/.cache/marin` (`--cache-dir` overrides this).
`--input-root PATH` uses already staged files from the declared revision;
`--input NAME PATH` overrides an auxiliary input. `--output-root` selects QUICK
outputs; reviewed local runs use `--report-path` for their report location.

For a local fixture, replace `--input-root` with
`--input-file LOGICAL_PATH LOCAL_FILE`, repeated as needed. The logical path must
match the source declaration. These files become the selected primary inputs;
the manifest records their physical paths and SHA-256 while preserving logical
row IDs. Auxiliary inputs still use overrides or the download cache.

### Reviewed local loop on real sources

Use `--cache-dir` with SAMPLE or FULL to run the same reviewed pipelines on a
local Zephyr pool. Pinned downloads and source artifacts live in that directory;
unchanged graphs are reused on the next invocation. SAMPLE processes each
source's panel, while FULL expands sources accepted by its panel review.

```bash
uv run --with-editable './lib/taskcompendium[pipeline]' python \
  -m experiments.post_training.task_curation.driver \
  --mode sample --cache-dir ~/.cache/marin/rl-curation \
  --source aime24 --source svamp --quality-sample-size 5 \
  --assess --assessment-sample-size 3 --excluded-sample-size 2 \
  --max-workers 2 --concurrent-sources 1 --review-concurrency 1 \
  --review-mode chat --model-revision YOUR_GLM_REVISION \
  --base-url YOUR_GLM_ENDPOINT --run
```

Local reviewed runs need no worker image or controller for in-process graders.
The default report is `CACHE_DIR/campaigns/campaign.json`, with its retained run
catalog beside it. `--report-path` chooses another report
location. Review requests are cached under `CACHE_DIR/review-cache` unless
`--review-cache` selects another location. `GLM_BULK_TOKEN` supplies credentials.
Package-backed and image graders retain their normal environment prerequisites.
`--image-backend daytona` selects a remote image grader for local curation.
`--image-backend iris` requires an authenticated Iris driver inside the
execution cluster with Pod networking; a controller URL alone is insufficient.
Worker-image and coordinator flags apply only to Iris execution.
Use `--input-root`, `--input-file` or `--input` only when deliberately replacing
the pinned inputs; the local rollout can use real sources without overrides.
Keep the same `--quality-sample-size` and `--seed` when moving from SAMPLE to
FULL to reuse identical panel review requests. Changing either selects a new
panel; the plan prints both values before execution.

FULL appends assessment automatically; SAMPLE uses `--assess`. Use
`--skip-assessment` to record a curation-only run. The assessment scans admitted
IDs, samples excluded rows by primary reason, and prepares bounded packets from
the selected TaskSpecs and curation sidecars. GLM gives each packet one judgment.
The report separates admitted-task opinions from excluded-row diagnostics and
executed controls. Assessment never changes row admission.

Incomplete quality or control outcomes are retained as curation artifacts so
assessment can diagnose them. The campaign still fails after saving its reports.
Use a new `--curation-attempt` to rerun incomplete controls under a new source key;
pinned downloads and exact successful model requests remain cached. An assessment
failure retries only the failed grading stage.

The default assessment sample is 100 admitted tasks and up to 20 excluded rows.
`--assessment-rubric FILE` adds criteria to the shared rubric. Changing rubric
or model configuration reuses prepared packets; source changes use the ordinary
upstream pipeline key. Implementation changes require explicit stage version
bumps. Python source files do not enter assessment identity.

Chat transport allows up to 64 requests per worker process, selected with
`--review-concurrency`. Eight concurrently grading sources at 64 requests each
can issue up to 512 requests in flight. Local reviewers share one process limit;
remote worker processes have separate limits. Byte groups do not impose a
completion barrier. Each task still has its own request, judgment and trace;
`--review-mode batch` selects the provider's separate asynchronous batch API.
Tune concurrency from measured throughput and errors for the chosen endpoint.

The cohort label is unknown for an empty sample, unavailable judgments or a
missing TaskSpec. Otherwise bad takes precedence over some_issues, unknown,
and good. Read the verdict counts alongside this conservative label. Missing
prior reviews are optional context; executed control coverage is reported
separately. Excluded counts cover processed non-admitted verification rows;
unprocessed input rows stay in the curation summary.

Each terminal campaign publishes the complete inventory through the typed
`CurationCatalog` reader. Assessments, populations, items and packet references
retain their executed pipeline key. A failed attempt under a changed key has no
current grade; an exact-key retry can retain a previously completed grade.
Sources without pipelines remain inventory entries with a skip reason.
Publication archives selected evidence in the data's storage region. Atlas data
updates use the [explicit loader](../../../docs/references/rl-data-atlas.md#updating-atlas).

For a production FULL campaign, add
`--publish-catalog s3://marin-us-east-02a/marin/rl-data/catalog/production`.
Enable assessment and omit `--cache-dir`, which selects local execution and a
local artifact root. Production reuses the remote artifact cache under
`--artifact-root` (default `s3://marin-us-east-02a/marin`) and model requests under
the explicit `--review-cache`. Reuse those locations, pinned inputs, recipe
versions, rubric and model revisions across campaigns. A new report directory or
enabling assessment does not force recomputation of completed work. Switching
artifact roots does not move cached work; verify artifact and model-cache reuse
before executing a campaign from a new root. `--publish-catalog` alone does not
change either cache location. The shared catalog retains run history
and accumulates assessments. Omit the option for local previews and SAMPLE campaigns.
Use `--source` to grade only new or changed sources; other production sources keep
their declarations and grades without executing their pipelines. Inventory-only
sources take their declarations from the current code at every publication. Older attempts
are ignored per source, and removing a declaration does not retire its published entry.
After publication, run the Atlas loader to refresh Postgres; no inference is repeated.

### Harbor compatibility view

The published TaskTrove Harbor datasets were lowered from normalized curation
artifacts by the exporter in [`tasktrove/harbor_export.py`](tasktrove/harbor_export.py);
`tasktrove/compare.py` reuses its payload assembly to compare releases against
the pinned source. Lowering writes the legacy 12-column `tasks.parquet` and
`manifest.json`, preserving source, original archive path, task ID and
rejection accounting. Hidden tests stay private; oracles go in
`solution_binary`. Unsupported contracts and reference leaks become explicit
lowering rejections.

TaskTrove tasks retain the actor's shared Harbor environment and need no
separate verifier image; other supported tasks use one. The lowering restores
source actor recipes and bundles Verifyit.

Lowering builds no images and runs no graders. Comparisons cover the emitted
recipes, files and execution settings; image tags and build-time downloads
retain the source's reproducibility limits.
The lowering does not install Harbor or validate every generated `task.toml`
against Harbor's schema. The manifest records this limit. After extracting a
`task.toml` from `task_binary`, check it with the vendored Harbor runtime:

```bash
uv run --project vendor/harbor --extra runtime --frozen python -c \
  'from pathlib import Path; from harbor_config.models.task.config import TaskConfig; TaskConfig.model_validate_toml(Path("task.toml").read_text())'
```

Artifact reuse follows explicit versions. Bump the source recipe version when
conversion or bundled grader code changes, the affected pipeline stage revision
for shared processing changes, and the export version for Harbor lowering or
bundled verifier changes. Download identities still follow pinned source bytes.

The nl2bash RL smoke is unsupported. Its export uses shared grading and Docker
build recipes. The grader runs on the same machine as the agent.
SkyRL Harbor tasks require prebuilt images and a separate verifier machine.

The [TaskSession validation recipe](../task_sessions/validation.py) uses tasks
that count `cat` words and two-turn math tasks. It does not exercise Harbor tasks.

### Full TaskTrove content comparison

```bash
uv run --with-editable './lib/taskcompendium[pipeline]' python \
  -m experiments.post_training.task_curation.tasktrove.compare \
  --normalized-root /tmp/task-curation-pass-1 \
  --source tasktrove-calendar --source tasktrove-math_prism \
  --baseline-repository . \
  --baseline-revision 61bb85cc5231d8ac9344696ef51766257940538d \
  --grader-image '<registry/image>@sha256:<digest>' \
  --output-root /tmp/tasktrove-content-report
```

Omit `--source` to require every registry pipeline reading
`open-thoughts/TaskTrove`. Repeat `--normalized-root` to combine runs; later roots
win. QUICK manifests locate the original input bytes; `--raw-root` supplies a
staging root for older manifests. The output directory must be new.

The isolated reference loads the pinned legacy converter and libraries from Git.
It compares every source/path, instructions, task and oracle files, permissions,
recipes, parsed settings and row metadata. Legacy static checks are recorded
separately from conversion outcomes. It skips grading, review, deduplication and
release caps; archive compression, ownership, ordering and timestamps are ignored.

Each source gets `summary.json`, `provenance.json` and `parity.sqlite`; `run.json`
records overall provenance. Review differences and record accepted changes and
unresolved gaps separately. Operational
failures make the command exit unsuccessfully after trying the remaining sources.

For readable file diffs, repeat with one `--source` and
`--inspect-path '<original archive path>'` in a new output directory. `task.diff`
includes file metadata and text changes, capped at 64 KiB per side per file with
explicit truncation; binary files retain hashes. Full runs discard archive bytes.

## Task and curriculum embeddings

The curation driver embeds public task instructions and curriculum entries with
Harrier, computes exact cosine matches, and exports an Atlas release through
Zephyr. Both sides use the same retrieval rubric. Optional model rewrites support
bounded comparisons. The curriculum has no separate embedding CLI or database.

Start with a local conversion and a seeded sample from a selected source:

```bash
uv run --with-editable './lib/taskcompendium[pipeline]' \
  --with-editable './lib/marin[cpu]' python \
  -m experiments.post_training.task_curation.driver \
  --mode quick --source SOURCE \
  --output-root /path/to/quick --cache-dir /path/to/persistent/cache \
  --embed coverage --embedding-sample-size 20
```

Add `--run` to execute. Omit `--embedding-sample-size` to embed every selected
task. QUICK embeds converted tasks; SAMPLE/FULL embeds admitted tasks. Neither
matching nor Atlas changes admission or train/eval use. `--embed coverage` runs
through the compact export; other `--embed` values stop at intermediate stages.
`--catalog-root` selects a pinned directory containing `curriculum.json`;
otherwise the graph uses `TASK_CURRICULUM`.

Direct embedding needs no inference-service credential. It uses bounded public
instructions and answer/tool requirements, excluding task files, solutions and
private verifier resources. Task and curriculum text use the same Harrier
checkpoint, retrieval instruction and normalization. `--worker-cpu` and
`--worker-memory` size each CPU worker; `--max-workers` bounds the shared pool.
The model loads inside workers when an embedding batch has cache misses.

`--cache-dir` selects local workers and artifacts. `--review-cache` selects the
shared inference cache, defaulting locally to `<cache-dir>/review-cache`.
Keep it across campaigns and worker-count changes. FineStore caches vectors by
rendered text and embedding specification; Zephyr writes vector Parquet.
Alignment reads that Parquet and keeps the curriculum matrix in worker memory.
A curriculum edit reuses task vectors.

Optional `--representation rewrite --model MODEL --model-revision REVISION
--base-url ENDPOINT` uses an inference service to rewrite public inputs before
embedding. Supply its credential through `GLM_BULK_TOKEN`. Failed rewrites retain
`skipped` rows and counters after bounded retries; the pass fails above 5%
failures across distinct public inputs. `insufficient_context` records an input
that does not establish the requested operation. Both remain in Atlas counts.

Publication references the assignment Parquet and records source/population
counts in `release.json`. Complete converted releases reconcile those counts
against conversion manifests. Coverage exports full-population statistics and
independent samples of up to 100 tasks per source and 10 per curriculum area.
The [Atlas loader](../../../docs/references/rl-data-atlas.md#curriculum-coverage)
imports those statistics, samples and curriculum entries into Postgres.
Full task and vector outputs stay in object storage.

See the [pipeline overview](../../../docs/references/task-curation.md#pipeline-overview)
for the graph and implementation.

### Complete converted corpus

Run the existing QUICK mode on Iris with CW us-east02a outputs:

```bash
uv run iris --cluster=marin job run --target-cluster YOUR-CW-REGION \
  --extra cpu --cpu 0.5 --memory 2GB --timeout 43200 \
  -- python -m experiments.post_training.task_curation.driver \
  --mode quick --output-root s3://marin-us-east-02a/marin/rl-data/campaigns/YYYY-MM-DD-N \
  --max-workers 8 --worker-cpu 2 --worker-memory 16g \
  --coordinator-memory 8g --concurrent-sources 4
```

Add `--run` to execute. List runnable source names with:

```bash
uv run python -c 'from experiments.post_training.task_curation.sources import runnable_sources; print("\n".join(runnable_sources()))'
```

Repeat `--source NAME` to select sources; omit it for runnable training sources. QUICK skips grading and admission, preserves
converter rejections, and writes `corpus.json` after all selected sources finish.
Conversion artifacts retain their pinned acquisition graph and recipe identities.
The manifest includes completed source roots, immutable source-manifest hashes,
conversion counts and the full registry inventory. Inventory entries without
converters remain visible but have no converted tasks.

Resume from that corpus with the same driver and shared model/cache options.
On CoreWeave, disable Xet downloads to avoid cold-cache download stalls:

```bash
uv run iris --cluster=marin job run --target-cluster YOUR-CW-REGION \
  --extra cpu --cpu 0.5 --memory 2GB --timeout 43200 \
  -e HF_HUB_DISABLE_XET 1 \
  -- python -m experiments.post_training.task_curation.driver \
  --corpus s3://marin-us-east-02a/marin/rl-data/campaigns/YYYY-MM-DD-N/corpus.json \
  --embed coverage --review-cache s3://marin-us-east-02a/marin/rl-data/semantic-cache \
  --max-workers 128 --worker-cpu 4 --worker-memory 8g --coordinator-memory 8g
```

For optional rewrites, store `GLM_BULK_TOKEN` in OpenBao
(`iris --cluster=marin secret put glm --from-file GLM_BULK_TOKEN=/path/to/glm-key`) and
pass `--secret-behavior isolate --secret-ref secret/tasks/users/me/glm` before `--`
(or set `IRIS_ENABLE_INSECURE_SECRET=1` when using legacy `--secret`).
The driver prints the final artifact `root` and `paths`; the Atlas manifest is
`<root>/release.json` after publication. It checks source-manifest hashes before
processing. The default `--representation direct` skips model rewrites. For rewrite
comparisons, `--embed descriptions` stops before Harrier inference. Local resumes
use `--cache-dir` to select a local artifact cache and local Zephyr workers.
Converter rejections never enter the embedding population. Converted counts and
embedding coverage do not establish curation admission.

## Declaring a dataset

Follow [Adding a dataset](datasets/README.md#adding-a-dataset). Edit declarations,
and publish the catalog; [Atlas publishing](../../../docs/references/rl-data-atlas.md)
reads the published curation catalog. Run the affected sources to publish their
new declarations and assessments. Recount pinned whole-file inputs offline:

```bash
uv run python -m experiments.post_training.task_curation.count_inputs \
  --snapshot /path/to/tasktrove/repo \
  --revision 02923004846e4e73862c20962f823a6d05100e7a \
  --files '*/tasks.parquet'
```

The command verifies HF download revision metadata and reads parquet footers.
Sum only declared files; row selectors require their own complete count.

### Replay a SWE-smith Python mutation offline

`swesmith_shellsim` builds a control-only TaskSpec from a public
[SWE-smith-py](https://huggingface.co/datasets/SWE-bench/SWE-smith-py) JSON row
and a local clone of its clean repository. Pin both revisions. The dataset
patch introduces the bug. The worker sees the mutated files, and the oracle
restores the clean versions. The checkout stays unchanged.

For example, use row 5716 of the pinned train split
(`mahmoud__boltons.3bfcfdd0.combine_file__eml7ze28`) as `row.json`.
The repository uses a hook removed in pytest 9. Supply the pure Python pytest
8.4.2 wheel alongside the ShellSim catalog's dependencies.

```sh
git clone https://github.com/swesmith/mahmoud__boltons.3bfcfdd0.git boltons
uv run python -m experiments.post_training.task_curation.swesmith_shellsim \
  row.json boltons --commit 1c4d56a384cef82eeb63232cbd266ce2482bbd90 \
  --dataset-revision 77cab9055d42ab4a5c25c89a8f937096db13558e \
  --wheel pytest-8.4.2-py3-none-any.whl --test-file tests/test_typeutils.py
```

Omit `--test-file` to require every declared pytest node. A file diagnostic
cannot establish full task coverage. Missing tests, setup errors and skips
make the comparison inconclusive. Use `--incorrect PATCH` to replay a negative
control against the broken tree. Use `--image REFERENCE` with a digest-pinned
SWE-smith Docker image on a compatible host to compare the same test selection
in its testbed environment. Each control runs in a fresh machine without network
access. Package preparation may populate the worker cache before launch.

`--output PATH` writes the complete TaskSpec, including oracle resources.
Keep it outside the checkout. These probes run known controls on a shared
agent machine. They do not qualify the repaired TaskCompendium cohort or
isolate tests from arbitrary agent edits.
