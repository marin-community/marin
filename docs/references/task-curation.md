# Task curation

Task curation converts pinned datasets into TaskSpec Parquet. The
[dataset declarations][datasets] define the inputs and conversion. The
[source registry][sources] lists their stable Atlas IDs; loading it performs
no downloads, inference or job submission.

The driver defaults to training sources. Select [evaluation tasks](evaluation-tasks.md)
explicitly with `--source` and `--mode quick`. Evaluation prepares prompts and
protocols and publishes the full benchmark population.

This reference is synced to Atlas revision r83 (2026-12-31).

## Pipeline overview

The driver runs each dataset's conversion graph, then binds the embedding graph
to the completed source artifacts. QUICK converts without review; SAMPLE reviews
a bounded panel; FULL expands accepted sources and verifies kept tasks.
`--embed coverage` writes the Atlas export; a separate loader imports it into
Postgres. `--corpus PATH/corpus.json --embed coverage` resumes from saved
conversions after checking their manifest hashes. Converted and admitted
populations remain distinct throughout the export.

```mermaid
flowchart TD
    sources["Pinned dataset declarations"] --> conversion["Dataset-owned conversion graph"]
    conversion --> quick["QUICK: converted TaskSpecs"]
    conversion --> reviewed["SAMPLE/FULL: review, verify, admit"]
    reviewed --> catalog["FineStore campaign catalog: results and evidence"]
    quick --> text["Public task inputs → direct instruction text"]
    reviewed --> text
    text --> task_vectors["Harrier task embeddings"]
    curriculum["Pinned curriculum → text anchors"] --> curriculum_vectors["Harrier curriculum embeddings"]
    task_vectors -.-> cache["FineStore inference cache"]
    curriculum_vectors -.-> cache
    task_vectors -->|vector Parquet| alignment["Exact curriculum scoring + task joins"]
    curriculum_vectors -->|vector Parquet| alignment
    alignment --> release["Release manifest references assignments"]
    release --> coverage["Coverage counts + bounded task samples"]
    coverage --> loader["Explicit Atlas loader → Postgres"]
    loader --> atlas["Atlas: By source / By curriculum"]
    catalog --> grades["Separate curation-grade loader → Postgres"]
    grades -->|curation grades view| atlas
```

The [embedding graph][embedding] uses the same pinned embedding specification
for tasks and curriculum anchors. `--representation rewrite` uses a cached
description in place of direct instruction text. A curriculum edit reuses task
vectors. [Atlas](rl-data-atlas.md) imports precomputed counts and bounded samples;
the full release and vectors stay in object storage.

## Storage and publication

The curation driver defaults to `s3://marin-us-east-02a/marin` on CoreWeave.
`--artifact-root URL` selects another root explicitly and overrides the ambient
`MARIN_PREFIX`. Local `--cache-dir PATH` takes precedence for local execution.
`--output-root`, `--report-path` and `--review-cache` remain explicit locations;
use the same CW bucket for retained remote runs and a new versioned output
directory for each campaign.

For remote QUICK runs, `--output-root` holds `campaign.json`, `corpus.json` and
`catalog/`; reusable source artifacts live under `--artifact-root`. For reviewed
runs, version the parent directory of `--report-path`. Shared content-addressed
caches can be reused across campaigns.

Artifacts retain their existing `<root>/<name>/<version>` paths. QUICK conversions
use `rl-semantics/converted/<source>-<identity>/<version>`; reviewed sources use
`data/rl/<name>-<identity>/<version>`. Completed fixed versions are reused. Changes
to inputs or recipes require a new identity or version; `dev` is for disposable
work. Source manifests and `corpus.json` record exact artifact locations and
manifest hashes. Consumers should follow these references rather than list
directories and infer the latest version.

By default, each campaign has a FineStore catalog beside its report. Production FULL
campaigns use `--publish-catalog s3://marin-us-east-02a/marin/rl-data/catalog/production`
to accumulate results across versioned report directories, with assessment enabled.
`--cache-dir` selects local execution and a local artifact root, so shared
publication rejects it; local and SAMPLE runs keep separate catalogs. Remote runs
reuse completed artifacts under `--artifact-root` and model requests under the
explicit `--review-cache`. Reuse those locations, pinned inputs, recipe versions,
rubric and model revisions across campaigns. A new report directory or enabling
assessment does not force recomputation of completed work. Switching artifact
roots does not copy completed work or model-request caches; verify their reuse
before executing a campaign from a new root. Moving the publication catalog alone
does not change the artifact or model-request cache locations.
Source records retain each run's result and artifact path. FineStore's conflict check covers one writer
session; another writer can replace the same key. Catalog keys include run IDs
to separate results, but these conventions do not enforce access control.
Credentials with object write access can overwrite underlying files. Campaign
reports and `corpus.json` are mutable, so a shared unversioned `--output-root`
is unsuitable for publication.

Use `--source` to grade only new or changed sources. Shared publication preserves
unselected source entries, declarations and assessments without executing their
pipelines.
Published non-skipped attempts, including failed attempts, establish each source's
latest accepted run start time. A superseded source keeps its newer state while the rest of the
campaign publishes. Registry removal does not implicitly retire a production source.
After publication, run the [Atlas loader](rl-data-atlas.md#updating-atlas) explicitly;
Postgres refresh is independent of model execution and Marina rollout.

## Define and lock a task set

Save definitions in `experiments/post_training/task_sets/NAME.json`. The filename and lock supply the name and version.
For `kind: "selection"`, declare `sources`, `family_limits`, `heldout`, `validation_per_family`, and `seed`.
A `released` source is a pre-published task file used in place of a curation artifact. It names its
canonical `source_id`, which keys it in `source_limits` and the selection summary like any curated
source, and pins its file by URI, SHA-256, and row count. A release in the `lowered` format carries
one `lowered_task_spec` envelope per row. Set a family's `family_limits` value to
`null` to retain every eligible task after exclusions and deduplication — this mode does not
combine with `source_limits`, and the summary's `training_family_counts` records every family in
`family_limits` with the rows actually written for it (a family emptied by exclusions and skip
lists appears with `0`).
Use `held_out_sets` for named evaluation locks and `skip` for up to 50 failing task IDs with reasons.
A task's `topic` and `difficulty` labels are copied into the set's columns.

See the checked-in [Snowball 2K definition](https://github.com/marin-community/marin/blob/main/experiments/post_training/task_sets/snowball-2k.json).
The Snowball development panel uses grader environments from all five `nemotron_ultra_rlvr1` sources.
Use the schema 0.30 admitted corpus that supplies Snowball 100K,
`s3://marin-us-east-02a/marin/rl-data/inputs/snowball-admitted-030/2026.11.04/corpus.json`.
Pass `--corpus` for each FULL campaign's `corpus.json` beside its `campaign.json`.

```bash
uv run python -m experiments.post_training.task_sets.lock NAME --corpus URI
```

Commit both files together. The flat lock records kind, version, definition hash,
and any source pins, evaluation pins, skip lists, and row counts. Existing pins cover absent sources.
Full selection and EvalLite locks record a manifest hash that the launcher verifies before use.
Matching inputs keep the version. Skip lists apply after sampling. Launch with `--tasks NAME`.

### Checkpoint evaluation cohorts

A definition with `kind: "harbor_cohort"` pins 30 distinct Harbor package names.
Run the lock command after editing the packages. The launcher builds the
checkpoint evaluation artifact at the version in the lock. The lists are
stratified by BFCL tag, SWE repository, and TBLite category. The selection salt
is `rl-harbor-subcategories-20261117-v1`.

Use FULL admitted sources and match the Snowball development panel in `heldout` or record the
default selection's `full_validation.parquet` in `exclusions`.
[Snowball 100K](https://github.com/marin-community/marin/blob/main/experiments/post_training/task_sets/snowball-100k.json) pins the development panel.
[Snowball 100K agentic](https://github.com/marin-community/marin/blob/main/experiments/post_training/task_sets/snowball-100k-agentic.json) pins EvalLite.
Optional `source_limits` must cover the sources and sum to the family quotas.
The launcher checks the candidate's development panel and the preset's full EvalLite exclusion.

`lock NAME --adopt VERSION` checks the stored recipe and records its version and current source pins without rebuilding.
EvalLite adoption accepts parent-only definitions. Use a converted corpus to add source rows.

Before sampling, selection removes matches against the **complete** heldout set
by task ID, public semantics or exact conversation context. It deduplicates
eligible training contracts with TaskCompendium's shared identity rules, retaining
distinct private script and closure contracts. Each source-quota group, or family
when source quotas are omitted, is sampled without replacement in seeded task-ID
order. Quotas must fit the eligible population;
a shortfall fails before publishing the training files. These rules provide
exact overlap checks.

A recipe with a `decontamination` block also removes training tasks that pose an evaluation question, before sampling:

```json
"decontamination": {"targets": []}
```

The evaluation side is the Datakit eval item table that the code pins (`ITEMS_VERSION` in `experiments/datakit/decontam/items.py`), the recipe's heldout panels, `held_out_sets`, and any extra `targets` panels, such as the converted corpora of an eval policy that the item table lacks. Training drop lists in `exclusions` are not treated as evaluation questions. A step at `rl-data/decontamination/<name>/<version>` writes `flagged.parquet` with each flagged task digest, source ID, overlap score, and matched evals and items, and selection drops those digests before sampling and counts them as `decontaminated`.

The match uses normalized token-shingle containment over every user message (`experiments/post_training/task_curation/decon_shingles.py`). It folds Unicode, case, LaTeX layout and synonyms, numbers variable and point names inside each shingle so renamed restatements still match, drops repeated template text on both sides, and weights shingles inversely by source frequency so stock phrasing alone does not flag a task. Paraphrases and translations are not caught.

The artifact contains `train.parquet`, the per-family evaluation sample in
`validation.parquet`, and the complete exclusion set in `full_validation.parquet`.
These files have a `task_spec` JSON column. `summary.json` records the recipe,
source paths, eligible/overlap/decontaminated/duplicate/selected counts, evaluation IDs and
grader-kind counts for each file.

Every training row carries `family`, `aai_category`, `source`, `topic` and
`difficulty` beside `task_spec`; unknown tags are `untagged`.
`task_manifest.parquet` uses the shared `finestore.rl.strata.SelectionTaskRow`
schema for the complete training and heldout pool: task digest, strata, active
membership, grader metadata and measured difficulty. `summary.json` stores the
versioned `SelectionDefinition` with its pool and active files. Upstream pass
rates remain measured difficulty values; they are not inferred tags. SkyRL chooses
rollout limits and harnesses when it loads these canonical tasks. Shellbox
allocates both agent and verifier machines from the worker's deployment context.

### EvalLite

EvalLite is a heldout benchmark selection that RL runs grade on the training
job's own machines, with no container image or judge service. It draws only
from evaluation sources and excludes matches against training data and the
development panel. It compares checkpoints of one model; it is not a headline benchmark (use
[`experiments/evaluation`](https://github.com/marin-community/marin/tree/main/experiments/evaluation) for that) and does not
cover multi-turn agent work or long context.

The tool-call tasks ask for the next function name and JSON arguments in a
conversation; they measure tool-call accuracy, not complete agent behavior.
The recipe and published manifest record the panel composition and measurements.

Use `kind: "eval_lite"` in the task-set definition. It names the
evaluation-only source parts, training exclusion files, development panel,
and fast family quotas. Pass the converted corpus from a QUICK campaign when
the definition adds sources. The lock command uses the current version as
the new panel's parent. A parent-only definition uses that parent's pool.

Measure the starting model with eight answers per task (temperature 1.0,
24,576-token window, at most 8,192 generated tokens), include the result as
`pass_rates`, set `sources: []` to retain the parent pool, and run the lock
command again. Rows bind a task by the SHA-256
of its TaskSpec. A separate greedy evaluation must score at least 99% of tasks
with zero grading errors.

The artifact contains `full_validation.parquet` (all tasks), `validation.parquet`
(active subset), `task_manifest.parquet` (the same typed strata and task digests,
reference-model measurements, membership and retirement reason) and `summary.json`.
Each version retains its parent's complete TaskSpec pool and adds new tasks;
retirement changes active membership. The summary records the parent and the explicit difficulty bands. Active sampling uses proportional joint source, topic
and difficulty cells inside the fixed family quotas, with largest remainders and
seeded ties. Tasks measured as saturated for every declared reference model are
retired; missing reference evidence does not establish saturation.

## Dataset-owned invocation

An `RlDataSource` binds typed configuration to a callable that builds an
`ArtifactStep[CampaignArtifact]` from [`PipelineOptions`][config]. Use
[`process_rows`][pipeline] for recipe-based conversion. A dataset's own
callable can choose other dependencies and stages. TaskCompendium owns the
reusable stages. Experiment code constructs the artifact graph. The campaign
records failed sources and keeps peer results.

The recipe supports primary and auxiliary input overrides in every mode.
Input hashes enter artifact identity and provenance. An override that changes
during execution fails the artifact. For exact flags and examples, see the
[local conversion loop][local-loop].

## Declarations

Follow [adding a dataset][datasets] and use [`SourceInfo` and `RlDataSource`][source]
for the fields. IDs come from upstream identity keys. Historical IDs resolve
through the [alias table][source-identity]. Record provenance separately from
the exact `current_release` and its `license_receipt`. Keep `PRIVATE_ALWAYS`
data in its private store. An entry with no pipeline appears in Atlas as
inventory and cannot supply admitted tasks.

Every source declares one Atlas type: `RLVR` (verifiable RL, including agentic
tasks), `SFT`, `EVAL` or `RLHF`. An empty type fails the specification sync and
the release commit.

A first-party export, which our own pipelines produced, carries `openmdw-1.1`
whichever organization hosts it. A missing card or `LICENSE` file on such a
dataset is a repair that keeps the source Pending, never a license exclusion.
When the hosting organization's card cannot be edited, record the grant in the
source declaration. A mixed-license source stays Pending until each item is
attributed to its upstream license; keep the items whose license is on the
accepted list, and exclude the whole source only when its items cannot be
attributed.

License bans, missing licenses, non-task data, duplicates, contamination risk
and third-party service credentials are terminal exclusions
(`TERMINAL_EXCLUSION_REASONS` in
[`status_taxonomy.py`](https://github.com/marin-community/marin/blob/main/lib/finestore/src/finestore/rl/status_taxonomy.py)).
No repair lane works on them; only a recorded user ruling reopens them.
Downstream admission, such as rollout queues, refuses an Excluded source's tasks
and keeps the artifacts already produced from it.

SFT-only sources — datasets with no verifiable RL reward or grader — are not
`grader-missing` exclusions in Atlas. Register them in Datakit through the SFT
registration workflow in the [chat dataset guide][chat-dataset] and the
[Datakit README](https://github.com/marin-community/marin/blob/main/experiments/datakit/README.md),
which tracks them in `marin.datakit.sft_sources.all_sft_sources`.

New runnable agentic sources must ingest TaskCompendium or Harbor task
directories. Selection accepts MarinSkyRL's internal blend format only for the
grandfathered list in [`source.py`][source]. Follow the
[offline Daytona snapshot procedure][daytona] to count distinct names from
production machine requests. The [catalog][catalog] derives the verdict
from that count and any execution failures. `oracle_validation` records
[execution qualification](#sources-without-oracle-solutions) separately.

For JSON Schema repairs, pass the grader's validator to
`taskcompendium.convert.json_schema.rewrite_schema`. TaskTrove uses the draft
from the schema. Nemotron Ultra always uses Draft 2020-12. If the prompt also
changes, pass the schema repairs to `rewritten_task` to keep the audit in order.

Publish converted datasets under a private `open-athena` repository until
explicit release. Include pinned upstream provenance, exclusions, license and
research-artifact status in the card. Verify the uploaded files by hash with the
same credentials and point Atlas at the resulting revision.

[`CurationRecipe`][pipeline] binds a pinned Hugging Face, URL or Harbor Hub
source to a converter, optional rubric, grader and verification controls. Bump
the recipe version when conversion or bundled grader code changes. The
[Harbor Hub importer][harbor] checks newly downloaded task archives against
the pinned release and reuses completed archives. Run
`uv run python -m experiments.post_training.task_curation.harbor_hub --help`
for local acquisition.

Canonical prebuilt readers return `NormalizedTask`. Use `field_change` to record
repairs in order. The importer checks the original checksum before repairs.
The `normalize` view keeps all repairs and rejection reasons. The `final` view
keeps only admitted tasks and their repairs.

## Environments

An [`Environment`][environment] declares pinned build inputs. The converter
records agent and grader requirements independently.

| Declaration | Placement |
|---|---|
| Digest-pinned image | Sandbox of that image |
| Dockerfile fragment or apt dependency outside `WORKER_IMAGE_APT` | Sandbox of a built image |
| Package lock | Local bubblewrap on the Zephyr worker |

Set `SHELL_SIMULATOR` explicitly for a simulated shell. Conversation-only
tasks need no agent machine. See the [environment guide][environment-guide]
for allowed build inputs, registration and the build command.

Every agent and grader machine must carry an explicit size; conversion fails
rather than apply a default. An environment-profiling substage fills missing
values on an in-region random sample of the source. It searches CPU, memory and
disk from 1 vCPU, 2 GiB and 2 GiB, the startup timeout, the per-turn timeout and
network access (off unless the task breaks without it), and selects the
smallest point at which reference solutions pass and negative controls fail.
The selected values go into each TaskSpec, and the grid, sample size and
per-point results go into the ingest receipt. A source without
`CurationRecipe.controls` uses a positive from a graded rollout when one exists;
otherwise it is sized on a failing null submission with one grid step of
headroom, tagged `sizing_basis=negative_only` and recorded as
`controls_missing`.

Rows that exceed a backend's capacity, such as the hard file-size limit of LOCAL
worker pods, stay Pending with a capacity reason while the rest of the source
proceeds. They wait for the platform limit to change; do not build a separate
pod profile for them.

## Graders and controls

`VerifyitGrader` uses a stock grader in process, in a fresh grader machine or,
for a judge, through a host-side service. `ScriptGrader` runs in its declared
grader or agent machine. `NoGrader` preserves the source contract and excludes
the row from `final/`. See the [dataset guide][datasets] for packaging scripts
and dependencies. Preserve the source grading contract during conversion.

Each verification trial grades one submission. A golden control must score 1.
Otherwise the trial uses a declared negative or an empty submission and expects
zero unless the recipe declares a different negative reward. An empty submission
that earns reward can reject a defective task while counting as a successful
grader check. Crashes and missing rewards are infrastructure errors. The
[verification contract][verification] covers trial details and oracle placement.
Graders that require the task machine (`AgentMachine` graders and
collecting `GraderMachine` graders) instead prepare the task's agent
environment with its worker resources and setup commands and score each
control against that untouched machine: golden and negative controls
upload any workspace files or run the oracle in it before grading.

Before ingestion, a static check runs on every row: each output the grader
reads, such as a workspace path or an answer marker, must be stated in the
prompt or the environment instructions. A row the check cannot decide becomes a
QC rubric item. A failing source goes to Pending for repair, never to Excluded.

A defect in a grader or converter that the whole source shares is repaired and
the source is re-ingested; its tasks are not dropped for it. Inspect every
defect class before filtering tasks: grader formatting, extraction and
normalization faults, and prompts missing from the conversion but present
upstream, go to repair. Task filters remove only genuine upstream content
defects and exact duplicates, each with a typed reason. When a grader fix lands,
regrade every affected task and update the QC, difficulty and admission records
that used the old grades; this needs no separate approval.

Judge controls require an explicit `JudgeConnection` and a remote verdict,
even when a local check could reject the control input. Credentials stay on
the host and out of task evidence. Verification does not reuse remote verdicts
across runs because the endpoint can change. The
[tool-judge calibration script][tool-calibration] uses labeled tool-call cases;
it reports aggregate accuracy only at 90% scored coverage or higher. Keep
calibration and replay results in a linked artifact.

## Published SWE-rebench cohorts

A sealed SWE-rebench package carries its grading controller, so a repaired
controller has to travel with the cohort rather than with the library. The
[sealed declaration][sealed] replaces the published controller and re-binds the
integrity contract's hashes on import, and `offline_oracle_wave.py` grades the
official fix of every row with the network cut off. `--variant published` keeps
the release's own controller, which attributes a failure to the `test_output.log`
overwrite rather than to the test, and `--online` tells an internet-dependent
test apart from a task that fails either way. `rebuild_release.py` writes a
release that embeds the maintained grader and retains only the rows whose
official fix passed offline, and it refuses to publish a wave that did not reach
every row.

## Sources without oracle solutions

Some sources ship no oracle solution: every row has `has_solution` false, or its
`solution_binary` is an empty archive. The controls above cannot run there, so
execution is qualified by three checks that need no oracle. Apply them whenever a
source is admitted without one, including every rebuilt cohort that inherits a
native source's missing oracles.

**Payload preservation (offline).** For each rebuilt task, every file the native
recipe `COPY`s into the workspace must appear in the rebuilt setup payload with
identical bytes and mode. This catches a rebuild that drops directory sources,
rewrites fixture data or changes an executable bit. `ADD` recipes have no
preservation contract and must be deferred by the converter.

**Setup execution (local Docker).** Preservation proves the bytes travel; it does
not prove the artifact stages them. Run the lowered spec's own
`environment_requirements.setup_commands` in its declared base image, with its
resources installed under `/setup_files`, then compare the files it writes at the
native recipe's `COPY` destinations against the same expectation set. A spec that
declares no setup commands reports `no_setup_commands` rather than passing: a hook
the runtime never executes must not count as evidence. Container DNS may need an
explicit resolver (`--docker-dns 1.1.1.1`); package installation runs for real,
because the rebuilt setup installs the task's declared dependencies verbatim.

**Empty-submission grading.** `verify_empty_submissions` samples tasks by base.
For an `AgentMachine` grader, it runs task setup and grades on the same machine.
For a fresh-machine grader, it runs the grader's setup and grades on a separate
machine. The task machine receives the task's `all` and `worker` resources, as
in a rollout; verifier resources are staged under `/tests` at grading time. The
grader runs as the machine's default user, not the task's `execution_user`,
because a rollout gives that user to the agent alone.
The default network policy is `deny`. Pass `--network setup-only` to
allow online task setup for in-place graders whose requirements permit it. This
mode requires a backend that can cut network access before grading.

A `negative_verdict` requires exit code zero, a reward below one, and a positive
structured executed-test count (`detail.total`). Numeric reward files without
execution evidence report `unverified_execution`. Crashes and missing exit
diagnostics report `verifier_error`, even when a reward is zero.

The offline report records payload preservation and setup execution rates. Its
verifier results are populated only from an explicit `--liveness` JSONL file. `skipped` is the default
`oracle_validation` for a source without oracles; a reward-only sample cannot
establish `verifier_executed`. The Atlas shows the declared value beside the
catalog, and catalog publication carries it forward.

**Commands.** Run the offline phase over a rebuild output:

```bash
uv run python -m experiments.post_training.task_curation.no_oracle_qualification \
    --cohort /path/to/native-tasks.parquet \
    --rebuild-out /path/to/rebuild-output \
    --output /path/to/qc-report.json
```

The report's `summary` prints the offline rates. Run the empty-submission
sample over lowered tasks with:

```bash
uv run python -m experiments.post_training.task_curation.verify_empty_submissions \
    --deployment /path/to/shellbox.json \
    --lowered /path/to/lowered-tasks.parquet \
    --manifest /path/to/manifest.json \
    --output /path/to/liveness.jsonl \
    --sample-per-base 20
```

Pass the resulting JSONL to the offline command with `--liveness /path/to/liveness.jsonl`
to combine the receipts. That command rejects duplicate and unknown task IDs.

The deployment file contains a Shellbox backend order and options. Use
`{"order":["local"],"options":{"local":{"image_mode":"host_only"}}}` for host-only
grading. Add an image backend to the order to grade image-based tasks. Daytona
options include the name of the configured API key secret. The JSONL file records
each sample's verdict, verifier exit status, and executed-test count.

## Conversion modes

Each dataset's callable receives `PipelineOptions` with an explicit mode. The
single `driver` CLI requires `--mode quick|sample|full` and
prints a plan unless `--run` is supplied. QUICK runs locally without review or
controller settings. See the campaign quickstart below for input overrides.
The recipe implementation shares conversion and the normalized schema across
its modes. QUICK retains TaskSpecs
and typed rejections, skipping admission, fingerprints, review, deduplication
and grading. It records declared images or locks without building environments.

Recipe SAMPLE and FULL bind `SourcePipelineConfig` and a resolved grader
environment. Other callables choose their own configuration. The recipe's FULL
mode reviews a bounded panel, then
reuses those conversions when its quality gate allows expansion. The procedure
below describes those reviewed stages. See the
[campaign quickstart](https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/README.md)
for local overrides, Harbor export and pinned content comparison commands.

## Source procedure

Sample and full modes run the reviewed procedure below.

1. Download the pinned files once per distinct pin
   (`task-curation/download/<hash>`).
2. Draw at most 100 raw rows with a seeded sample, convert them and run cheap
   checks.
3. With a rubric, send the panel in bounded batches to the GLM reviewer. More
   than 50% known defects, over the whole panel, rejects the source; otherwise
   it is accepted. Uncertain judgments, unsupported conversions and duplicate
   rows are not defects. Rows outside the panel are never reviewed individually.
   Without a rubric, rows are kept as `unreviewed`.
4. In full mode, convert and audit every row of an accepted source.
5. Filter rows into kept, rejected and deferred.
6. With controls, verify a seeded sample of at most 20 kept rows
   (`--verification-sample-size`): each task's one control runs once in a fresh
   machine, rerun up to twice more after an infrastructure error. At a 95% pass
   fraction, unsampled tasks can skip validation. Otherwise validate every kept
   task, retaining passes, rejecting failures and deferring unavailable results.
   Remote-judge controls use the campaign's authenticated judge endpoint outside
   the network-denied grader sandbox; credentials stay out of task specifications
   and persisted campaign evidence. This threshold is independent of sampled
   GLM quality grades.
7. Admit rows and write the outputs.

For a standalone task batch, call
`review_tasks(tasks, rubric, reviewer, cached=None)` from
`taskcompendium.pipeline.review`. It returns a `ReviewBatchResult` with `.reviews`
and `.attempts`. The caller's sink owns serialization and output. Pipeline sinks
write one evidence record per batch alongside audit rows in the same execution,
without repeating provider calls.

The campaign shares a Zephyr worker pool. `--concurrent-sources` limits
concurrent source procedures, and `--max-workers` limits shared workers.
The [pipeline contract][pipeline-contract] documents stage telemetry and
verification evidence. The [driver][driver] defines export and resource flags.

## Run a campaign

Run the driver inside an Iris job whose `EnvironmentSpec` includes
`pip_packages=["./lib/taskcompendium[pipeline]"]`. Plan first:

```bash
uv run --with-editable './lib/taskcompendium[pipeline]' python -m \
  experiments.post_training.task_curation.driver \
  --review-mode chat --model-revision YOUR_GLM_REVISION \
  --review-cache CACHE_PREFIX --mode sample \
  --max-workers 64 --coordinator-memory 16g --concurrent-sources 10 \
  --normalized-shards 32 \
  --image-backend iris \
  --worker-image ghcr.io/marin-community/iris-task@sha256:DIGEST \
  --report-path CAMPAIGN_PREFIX/sample.json
```

Build the [registered environments][environment-guide] using the same
`MARIN_PREFIX` as the driver's artifact root. If planning reports
`MissingEnvironmentArtifact`, follow its `--identity` command.

Control machines deny network access. Shellbox tries ShellSim, an optional
image backend, and Local in that order. Use `--image-backend iris` or
`--image-backend daytona` for image-backed graders. Iris uses the enclosing
job's controller or an explicit `--controller-url`. For Daytona, install
`./lib/shellbox[daytona]` and provide `DAYTONA_API_KEY` where the controls run.

Image-backed controls can request memory and disk space through
`Controls.memory_mb` and `Controls.storage_mb`, both in MiB. Explicit resource
requirements in the task or grader environment take precedence. Size the disk
to accommodate the unpacked image and working files. Daytona rounds memory
and disk up to whole GiB and uses a distinct snapshot for each image and
machine size. Check your [snapshot quota][snapshot-quota] before launching.

Package locks run in local bubblewrap. Iris workers default to
`CONTAINER_PROFILE_PRIVILEGED` for in-pod grading. CPU and memory limits on
Local depend on cgroup delegation.

Submit curation jobs without an execution deadline (`--timeout`); only a step
that can hang forever carries its own guard. Read a job's state from
`iris job list` or `iris job status`, not from logs or memory.

Add `--run` to execute. The GLM review client reads its API key from the
`GLM_BULK_TOKEN` driver secret. Select the Iris relay with `--relay-job` or
override its URL with `--base-url`. Repeat `--source NAME` for a subset. The
[source procedure](#source-procedure) describes the SAMPLE and FULL gates.

FULL runs append a post-curation assessment; SAMPLE can opt in with `--assess`.
The shared stages prepare bounded evidence packets with Zephyr, request one GLM
judgment per packet, and publish typed records in the catalog. Atlas loads these
records into Postgres and computes cohort summaries with SQL. The default sample covers
100 admitted tasks and up to 20 excluded diagnostic rows, grouped by primary
reason. Their populations and verdict counts stay separate. These model
opinions do not change curation admission or imply source-wide correctness.
`--assessment-sample-size`, `--excluded-sample-size` and `--assessment-rubric`
configure the pass; `--skip-assessment` records a curation-only run.

Incomplete curation produces retained artifacts and downstream assessment, then
the campaign reports failure. `--curation-attempt N` selects a new curation key
when controls need a retry; successful exact review requests and pinned downloads
remain cached. Rerun the same campaign to reuse completed dependencies.
`--assessment-model-revision` changes the grading model revision separately from
the curation review revision.

Use `--cache-dir PATH` to run SAMPLE/FULL locally against small pinned sources
and retain downloads, source artifacts, assessment artifacts and GLM query
cache. Local workers need no Iris coordinator settings; package and image
controls keep their environment prerequisites. See the
[real-source local loop](https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/README.md#reviewed-local-loop-on-real-sources).

## Outputs

Each source artifact `data/rl/<name>-<hash>` contains:

| Relative path | Contents |
|---|---|
| `download/locators/` | Row locators of the staged source files |
| `normalize/part-*.parquet` | Every converted row: TaskSpec JSON or rejection, and normalization changes |
| `review/part-*.parquet` | Review evidence and filter decisions |
| `review/unprocessed-*.parquet` | Rows outside an unexpanded sample, with the gate's reason |
| `review/report.json` | The source quality decision |
| `verify/part-*.parquet` | Per-row checks, grader readiness and admission |
| `verify/report.json` | Sampled controls, trials and the source verification decision |
| `final/part-*.parquet` | Admitted rows only |
| `manifest.json` | Status, counts, revisions, reports and the source admission |
| `telemetry.json` | Zephyr execution IDs, counters and phase wall times |
| `identity.json` | Resolved input, converter, grader, control and execution identities for recipe SAMPLE/FULL runs |

Every row's `admission` is `admitted`, `rejected`, `deferred`, `no_grader` or
`unverified`; `final/` holds the admitted rows. Sidecars
join on `task_id`, `source_locator`, `raw_input_sha256` and decoded
`raw_sha256`. Artifact identities cover source pins, inputs, explicit code versions,
grader environments, resource budgets, rubrics, controls and pipeline settings.
Python source files are not hashed. Bump the recipe version for converter or bundled
grader changes, the corresponding stage/control revision for shared pipeline changes,
and the export version for Harbor lowering changes. Download versions are independent.
The manifest counts rows deferred for `resources_over_budget` with the other
normalization reasons.

The
[pipeline contract](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/pipeline/README.md)
describes each stage in detail.

## Run catalog

Each terminal invocation writes a FineStore transaction beside its report, or
under `--output-root` for QUICK. Use [`CurationCatalog`][catalog] to read source
declarations, assessment attempts, selected grades and archived evidence
packets. Atlas imports selected records into Postgres explicitly. A failed
curation can still produce a complete diagnostic assessment.

Cached artifacts keep their original attempt timestamps and durations. Use the
campaign invocation time to measure throughput. Recipe populations can overlap,
and converted counts differ from admitted counts.

The catalog inherits its storage prefix's retention policy. Use a retained
prefix for permanent history. New transactions can still reference immutable
shards from earlier writes.

## Curation modes and oversight levels

`CurationSummary.mode` is a `CurationMode`, and it says how much of a source a pass
examined: `QUICK` (inventory or a spot check), `SAMPLE` (a documented sample executed
end to end, verifiers included) or `FULL` (every task executed end to end). Only
`SAMPLE` and `FULL` admit tasks; a `QUICK` summary cannot record admitted counts
(`CurationSummary` rejects it) and its corpus is not selectable for training.

Every source also declares an `OversightLevel` — `none`, `sample` or `full` — with an
`OversightEvidence` that points at the campaign, the recipe revision and the
verification summary behind it. `none` means inventory only: the source is listed but
not admitted. The level is the weakest review the admission rests on, so a cohort whose
setup fidelity ran on every task but whose verifier liveness ran on a sample is
`sample`, not `full`. `independent_qc` stays separate evidence about the upstream
release and does not raise the level.

### Package-lock graders use the worker's local runtime

A grader that declares `packages_lock` runs in the worker's local bubblewrap
runtime. It adds no Daytona snapshot identity. The Daytona counter records that
grader as unsupported on Daytona, independently of the task machine's image.
A mixed deployment may run the agent on Daytona and the grader locally, but
that does not qualify both machine slots for Daytona. CalibForge declares an
image for its grader.

[catalog]: https://github.com/marin-community/marin/blob/main/lib/finestore/src/finestore/rl/curation.py
[chat-dataset]: https://github.com/marin-community/marin/blob/main/docs/tutorials/add-chat-dataset.md
[config]: https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/config.py
[datasets]: https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/datasets/README.md
[daytona]: https://github.com/marin-community/marin/blob/main/.agents/ops/daytona.md#making-a-dataset-daytona-safe
[snapshot-quota]: https://github.com/marin-community/marin/blob/main/.agents/ops/daytona.md#snapshot-preflight-and-reclamation
[driver]: https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/driver.py
[embedding]: https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/embedding.py
[environment-guide]: https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/images/README.md#building
[environment]: https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/environment.py
[harbor]: https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/harbor_hub.py
[local-loop]: https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/README.md#local-conversion-loop
[pipeline-contract]: https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/pipeline/README.md
[pipeline]: https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/pipeline.py
[source-identity]: https://github.com/marin-community/marin/blob/main/lib/finestore/src/finestore/rl/source_identity.py
[source]: https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/source.py
[sealed]: https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/datasets/swe_rebench_v2/sealed.py
[sources]: https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/sources.py
[tool-calibration]: https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/scripts/calibrate_tool_judge.py
[verification]: https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/pipeline/README.md#verification-trials
