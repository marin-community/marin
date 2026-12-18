# EvalDash

A searchable catalog of Marin evaluation launches, runs, and benchmark results, served by the Marina kernel at
`/evaldash/` on `marina.oa.dev`. The legacy `evaldash.oa.dev` hostname routes to
the same Marina service.

Cloud Run has a `marina` web service and a separate `marina-evaldash` job.
The job is the scheduled ingestion worker; it scans evaluation records and
playground reports and updates the serving catalog. It serves no web traffic. Both use the Marina
base image, while the released EvalDash package supplies the UI, API and
ingestion module.

Eval runs write one canonical JSON record per run under `gs://marin-eval-metadata/evals` for GCP or
`s3://marin-us-east-02a/marin/evals` for CoreWeave. The run directory also holds the evaluator's
results and per-sample artifacts. The app's own Postgres schema is the serving catalog: it loads the
full validated record snapshot before answering, and object storage stays the durable producer and
recovery input. The EvalDash Marina runner scans object storage and commits catalog changes; serving
instances do no background reconciliation work.
The runner writes through the database engine without loading a serving snapshot. Catalog
materialization reads and writes at most 128 run IDs per batch within the prefix transaction.
Source verification updates and upserts also use batches of at most 128 rows; PostgreSQL applies
each verification batch in one statement rather than sending an update for each record.
Object checks finish before that transaction begins; parsed records from those checks remain in
memory until commit.
Historical records may omit `model.config.tokenizer_revision`; the record reader treats an omitted
value as `None`. Current writers include the field. For runs with a per-eval StepSpec, EvalDash also
reads `{run_id}/.executor_status`. A score is eligible only after that step reaches `SUCCESS`; runs
without a step status retain the record's historical behavior. Run lists show the step state when it
is still running or has failed, and run detail shows both the evaluator result and the step state.

Historical Evalchemy summaries remain usable alongside native TaskSpec summaries without rerunning
models or rewriting archives. Comparison columns match the registry benchmark name, canonical metric
and statistical kind. Recorded few-shot counts must agree when both are known; older unspecified
counts remain admissible. Metric aliases bridge `acc,none` and `accuracy`, code-task `pass_at_1` and
MRCR's `mrcr_accuracy` into native `accuracy`. The saved score, coverage and uncertainty are
preserved. Missing historical corpus identities do not exclude these results. When both runs record
corpus identities, differing identities remain incompatible. Metric changes such as accuracy versus
normalized accuracy or exact match versus F1 remain separate, and existing cohort and coverage gates
still apply. Historical verified-cohort labels keep their original policy requirements.

The default scan also includes the former flat `gs://marin-eval-metadata/runs` and
`s3://marin-us-east-02a/marin/eval-metadata/runs` roots because older CLI checkouts still write there.
Canonical `evals` roots have precedence when the same migrated `run_id` exists in both locations.

Record discovery runs every 10 minutes using a delimiter-based directory listing and checks only
`*/record.json`. It does not recursively enumerate results, samples, trajectories, or other evaluator
payloads. New record bodies are read with up to 16 concurrent requests. Known objects carry a GCS
generation, S3 ETag, or local content hash plus the StepSpec state in the PostgreSQL source inventory.
Running or failed steps, and recent runs still waiting for a status file, are checked on each scan.
Completed steps and older records are checked once per 24 hours after their first recheck is spread
across the first day. The record body is reread only when its version or step state changes. A missing
object must be absent on two successful checks before its source is removed. A
failed prefix listing leaves that prefix's last committed rows untouched, and an invalid rewrite keeps
the last valid record while surfacing the error under **Diagnostics**. Failures in a serving instance's
generation check or the scheduled reconciliation pass remain visible there until a later check or
pass succeeds.

Each source change and its selected `eval_catalog_runs`/`eval_catalog_metrics` projection commit in one
transaction. The lowest configured prefix priority wins duplicate run IDs, so a removed canonical
record promotes its legacy copy without rereading it. The transaction advances
`eval_catalog_state.generation`. Each serving instance checks that generation at most once every 10
seconds and swaps its in-memory record snapshot only after a newer generation commits. A failed check
serves the last good snapshot and retries after the same interval. Snapshot loads read the generation
and records in one read-only `REPEATABLE READ` transaction, so a writer can commit during a load
without blocking it or mixing records from different generations.
Repeated Evalchemy benchmarks keep raw evaluator metrics and coverage in the source inventory.
The serving projection records distinct items, repeat count, scored trials, and original coverage.
It computes the campaign's item-level Bernoulli standard error,
`sqrt(accuracy_avg * (1 - accuracy_avg) / (num_total - 1))`, for intervals and comparisons.
Historical producers recorded either item counts or trial counts in coverage; the projection
normalizes both to item counts. The third migration updates existing catalog rows and advances the
catalog generation. It does not rewrite evaluation records in object storage. The run page and
score tooltips show `N items × R repeats`; the raw evaluator's `accuracy_std_err` remains in Metrics.
Trial coverage also records the actual scored-trial count when available. Partial trial counts
produce a conservative lower bound on scored items from the declared repeat count; the UI labels
that bound. If coverage cannot be converted, the serving record retains source coverage and still
uses item-level uncertainty, so one incomplete run cannot stop migration or reconciliation.
`marina release infra/marina/apps/evaldash --base-version CURRENT_VERSION` applies the
pending numbered migrations from `migrations/` under a
PostgreSQL advisory lock and rejects a database whose migration ledger is newer than the running
binary; mounting the app only verifies the schema, and never writes. The initial migration adopts the
pre-migration tables; the next seeds separate catalog projection tables so an overlapping old revision
cannot mutate the new commit-token state. Seeded serving rows are not pruned until every configured
prefix has completed one successful inventory, and an unavailable higher-priority prefix cannot let a
lower-priority duplicate replace a seeded row during that first inventory.

## Reviewing evaluations

**Runs** opens on a chronological feed of launches. Open a launch for its
members, or use **All runs** to find individual records. Search accepts a run
or launch ID, model, benchmark, user, or launch description. **Filters**
offers exact matches across the catalog. Copy the URL to share a search or
a filtered page.

Open a run for its status, grade, interval, and metrics. **Samples** loads
graded examples on demand. **Configuration** shows provenance, hardware,
artifact locations, and sibling runs. **Diagnostics** opens the run's Iris jobs
and Finelog output. The former Inspect directory links into the successful-run list.

**Compare** accepts two to four models. The index lists settings scored by
every selected model under **Shared only**. **All recorded** includes partial
coverage and shows how many models contributed to each setting. The overview
plots binary estimates on the same 0–100% scale across rows and lists
continuous estimates in their recorded units. Each model keeps its symbol
when you open a setting to read exact estimates and 95% intervals. **Fit to scores**
expands the range around the intervals. **Full scale** restores the full range.
Each measurement links to its source. On phones, scan the overview, open a setting, and use
**Back to benchmarks** to return to the same list.

**Benchmarks** lists recorded settings by suite. Search for a setting to
see its scored models, intervals, cohorts, graded item counts and sources.
Check two to four models to enter Compare on that exact setting. **Fleet
coverage** opens the matrix with benchmark selection, rank, archives and
optional aggregates. Saved root URLs with panel selections still open it.

**Models** is a directory of evaluation activity. A model opens its history
and recorded runs. **Reports** opens Playground reports from the serving dashboard. **Diagnostics** shows ingestion status and offers rescans.

Playground reports are the model-feedback reports that the marin-serve dashboard's Report issue
button saves, one immutable JSON object per report under `{prefix}/{YYYY-MM-DD}/{id}.json` in
`gs://marin-eval-metadata/model-feedback` and `s3://marin-us-east-02a/marin/model-feedback`. The
writer is `marin.inference.model_feedback`; EvalDash cannot import marin at runtime, so it keeps its
own copy of the format, and a test ingests a report saved by that writer. Each ingest pass, before
the record pass, copies objects it has not seen into the `playground_reports` table and never rereads
one it has. An object that fails validation is skipped with a warning on every pass; a listing or
read failure is logged and reported as a failed prefix, and the other reports are still copied.
The list shows the newest 1,000 reports and says when older ones were left out. The local store has
no database for reports, so their endpoints return 503 there.

Run filters apply before pagination. Filtering launches by benchmark retains
their sibling counts and launch status. Run searches include smoke runs and all
cohorts. Score views use their own cohort and admission rules. The catalog
derives run and launch search fields from each committed snapshot. Scored views
build their filter metadata on demand and read current archive flags separately.

Model detail links record the selected cohort in `?cohort=`, including `all` and `unversioned`,
so reopening a link restores the same runs and scores. Links without a cohort resolve to the
dashboard's default cohort and add it to the URL.

The per-sample browser opens one sample at a time with four tabs. **Transcript** shows what the
model was asked and what it did: ranked choices, a prompt and output, or an agent's steps.
**Scoring** shows the answer beside its target, every recorded metric, the grader's own output, and
for a Harbor trial the verifier's stdout and stderr with the per-test outcomes pytest printed.
**Metadata** shows the sample's identity and its source dataset row. **JSON** shows the raw row. The
grader method, headline metric and score stay above the tabs.

Agentic (Harbor) samples reference a step trajectory by URI; the browser lazy-loads it through the
artifact endpoint. The transcript joins each tool call to the observation it produced, keeps
reasoning collapsed beside the reply, shows long arguments and output as expandable blocks, and
marks `old_*`/`new_*` arguments as removed and added text. A step outline jumps to a step, search
narrows the transcript to matching steps, and `?step=` links one step. A sample's one unbounded
payload, the trajectory, lives as an archive blob referenced by URI, so paging the light columns
never materializes it.

The artifact endpoint converts a curated sample's `evaluation-attempt://<blob>` evidence into a
trajectory, with reasoning, token usage, and stop reasons alongside model replies. Nonempty
extracted answers and references appear below it.

A harness records a new conversation each time it opens a model session, and each one restates
history. The transcript shows every message once. A step that does not follow the one above it
carries a `context` note saying which step its context resumes from, and a compaction summary names
the kept steps that were sent after it (`then_sent_again`). A reply the harness ran nothing from is
marked **Not run** with the harness's error; it is recognised by how the harness's next prompt
opens, per harness, in `attempt_transcript.REPLY_NOT_RUN`, so a reworded harness prompt needs the
rule updated. A Terminus 2 reply the harness ran is shown as its analysis, plan, and one
`bash_command` per command, with the terminal output as the observation. A malformed reply that
Terminus repaired before running is shown as written. **Raw** on a step shows the recorded text.

The sample and artifact endpoints accept both FineStore format v2 and format v1 during the writer
rollout. V2 reads are pinned to `HEAD`. V1 reads use `finestore.migrations.LegacyReadView`, which
captures the listed shards without modifying the archive and therefore has no commit token. Current
writers produce v2. Remove the v1 path after every known eval runtime image has moved to v2 and four
weekly fleet inventories find no sealed v1 archives and no additions to the documented terminal
unsealed-v1 set. Run the inventory over every record root EvalDash scans:

```bash
uv run python -m experiments.evaluation.migrations.cli smoke-upgrade-fleet --mode inventory \
  --records-prefix gs://marin-eval-metadata/evals \
  --records-prefix s3://marin-us-east-02a/marin/evals \
  --records-prefix gs://marin-eval-metadata/runs \
  --records-prefix s3://marin-us-east-02a/marin/eval-metadata/runs
```

The kernel is the only access gate; there is no application auth. Handlers read the caller through
`rigging.server_auth.get_verified_identity`.

## API

The kernel mounts these under `/evaldash/api/`.

`/catalog` returns paged launch or run rows with the match count and effective page size. For a
launch's individual runs, use `/catalog?view=runs&group=<group_id>`. The existing `/runs` and
`/groups` collections return arrays. The `/groups` array includes each launch's members and their
headline scores.

```
GET  /catalog?view=launches|runs&q=&offset=&limit=&model=&eval=&user=&status=&version=&accelerator=&group=   paged summary rows and total matches
GET  /catalog/facets    available run filters across the catalog
GET  /runs?model=&eval=&user=&status=&version=&accelerator=&group=&limit=   filtered run rows
GET  /groups?model=&eval=&user=&status=&version=&accelerator=&limit=   runs collapsed into launches (one row per group_id) with per-eval members
GET  /runs/{run_id}     the full record.json for one run (404 if absent)
GET  /runs/{run_id}/jobs           live iris job + per-task attempt status for each role
GET  /runs/{run_id}/logs?role=&tail=&substring=   live finelog log lines for one role
GET  /runs/{run_id}/samples/tasks  tasks with exported per-sample parquets
GET  /runs/{run_id}/samples?task=&offset=&limit=&correct=   paged sample rows
GET  /runs/{run_id}/samples/artifact?uri=   one run-local sample artifact (a trajectory, episode summary, or verifier stream) as text
POST /runs/{run_id}/samples/review   LLM failure-mode review of up to n sampled task rows ({task, filter, n})
GET  /runs/{run_id}/group          sibling runs sharing the run's group_id
GET  /models/{model}?cohort=    one model configuration's identity, cohorts, score history and runs (404 if absent)
GET  /catalog/models?q=&cohort=&include_archived=&offset=&limit=   model directory ordered by latest activity
GET  /comparison-models?benchmarks=&cohort=   eligible comparison models and cohort choices
GET  /panel?benchmarks=&cohort=&complete=&min_coverage=&aggregate=&model=&<facet>=&include_archived=   the model x benchmark panel: per-cell measurements with intervals, explained gaps, the benchmark families its columns group into, and an optional qualified aggregate
GET  /compare?models=a,b[,c,d]&<panel filters>   head-to-head: per-benchmark cells, each model's difference interval against that benchmark's leader, and each model's aggregate over the shared benchmarks
GET  /history?model=&task=&cohort=   admitted scores for one model and benchmark over time
GET  /meta              distinct models / evals / suites / families / users / statuses / versions + filter facets + archived_models + current_user
GET  /status            store info + per-prefix ingest probes (last probe/success/error)
POST /refresh           queue the EvalDash Cloud Run rescan; returns 202 + operation + /status
POST /models/{model_name}/archive   set a model's archive flag ({"archived": bool})
GET  /playground-reports            the newest playground reports without conversations, and whether older ones were left out
GET  /playground-reports/{report_id}   one stored report with its source URL (404 if absent)
```

`/panel` answers one selection request against the statistics engine in
`evalrecords.eval_stats`, which the eval runners share, so the dashboard and the producers apply
the same rules. Every cell is a measurement: the rate over the items a run graded, the item counts
behind it, the per-cause counts of items it attempted and never graded, and a 95% interval. When a run
reports an attempted count, the interval covers the ungraded items by Manski bounds with an
Imbens-Manski critical value rather than imputing them; when it reports none, the interval is labelled
`sampling_only`, because completeness is then unknown. A panel benchmark column sorts on the score;
`/compare` ranks on the interval's lower bound, so losing items cannot buy rank there. Each row's
`last_updated` is the maximum `created_at` among its cells.

Both evaluators emit benchmark metadata with the full item count, the count selected after a run cap,
and the canonical metric protocol. Marin preserves that block in `record.json`. Harbor reports task
counts there; Marin multiplies them by the configured trials per task when it records coverage. The
per-sample rows still carry the pass tally and the count of items whose grader extracted no answer. A
cell every one of whose graded items yielded no
extractable answer is flagged `no_answers`. Such a result is held out of the panel by default rather
than standing as a model's newest score -- the zero is real but is equally consistent with a broken
grader, and reporting a collapse on that basis would be the same error as hiding it. The empty cell
names the flag and links the run, and `include_flagged=1` admits it, starred.

Several settings of one benchmark can share a leaderboard column. The launcher writes explicit
groupings to each run's `eval.family`. Curated runs use their selected benchmark. Harbor runs without
an explicit family use the curated benchmark that replaced their dataset
(`evalrecords.historical_protocols.HISTORICAL_HARBOR_BENCHMARKS`), else the dataset itself, so policies,
dataset versions and curated agent runs over the same benchmark group automatically. Their cells stay
distinct by mechanism and corpus identity. Harbor's `mean_reward` and a curated protocol's `reward`
share the canonical `reward` metric. Other runs without a family keep their own column. `/panel` returns each family, its requested variants, and the
selected variant. It selects the variant with the most admitted cells for that request, breaking ties
by eval name. Requesting one variant pins it.

The response's `panel` contains one selected variant per family and controls coverage, `complete=1`,
and aggregation. `benchmarks` and `cells` retain every admitted variant under its exact eval name.
The SPA stores its panel selection locally. The Compare route carries the selected variants in its
URL, and `/meta` lists siblings omitted from a narrowed panel so the picker can restore them.

Fleet coverage orders models by mean reciprocal rank (MRR) across their admitted results
on the selected benchmark columns. Each benchmark ranks its completed results by score, breaking score
ties with the interval lower bound; identical results share a rank. A model's MRR is the mean of
`1 / rank` over benchmarks it completed. Missing results do not enter its mean, so read the adjacent
coverage count when comparing models. Models with no admitted result sort last. Use the qualified
panel aggregate or interval-based head-to-head view for score comparisons.

The evaluator names each task's primary metric, its canonical spelling, and whether its observations
are binary or continuous. A column's protocol comes from the newest record with evaluator metadata;
a cell whose metric or kind differs is rejected rather than ranked against unlike numbers. Records
written before this metadata existed use their prior metric-selection rules and canonical aliases so
their columns remain populated alongside native results.

The scored `/panel` and `/compare` APIs default to `cohort=all`, the newest admissible run per
benchmark across cohorts. Results from that default may mix evaluation settings; callers that need
a verified cohort pass it explicitly, for example `cohort=eval-policy-2026-09-24-verified`.
The all-cohorts view includes otherwise valid scores from runs that violated their named policy.
Selecting a verified cohort excludes scores that violated that cohort's policy and lists the rejected
runs. Model detail and score history apply the selected policy to scores from its own cohort across
their timelines. Model detail keeps the full list of recorded cohorts and each run's policy violations
visible even when the selected policy excludes a score.

Scored views retain the selected `cohort` in the URL and carry it into model detail and score history.
Model rows, benchmark protocols, and missing-cell explanations
belong to the selected cohort. Compare offers only models with at least one admitted non-zero score
in the selected cohort and benchmarks. Compare's searchable Add model dropdown supports up to four
selections, with controls to remove one model or clear the set. Model names wrap in the picker,
comparison results, and model cards; config digests remain visible on a separate line.

Historical cohort labels remain selectable. `cohort=unversioned` selects runs launched without a
version label (`version: null`); the selector lists it whenever such runs exist. `cohort=all`
selects the newest admissible run per benchmark across cohorts. Panel and Compare accept it, so
models whose newest runs sit in different cohorts can be compared, and each compared cell names its
cohort and links its source run. Comparisons use the same admitted cells as the panel, including
historical/native metric normalization and protocol checks. The UI warns when the selected cohort can mix evaluation settings. A named verified cohort admits only records with its approved
benchmark config, evaluator revision, and thinking mode. Results share a row by model name within
the selected cohort, including benchmark-specific serving overrides. Each run retains its source
configuration and digest.

A released eval policy version ([`experiments/evaluation/policy`](../../../../experiments/evaluation/policy/README.md))
is a verified cohort. Ingest reads self-contained release manifests from `POLICY_RELEASES_PREFIX` into the
`policy_releases` table (`policy release` pushes the git tag before writing the manifest, so every manifest
represents a released version). Each released cohort overlays its pinned baseline runs at their manifest scores
(including runs a patch carries from its base release) and directly verifies post-release runs at the release
commit against the manifest's frozen evaluation specs. Non-compliant runs are reported under `policy_rejections`.

Within the selected cohort, each benchmark uses the newest run that clears the request's admission rules
(`min_coverage`, default 0.9, and a succeeded status). `min_benchmark_coverage`, also 0.9, is the share
of the benchmark the run set out to grade; a capped run whose benchmark size is unrecorded is never
admitted. The corresponding rejection reasons report low benchmark coverage, an unreported benchmark
size for a capped run, or a metric protocol mismatch. A cohort may contain only a subset of
its benchmarks. A `(model, benchmark)` with no admitted cell is reported in `missing` with the reason
and the offending run. For a named cohort, `policy_rejections` lists each rejected run's model,
benchmark, run ID and reasons.
`complete=1` keeps only models covering every selected benchmark. No cross-benchmark aggregate is
produced unless `aggregate=` names a missing-data policy (`require_complete` or `bound`), and one that
is produced carries its panel, per-benchmark metrics, and policy. An unusable query value (an unknown
aggregate policy, a `min_coverage` outside `[0, 1]`) is a 400 rather than a silent fallback to a
different question. Archived models (a `model_state` side table the ingestor never touches) drop out
unless `include_archived=1`.

The `/panel` response also returns `protocols`, keyed by benchmark, with the declared metric and kind
used to admit its cells.

`/compare` answers the ordering question the panel cannot: per benchmark, the model with the
highest interval lower bound leads, and every other model gets an interval for its gap to that leader,
folding in both runs' sampling error and both runs' ungraded items (asymmetrically -- the opposing
run's missing items are what can move your bound). A gap interval that spans zero means these runs
cannot resolve the ordering, which is weaker than the models being equal. Its single ranking number is
the aggregate over the shared benchmarks only, under `require_complete`.

`/meta` echoes the caller the kernel authenticated as `current_user`, groups the eval columns into
suites for the column tree, lists every variant each benchmark family has been run under, and lists
the filter facets a panel request accepts.

The `jobs` and `logs` endpoints use generated Connect clients to reach the Iris controller and
finelog hub by internal IP over Direct VPC egress. GCE instance discovery requires
`roles/compute.viewer` on the runtime service account. Outside the VPC (local dev) they return a `reachable: false`
payload rather than erroring, so the dashboard shows "unreachable" and falls back to the log
tails recorded on the run.

The `samples/artifact` endpoint resolves a sample's `trajectory_uri` or `summary_uri` from the
FineStore archive or the run's results tree. Direct object-store URIs must be under the run's own
`results_path`: a `..` segment or an out-of-tree URI is refused. The endpoint size-caps each read
and, like the logs endpoint, returns a typed `{available: false, reason}` for a missing, unreadable,
or oversized object rather than a 500. Reads are cached briefly, as sample tables are.

For SOTOPIA-hard Harbor samples without an archived ATIF trajectory, the sample reader returns a
`summary_uri` with a `sotopia-summary://<trial>` reference from the archived trial ID. The artifact
endpoint reads `harbor_jobs/<job>/<trial>/result.json` and resolves its selected `trial_relpath`
under the same results path. It displays `agent/sotopia-summary.json` only from that attempt. The
viewer renders the ordered conversation, evaluator reasoning, dimension scores, and context-budget
data.
If no summary is available, the endpoint reports that status. This fallback does not change the
archived sample or its reward.

Every agentic sample with a Harbor trial ID carries `verifier_uris`, one
`harbor-verifier://<trial>/<stream>` reference for each of `stdout` and `stderr`. The artifact
endpoint resolves them to `verifier/test-stdout.txt` and `verifier/test-stderr.txt` under the same
selected attempt, and reports a stream the verifier did not write as unavailable.

`/models/{model}` aggregates in one call everything the Model view needs: the model's identity from
its newest record, one cohort entry per distinct version (newest first), each eval's score-over-time
with `-smoke` suites excluded, and every run for the model (smoke included), newest first, each with
its headline measurement.

`/runs/{run_id}/samples/review` samples up to `n` (default 20, capped at 40) rows of the run's
`{task}` filtered by `{filter}` (`all`/`correct`/`incorrect`), renders each into a bounded text digest,
and asks one Claude call (`EVALDASH_REVIEW_MODEL`, default `claude-haiku-4-5-20251001`, keyed by
`ANTHROPIC_API_KEY`) to bucket them into a fixed failure-mode rubric with a short narrative. Like the
logs and artifact endpoints it returns `{available: false, reason}` -- never a 500 -- when the
`anthropic` SDK is missing, the key is unset, the task has no matching samples, or the reply is not
valid JSON.

## Configuration

Resolved once when the kernel mounts the app, from the environment:

| Variable | Default | Meaning |
| --- | --- | --- |
| `RECORDS_PREFIXES` | the four roots above | Comma-separated record roots, highest precedence first. |
| `PLAYGROUND_REPORT_PREFIXES` | the two report prefixes above | Comma-separated playground report roots. |
| `POLICY_RELEASES_PREFIX` | `s3://marin-us-east-02a/marin/evals/policy-releases` for `postgres`, unset for `local` | Released eval policy manifests. |
| `EVALDASH_STORE` | `postgres` | `local` serves from the record snapshot with no database. |
| `EVALDASH_INGEST_INTERVAL` | `600` | Local-store polling cadence. Production uses the manifest's ten-minute schedule. |
| `EVALDASH_INGEST_JOB` | unset | Full Cloud Run job resource queued by `POST /refresh`; Marina derives it from the manifest in production. |
| `EVALDASH_REVALIDATE_AFTER` | `86400` | Seconds before a known object is rechecked. |
| `EVALDASH_REVIEW_MODEL` | `claude-haiku-4-5-20251001` | The model behind `samples/review`. |
| `ANTHROPIC_API_KEY` | unset | Without it the review endpoint degrades rather than failing. |

The database is the kernel's: `marina.db` hands the app an engine on the `evaldash` schema. There is
no EvalDash-specific database configuration.

## Layout

```
app.py                  the JSON API, the record stores, and the local development ingest loop
ingest.py               one durable PostgreSQL reconciliation pass for a Marina job
results_db.py           serving catalog, source inventory, and transactional projection
db_migrations.py        the migration runner and its schema ledger
migrations/             frozen numbered database migrations
record_reconciliation.py  version checks and record validation
playground_reports.py   playground report ingest, list, and detail
metrics.py              panel and comparison views over the shared statistics engine
discovery.py            resolve a VM internal IP from a GCE list filter
cluster.py              Iris and finelog generated Connect clients over Direct VPC egress
samples.py              typed sample API responses over fsspec + pyarrow
fixtures.py             a deterministic local record set for development and journeys
web/                    Vue 3 + TypeScript SPA (rsbuild + Tailwind 4 + Observable Plot)
tests/                  unit tests; journeys/ walks the app in a browser
```

## Develop

Serve synthetic fixture records locally without cloud credentials. The preview uses a
disposable Postgres package registry, while EvalDash reads the local fixture records.
Docker is required. Live job and log panels show "unreachable".

Run from the repository root:

```bash
cd infra/marina
uv run marina build --only evaldash
preview_records=$(mktemp -d /tmp/evaldash-records.XXXXXX)
uv run python -m apps.evaldash.fixtures "$preview_records"
EVALDASH_STORE=local RECORDS_PREFIXES="$preview_records" \
  uv run marina release apps/evaldash --local
# -> http://127.0.0.1:8080/evaldash/
```

Open **Diagnostics → Rescan** to reload the records. **Runs** shows the fixture launches. To inspect real
runs, point `RECORDS_PREFIXES` at a local copy of their run directories. Keep dev storage
local to avoid production writes. After edits, stop the preview with Ctrl-C and
rerun the `release --local` command to build and install the new package.

The browser journeys below exercise the Postgres serving catalog. Their fixtures
install the schema and ingest local records before opening the browser. A plain
Postgres `release --local` starts with an empty catalog; it does not start an
ingestion worker, and `Rescan` returns 503 without a configured job.

## Test

```bash
cd infra/marina
uv run pytest apps/evaldash                          # unit tests; starts a throwaway pgvector container
uv run marina journey evaldash                          # disposable DB; screenshots under journeys-out/
```

The image needs more than the kernel: `lib/evalrecords` for the record and statistics modules, the
generated `iris.rpc`/`finelog.rpc` packages, and `lib/finestore`. `infra/marina/Dockerfile` copies
them and `Dockerfile.dockerignore` allows them into the build context.

## Release

EvalDash's frontend, backend and ingestion module are one Postgres package:

```bash
uv run marina release-status infra/marina/apps/evaldash --json
uv run marina release infra/marina/apps/evaldash --base-version CURRENT_VERSION
```

Release from clean current main by default. The release transaction applies application
migrations before selecting the package. `/evaldash/`, the `evaldash` schema and
`EVALDASH_INGEST_JOB` stay stable. The scheduled base-image runner snapshots and
executes the package's `ingest` module; running jobs keep their selected code.
Marina deployment and restart do not publish EvalDash or run its migrations.

Pass `--allow-dirty` to explicitly release branch or uncommitted source
without verified Git provenance; `release-status` then reports `unrecorded` from a clean checkout.
Use `--local` to preview in a disposable stack.

## Curated evaluation import

Curated producer records identify a raw FineStore store and leave metrics empty.
Ingest snapshots its protocols, manifests, selections and attempts, then selects the
latest finished retry per dataset, source row and trial. The sample browser uses the
same selection. Zero grades remain scored; failed and unfinished work stays missing
coverage. Means, instruction weights, classification, perplexity and groups follow
protocol metadata. Semantic curation identities and the summary revision distinguish
comparison protocols across regional materializations. Physical manifest hashes retain
their archive-integrity and resume role. Unidentified older archives use the historical
metric/kind/shot compatibility rules; they cannot erase known corpus differences.
PostgreSQL reconciliation checks the raw store HEAD as well as record.json,
so resumed work can refresh an unchanged producer record. Derived summaries remain in
Evaldash's catalog.


Benchmark selections recorded by the native launcher identify the canonical benchmark, protocol preset, shot count and prompt format. Panels and comparisons expose these as separate variants, so a newer five-shot result cannot displace the same model's zero-shot result. Historical Evalchemy launch labels are interpreted at ingestion using their recorded shot counts and model format where available. Compatible historical scores can join a native variant without rerunning inference; differing known corpus identities remain separate. Raw archives and original launch labels are retained.
