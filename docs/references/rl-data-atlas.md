# RL Data Atlas

[RL Data Atlas](https://applets.marina.oa.dev/a/fb11c931-5861-4878-8bb5-a964d652b45f/)
reads a Postgres copy of the published [curation catalog](task-curation.md#run-catalog).
Curation owns source declarations, admission decisions, executed controls and
sampled GLM judgments. Atlas displays those records and their task packets.

```mermaid
flowchart LR
  S[Source tasks] --> C[TaskCompendium runs and scores controls]
  C --> R[Verification report and curation catalog]
  R --> P[Atlas loader and Postgres]
  P --> A[Atlas UI]
  C --> T[Admitted TaskSpec Parquet]
  T --> W[RL and evaluation workers]
  C -->|Requirements and curation context| B[Shellbox matches and allocates a machine]
  W -->|Requirements and worker context| B
```

TaskSpecs carry agent and verifier requirements. Control results stay in the
verification report, where Atlas can display them with the curation decision.

The checked-in app also reads immutable curriculum-matching releases. The
curriculum pane shows task coverage by subject, group, capability and source.
Its loader and selected release are independent of the sampled grading catalog.

Curation admission and Atlas's sampled quality grades are separate. For the
curation pipeline and its verification rules, see [task curation](task-curation.md).

## Reading grades

FULL campaigns grade automatically; SAMPLE opts in with `--assess`.
The default sample covers 100 retained tasks and up to 20 excluded rows.
"Admitted" in the catalog means a task retained in the final TaskSpec parquet
after curation. Excluded rows are sampled separately to inspect filtering decisions.
Admitted opinions, excluded diagnostics and executed grader controls remain
separate. Grading does not change admission. Input populations may overlap.

SQL computes each cohort's verdict counts and label over the entire selected sample:

- Good: at least 80% have usable task evidence and a Good judgment.
- Bad: more than 20% have usable task evidence and a Bad judgment.
- Unknown: neither threshold is met and fewer than 80% have conclusive judgments.
- Some issues: the remaining samples.

A completed or gated pipeline that processes inputs and retains zero tasks is Bad.
An incomplete pipeline without retained tasks remains Unknown. Missing packets
and unavailable judgments count against coverage; they are never dropped from
the denominator. Atlas displays the Good fraction and the reason for the label.
These opinions describe the inspected sample, not an estimate of the whole source.

Large packets retain the task and answer contract, with bounded previews of long
text, collections and stage audits. Previews record original sizes and selected
indices or text prefixes and suffixes; full evidence remains in curation outputs.
The model names any missing fact that prevents a judgment. Omitted private fixture
text alone does not force Unknown.

Assessment keys use ordinary artifact dependencies and explicit versions.
Changing only the rubric or grading model reuses curation. A failed new key has
no current grade; archived evidence remains available. Inventory-only sources
carry a skip reason. Source details show the latest curation outcome; the
assessment page shows the curation associated with its selected grade.

## Browsing sources

The landing page opens on a dashboard of stat tiles and one switchable chart
panel, then the source table. The tiles report Available sources, committed
tasks with the TRAIN and EVAL split, Pending and Excluded sources, and the
Atlas release revision serving the page. Every task figure counts committed
task releases, so the tiles and the release history add up to one total and each
panel draws its rows from that same arithmetic. The catalog has two uses: a
source that declares no training use counts as EVAL, so the tiles, charts,
history and table split every task total into Train plus Eval and never carry a
third category. The panels are **Tasks by source** (committed tasks split by
use, grouped by source, origin or curriculum domain), **Train / eval** (tasks
and sources by use), **Ingest history**
(committed tasks and available sources at every released catalog load),
**Revisions** (releases per day, the latest changes to already-released sources,
and the sources-by-pin histogram), **Origins** (sources per origin) and **Status**
(catalog rows per lifecycle status). The chosen panel and grouping are kept in
the URL hash as `chart` and `group`, each panel offers **Show as table**, and the
status tiles filter the table.

**Tasks by source** draws the datasets chipped in the token input above the
plot. A fresh page chips the 15 largest committed task releases; typing in the
box autocompletes every Available source by display name or source id, arrow
keys move through the matches and Enter adds one, Backspace on the empty box
removes the last chip, and each chip's `×` removes it. **Reset to top 15**
restores the default. The plot and its table view draw exactly the chipped
datasets, largest first.

**Ingest history** reads `/api/catalog-history`. Every released catalog load is
one Atlas release: the retained legacy loads plus every Atlas v2 load with a
valid `flip_live` release receipt, each with its status counts, admitted task
split and drift summary. A load the release pipeline never flipped is not a
release and stays out, and a release whose frozen source rows the retention
policy pruned is left out rather than reported as zero. A wave of Drifted
sources is marked on the chart: a Drifted source keeps the task release it last
committed but leaves the Available count until it is re-pinned, so the marker
names the drift event behind a dip. The response also reports the first release
that served each source as Available, which the source details and cards show,
the per-source revision counts, and the latest changes to already-released
sources.

**Revisions** reports catalog activity: releases per day, the last ten changes
to sources an earlier release already carried (status, declared use or task
release), and the histogram of distinct published dataset pins per source — the
archived upstream revision recorded by the archive stage plus the published
task-release hash recorded by the commit stage. The catalog stores no per-source
commit history, so no panel claims one.

**By source** lists individual sources with their catalog, converted example
count, training/evaluation use, type, current sampled quality, any independent QC the
pinned release performed, whether the source is Daytona safe, and the curriculum domain
with the most mapped examples. Search names, datasets or tags; filter by catalog,
origin, use, type, status or quality; select a column heading to sort. Filters, sorting and
columns are included in the URL. A column whose displayed value repeats for four
rows in five hides by default behind the **Columns** menu, which names the share.
CSV export
includes the filtered rows in the displayed order. Rows are one line high with a
sticky header whose column borders drag to resize the column; a double-click on a
border restores that column's drafted width and the **Columns** menu's **Reset
column widths** restores every column. Resized widths persist in local storage.
Below 700 px the table becomes a card list carrying name and status on one line
and tasks, use, quality and result on the next, with tap-to-expand detail.

**Daytona safe** marks sources whose execution needs at most ten unique Daytona
snapshots. Every non-agentic source is safe because it never provisions a
sandbox; an agentic source shows a dash until its unique snapshot count is
assessed against that budget.

Example counts describe successfully converted tasks before curation admission.
A dash means no processed examples from that source are in the currently
published curriculum release. An inventory-only declaration without a conversion
recipe can still carry a pinned row count; the curriculum release lists it with a
*declared* basis, so its count shows without a placement area and the source is
excluded from the processed-examples total.
**Not assessed** means there is no current sampled assessment; **Unknown** is a
completed assessment without enough conclusive judgments. Curation never re-grades
independent QC; the **Independent QC** column and the source details present the
release's own admission evidence — verdict, method, reviewer, reviewed count, admitted count
where the release claims one, and a link to its pinned manifest — beside, and
distinct from, the sampled quality. A QC record is published only when it is
complete: the summary counts and verdict, one finding per non-good reviewed task
carrying its task id and the reviewer's note, and a reviewer that resolves to a
content-review `verifyit.spec.JudgeSpec` defined in the code. The reviewer is a
chip linked to the judge-spec section of the guide. Free-text reviewer strings,
counts without findings and a verdict that does not follow from its counts are
refused by the QC writer, by the release snapshot gate and by the Atlas
projection, so an incomplete record never reaches the page. Completeness is not
admission policy: a BAD or SOME_ISSUES verdict still admits a source with its
weakness recorded. Open a source for
pipeline details and links to its original dataset, assessment and curriculum
coverage. The leading curriculum domain links directly to that source's coverage
within the domain. On small screens the card list carries name, status, tasks,
use, quality and result, and opening a card shows the remaining fields.

### QC reviewer specs

A stored QC record cites its reviewer as `verifyit.spec.judge_spec_id`, the
SHA-256 of the served identity (model, endpoint kind, weight revision, chat
template and context window), the rubric template and its sampling. The specs
are declared in `taskcompendium.pipeline.assessment_specs`, and
`require_qc_judge_spec` refuses any id that does not resolve there. Six reviewer
profiles produced the published QC records:

| Profile | Reviewer | Rubric and sampling |
| --- | --- | --- |
| `glm-5.3-v3` | `zai-org/GLM-5.3` @ `aca966e4`, 524,288-token window | `task-quality-v2` verdict labels, temperature 0.7, top_p 0.95, 8192-token budget |
| `glm-5.3-v2` | `zai-org/GLM-5.3` @ `aca966e4`, 262,144-token window | the same rubric and sampling |
| `minimax-m3-v6` | `MiniMaxAI/MiniMax-M3-MXFP8` @ `c5454eb0`, 262,144-token window | `task-quality-v2`, temperature 0.7, top_p 0.95, 32768-token budget |
| `qwen3.8-27b-stage` | `Qwen/Qwen3.8-27B` @ `37561816`, 262,144-token window | pipeline assessment rubric, endpoint sampling, 4096-token budget |
| `atlas-qc-together-glm-5.3-flash` | Together-serverless `zai-org/GLM-5.3-Flash` | assessment rubric plus truncation rule, `assess_task` tool, temperature 0, top_p 0.95 |
| `deepseek-v4.1-flash-1214-nothink` | `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaa`, 262,144-token window, no thinking block | assessment rubric plus truncation rule, temperature 0, top_p 1.0, 8192-token budget |

A served source's QC fields come from its frozen `qc_review` receipt: the
verdict, issue rate, reviewed count, coverage, the per-task findings list, and
the reviewer descriptor the chip renders. A legacy catalog row's older counts or
reviewer label never outrank that receipt, so a source cannot show an issue count
with no findings or a reviewer with no spec.

## Palette and design notes

The landing dashboard paints its bars, areas and legend swatches from the
`--chart-*` and `--st-*` custom properties in
`dist/dashboard.css`. The categorical pair is Okabe-Ito blue and vermillion, the
published colorblind-safe encoding; the single-series counts use one neutral
slate; status keeps its own reserved hues. Light and dark each carry their own
tint so every fill clears WCAG 3:1 against the surface it is drawn on.

| Role | Light | Dark | Light contrast | Dark contrast |
| --- | --- | --- | --- | --- |
| Train tasks | `#0072b2` | `#56b4e9` | 5.19:1 | 7.04:1 |
| Eval tasks | `#d55e00` | `#e69f00` | 3.87:1 | 7.21:1 |
| Single series (sources, releases, pins) | `#3d5560` | `#8d9791` | 7.87:1 | 5.39:1 |
| Status Available | `#007a5e` | `#4fd1a5` | 5.32:1 | 8.51:1 |
| Status Pending | `#b26b00` | `#f0c04c` | 4.20:1 | 9.55:1 |
| Status Excluded | `#c0392b` | `#ff8a7a` | 5.44:1 | 7.09:1 |
| Status Deprecated | `#6a5c7b` | `#b9a6cc` | 6.12:1 | 7.26:1 |
| Status Drifted | `#7a5230` | `#c89a6b` | 6.82:1 | 6.41:1 |
| Status Removed | `#8a938c` | `#cfd4c6` | 3.17:1 | 10.74:1 |

Contrast is the WCAG 2.1 ratio against `--surface` (`#ffffff` light,
`#17231b` dark) and 3:1 is SC 1.4.11's non-text minimum. Train and Eval are the
only series that encode meaning by hue alone, so the check also simulates
protanopia, deuteranopia and tritanopia (Machado, Oliveira and Fernandes 2009,
severity 1.0) and measures CIEDE2000 separation: 49.6 ΔE for a normal viewer and
50.0, 56.5 and 54.6 under the three simulations in light mode, 53.6 normal and
50.6, 54.3 and 53.5 in dark mode. Status and single-series colors stay at least
15 ΔE apart from each other and from the series colors. Magnitude scales keep
one hue: the curriculum heat ramp (`--heat-1` to `--heat-5`) and the difficulty
tracks are single-hue steps, never categorical colors.

Tiles and chart panels carry no secondary text. A tile is its label and one
number; a panel is a short title above its bars or time series plus a legend, and
nothing else. There is no subtitle, no share line, no explanation note and no
prose summary under a chart: definitions live in the element's tooltip. A panel
draws its rows and stops. The datasets the chips leave off the chart, and the
child/subset rows a parent folds, stay in the KPI tiles and in the
reconciliation arithmetic `dashboard-metrics.js` checks; the plot never adds an
`Other (…)` or `Child/subset sources (…)` row for them.

These rules are enforced. `tests/test_atlas_palette_contrast.py` reads the served
stylesheet and recomputes the contrast and colorblind checks, and
`tests/dashboard_render_check.mjs` renders every tile and panel through the
page's own scripts and fails if a second line of text appears or a remainder row
returns. `tests/dataset_picker_check.mjs` drives the chip picker's add, remove,
keyboard and reset behavior through the same rendered page.

```bash
uv run pytest infra/marina/apps/rl_data_catalog/tests/test_atlas_palette_contrast.py \
  infra/marina/apps/rl_data_catalog/tests/test_atlas_landing_page.py
```

## Untracked candidates

**Untracked candidates** lists sources that no Atlas catalog row holds in any
status, so Pending, Excluded and Deprecated rows also count as tracked. The
tracked set is the union of the live Atlas v2 source rows (Available, Pending,
Excluded and Deprecated) and the RL/SFT source identities declared on
`origin/main` (`all_sources()` and `all_sft_sources()`, matched by source id,
upstream dataset, upstream URL and dataset id). Each row carries the source name,
its origin link, the use an input proposes, its priority (`P0`–`P3`), and the
inputs that name it: the Source queue app (`fd307791`), the seed-task rollouts
and the ingest queue in `CANDIDATES.md`. A source that several inputs name is one
row with every input recorded. Every row points at exactly one concrete dataset:
the build drops tools, harnesses, issues, papers, collections and multi-dataset
rows, expands FineEnvs list rows to their dataset repositories, and validates
that no candidate overlaps a tracked source. The per-input counts reconcile each
input: how many rows it contributed, how many already have a tracked source, and
how many are candidates.

The list is a seeded snapshot, not a live diff, so it records the Atlas load and
origin/main commit it was diffed against. `seed_untracked_candidates.py` rebuilds
it: it reads the three inputs, the origin/main declarations exported by
`export_main_sources.py` from a clean origin/main checkout, and the live Atlas v2
source rows, writes the candidate rows and the per-input counts, and prints the
load commands to review and run. Every surviving candidate must carry an explicit
`P0`–`P3` priority; otherwise the build prints the unprioritized rows and fails
closed before writing a snapshot. The Atlas release build runs this stage
automatically after minting/flipping a load, stamped with the new `atlas_load_id`
and `origin/main` commit. The view serves only the newest load, so a rebuild
switches after every candidate row is loaded. Priority starts from the input
priorities (the #12649 Source queue and the `CANDIDATES.md` Priority column); the
inline priority selector saves to a dedicated override table that a re-seed
preserves, so catalog refreshes never clobber human priority edits.

Atlas serves the catalog and has no declaration write path, so the page shows the
declaration step instead of a button: declare the source on main in
`experiments/post_training/task_curation/datasets/`, registered through
`sources.py::all_sources`, then run
`uv run python -m experiments.post_training.atlas_v2.cli spec-sync --on-main --dsn "$ATLAS_DSN"`
against the Atlas database, which registers it Pending.

A source another source already covers folds under its parent and is not counted as a
separate Available source. [Collapsed duplicate sources](#collapsed-duplicate-sources)
describes the rule, the data it reads and the commands that apply it.

## Datakit SFT sources

Atlas also lists the Datakit SFT decisions declared in
[`sft_sources.py`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/datakit/sft_sources.py):
every source the registry declares, every registered SFT source and every
candidate the source review excluded. SFT rows come from that decision registry,
not from a TaskSpec curation campaign, so they carry no assessment and no cohort
summaries. **Quality** stays *Not assessed*; for an admitted source, **Independent
QC** is the Datakit registration receipt, and their **Use** is Training.

- **Admitted** rows are `Available` with `type=SFT`. They carry the pinned
  Hugging Face revision, the license its pinned card states, the receipt's chat
  rows, training rows and training tokens, and the S3 receipt URI, which the
  source details open in the storage browser. The row's measured count is the
  receipt's training population at that pin. They also carry the receipt's
  mixing summary and the license review that admitted them.
- **Pending** rows are `Pending` with `type=SFT` at the `Intake queued` stage: the
  registry declares the source and its rough mixture weight, and no registration
  receipt covers it yet, so no population, mixing summary, PII scan, curriculum
  panel or content review is recorded. A shared repository (several Nemotron
  partitions) publishes one row per partition, and a source whose pipeline reads
  no single pinned repository publishes no dataset pin rather than a guessed one.
- **Excluded** rows are `Excluded` with `type=SFT` and typed claims from
  [`finestore.rl.status_taxonomy`](https://github.com/marin-community/marin/blob/main/lib/finestore/src/finestore/rl/status_taxonomy.py):
  each claim's reason code, its label and canonical explanation, the finding
  recorded at the pin, and the pinned upstream link the finding was made on. A
  candidate's revision stays empty when the review recorded only a short commit
  abbreviation, so the row never publishes a pin the review did not establish.

All three kinds appear in **By source**, and the Type and Status filters select
`SFT` and `Pending` directly. A Datakit SFT source has no catalog row, so its
declaration is frozen with the release that published it: the load carries the
receipt-backed declaration, the load's counters include the decisions, and the
source detail page reads the registration, mixing, PII and content-QC records
from that frozen evidence. Registering or dropping an SFT source reaches Atlas
without a curation campaign, so a new decision appears after the next
[Atlas update](#updating-atlas).

### SFT mixing summary

A registration measures the retained conversations, so a mixture can weigh a
source without re-reading it. The row's `sft_registration.mixing_stats` reports
how many rows and conversations the source holds, how many reply turns they
carry, how long they are (including the shares longer than 32k and 65k tokens),
which languages they are in, and how much of them is supervised. Shares count
conversations rather than tokens, and a conversation whose row declares no
language counts as `und` instead of inheriting one. A receipt written before the
summary was measured reports none.

### SFT license review

Each registered source is reviewed before Atlas publishes it, and the review is
what the row's `sft_license_review` reports. The pinned card license is
classified with the canonical `finestore.rl.licenses` policy: a non-permissive
license bans the source and an unestablished one excludes it. A source whose
rows are model output also inherits its generating models' output terms, and a
teacher that is unclear or non-permissive excludes the source too — doubt about
a teacher bans the source at the dataset level. A blocked source publishes its
claims and no population or receipt.

A source the decision registry has not registered yet publishes as a `Pending`
`type=SFT` row at the `Intake queued` stage, so a declared source is never
silently missing from Atlas. The audit that reads every declared source's pinned
card is `python -m experiments.datakit.sft_license_audit`; it runs beside the
source bucket and writes one row per source (pin, declared license, policy
verdict, teacher family) to the audit prefix. A source whose pinned card states
no accepted license, or that no single pinned card covers, is recorded in
`SFT_EXCLUSIONS` with the finding at its pin.

### SFT content QC and PII findings

An SFT source has no grader and no oracle, so its content review checks the
conversations themselves: coherence, formatting and truncation, refusals and
leakage, synthetic slop, and turn-structure integrity. The reviewer is one pinned
`verifyit.spec.JudgeSpec` answering a JSON verdict of `good`, `some_issues`, `bad`
or `unknown` per conversation, and the receipt's `qc` record names it by its
stable id, so editing the rubric mints a new id and a stored record that cites the
old one no longer resolves.

The panel is the fixed floor over the retained population: when a source holds at
least 100 conversations the review reads 100 of them (`basis=sample_floor`),
otherwise it reads all of them. The record states how many conversations it
reviewed, how many it could not conclude on, and the issue count, with one finding
per non-good conversation and the reviewer's note. A review that concludes on
fewer than 95% of the panel produces no record, so a published record always
states a conclusive verdict, and the verdict follows the same boundaries as a
sampled task grade. The Atlas loader refuses a receipt whose record is incomplete,
cites an undefined reviewer, or describes a panel the receipt's scan did not read.

The receipt's `pii_scan` is a deterministic pass over that same panel for emails,
phone numbers, API keys and tokens, private-key headers and SSN-shaped strings.
Each hit names its kind, the conversation and message index, and how many matches
it holds; it never repeats the matched text. A hit is a finding, never a block:
QC reports a source and never holds or excludes one, so a source with hits stays
Available and its review verdict is unchanged. A receipt written before the scan
or the review existed reports neither.

### SFT curriculum panel

Curriculum classification reads a deterministic sample of each source rather than
every conversation: 2,000 conversations per source, or the whole source when it
holds fewer. The sample is the head of one seeded ordering — the same sampler the
task curriculum pipeline uses — and the receipt's `curriculum_sample` states
`population_size`, `sample_size`, `seed` and the digest of the sampled
conversations, so a reader can rebuild exactly the panel the classifier read
([Task curriculum](https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curriculum/README.md)).
The content-QC panel is the first 100 conversations of that same ordering, so both
panels rest on one sample basis.

## Collapsed duplicate sources

Atlas lists one top-level row per source. When one source already holds another's tasks,
the covered source folds under the canonical parent and stops counting as a separate
top-level entry. The folded row remains in the catalog for provenance.

### When a source folds

A source folds when its parent already holds at least
`taskcompendium.source_fingerprints.CONTAINMENT_COLLAPSE_THRESHOLD` (0.95) of its tasks.
The fold reads the cross-source duplicate map, which attributes every duplicate task to
the canonical source that holds it:

- `collapse_contained_sources` gives each source its dominant owner by duplicate-task
  count, folds the source when that owner holds at least the threshold share, and elects
  the largest source of a connected containment component as the group's single canonical
  parent. A containment chain therefore renders as one level of nesting.
- Each fold records the share and the rule, `containment_share>=0.95` for a direct fold or
  `containment_share>=0.95-chain` for a member that attaches through one.
- Group ids are `overlap:` beside the canonical source id reduced to lower-case letters,
  digits, dots, dashes and underscores. Every member row carries `parent_source_id`, so a
  folded source is one row in `atlas_v2_duplicate_groups` with the canonical
  `canonical_parent` row beside it.

Measured overlap below the threshold is not a fold. Pairs the fingerprint survey measured
in the partial-overlap band stay recorded as overlap notes, and their existing groups
survive a map-based refresh unless the map re-parents one of their members.

### Where the fold comes from

The rule reads one verified cross-source dedup snapshot under
`s3://marin-us-east-02a/marin/rl-data/atlas/cross_source_dedup/<load_id>/`:

- `duplicate_map.parquet`: one row per cluster member with its elected canonical copy, the
  canonical task and the match type (`exact_dedup_key` or `subset_content_hash`).
- `source_stats.parquet`: raw, unique and duplicate task counts per source. It supplies each
  source's corpus size to the collapse rule.
- `pair_overlaps.parquet`: shared tasks per source pair.
- `manifest.json`: the totals and the duplicate map's SHA-256. Later commands must be given
  that digest; each verifies it against both the manifest and the map bytes.

The Atlas v2 `cross_source_dedup` workflow rebuilds the map for a frozen load by
fingerprinting each source's published payload and writing the prefix above through
`build_duplicate_map` and `write_duplicate_map_artifacts` in
`experiments/post_training/task_curation/cross_source_dedup.py`. That module owns the map
format; the [task curation README](https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/README.md#source-collapse)
owns its selection consumer.

### Code path

- `taskcompendium.source_fingerprints.collapse_contained_sources` applies the containment
  threshold; `duplicate_group_id` builds the group id for a canonical parent.
- `infra/marina/apps/rl_data_catalog/sync_dedup.py` verifies a snapshot, computes the fold
  and, through `server/collapse.py`, writes `atlas_v2_duplicate_groups` with
  `collapse_members` and `load_collapse_groups`. `collapse_report.py` prints the same rows
  without writing.
- `experiments/post_training/atlas_v2/enrichment/subset_collapse.py` folds the map through
  the Atlas v2 pipeline. `merge_collapse_members` re-parents the sources the map folds and
  keeps the catalog's other overlap groups.
- `server/collapse.py::collapse_groups` and `server/atlas_v2_bridge.py::_v2_duplicate_groups`
  build the group objects the API serves; `server/duplicate_folding.py::canonical_duplicate_group`
  normalizes stored groups onto canonical source ids.

### API and interface

`GET /api/sources` adds `duplicate_group` to every source in a group. Its Available count
covers top-level rows only, and `collapsed` and `groups` report the fold. `GET /status`
reports the same fold as `collapsed_sources` and `duplicate_groups`. A frozen Atlas v2 load
records `available_sources` and `total_tasks` over top-level Available rows
(`top_level_source_counts` in `experiments/post_training/atlas_v2/db.py`).

The source table nests folded members behind the parent's toggle and states how many rows
are folded. A folded source keeps its own page at `source.html#source_id=<source id>`,
which shows its group id, canonical source and partial-overlap notes, so provenance stays
reachable after the fold.

### Downstream consumers

- Curriculum selection reads the map through `SelectionConfig.duplicate_map_path`:
  `DuplicateMapIndex.from_parquet(path).dropped_members_for_sources(sources)` returns the
  non-canonical `(source, task)` pairs to drop. `task_selection_step(curated, recipe, duplicate_map=step)`
  binds the map to a selection.
- Spec drift reports folded members in `SpecDriftReport.collapsed_sources` and excludes
  them from `undeclared_sources`, because their canonical parent covers them.

### Operations

Record the digest before running these commands; each verifies it and refuses a mismatch.

```bash
# Print the folds a snapshot produces without writing anything.
uv run python -m infra.marina.apps.rl_data_catalog.collapse_report \
  --prefix "s3://marin-us-east-02a/marin/rl-data/atlas/cross_source_dedup/$LOAD_ID" \
  --expected-sha256 "$DUPLICATE_MAP_SHA256"

# Verify the snapshot, then replace atlas_v2_duplicate_groups in one transaction.
uv run python -m infra.marina.apps.rl_data_catalog.sync_dedup \
  --dsn "$ATLAS_DSN" --load-id "$LOAD_ID" \
  --prefix "s3://marin-us-east-02a/marin/rl-data/atlas/cross_source_dedup/$LOAD_ID" \
  --expected-sha256 "$DUPLICATE_MAP_SHA256" --dry-run

# Fold the same map through the Atlas v2 pipeline, keeping the other overlap groups.
uv run python -m experiments.post_training.atlas_v2.cli enrich-collapse \
  --dsn "$ATLAS_DSN" \
  --prefix "s3://marin-us-east-02a/marin/rl-data/atlas/cross_source_dedup/$LOAD_ID" \
  --duplicate-map-sha256 "$DUPLICATE_MAP_SHA256"
```

Rerun `sync_dedup` without `--dry-run` to apply the verified fold; `--dry-run` applies and
then rolls back. Apply the fold before the Atlas v2 release pipeline freezes a load, because
`snapshot_db` records the top-level counts the fold produces and `compat_probe` and
`flip_live` then publish that load. Publish changed reader code with the `marina release`
procedure in [Updating Atlas](#updating-atlas); code release and catalog data remain
separate operations.

## Updating Atlas

Source code lives in `infra/marina/apps/rl_data_catalog/`. Its migration
creates the SQL tables; it does not read object storage or run curation.
Publish code when the schema or UI changes, then load data explicitly:

```bash
uv run marina validate infra/marina/apps/rl_data_catalog
uv run marina release-status infra/marina/apps/rl_data_catalog --json
uv run marina apps versions fb11c931-5861-4878-8bb5-a964d652b45f --json
uv run marina release infra/marina/apps/rl_data_catalog --base-version CURRENT_VERSION

uv run python infra/marina/apps/rl_data_catalog/load.py \
  --app-id fb11c931-5861-4878-8bb5-a964d652b45f
```

`applet.toml` declares the existing app's UUID. Any authenticated internal
Marina user can release an update. By default, source must be a clean
checkout at the current remote main. A Marina image deployment does not publish Atlas. A
default release records its source commit and subtree hash in the immutable package;
`release-status` reports whether that tree matches this checkout.

Atlas cuts from an integration branch, so its releases pass
`--release-branch <integration-branch>`: the guard verifies a clean checkout whose
commit the remote branch already contains (its tip or any merged commit) and the
release records the branch beside the source commit. `--allow-dirty` releases
branch or uncommitted source without verified Git provenance and must not be used
for Atlas releases; `release-status` then reports `unrecorded` from a clean checkout.

The loader defaults to the published catalog in CoreWeave's `us-east-02a` bucket at
`s3://marin-us-east-02a/marin/rl-data/catalog/production`.
Use `--catalog-root` to explicitly select another catalog, such as a local preview.
The default keeps production updates independent of an operator's local curation cache.
The same loader also mirrors the Datakit SFT decision inventory and reloads when
that registry changes, so an SFT-only change needs no curation campaign. It
requires each admitted receipt to name the registered source at the revision
that source downloads before the load proceeds.

Use a production FULL [curation campaign](task-curation.md#storage-and-publication)
to update the shared catalog. Select changed sources with `--source`; publishing a
declaration alone does not execute its pipeline. The curation reference describes
cache reuse, publication and how unselected or removed sources are handled.

After the campaign publishes, run the loader above to refresh Postgres. The shared
catalog updates during production runs; Atlas refresh remains an explicit operation
and can be retried without inference or a Marina restart. Curriculum publication
and import are separate; grading a new source does not generate its heatmap coverage.

Coordinate the code release and data load: the API returns 503 until a catalog
has been selected. Schema changes may require downtime. A failed or concurrent
catalog import can be retried; run large imports in the catalog's storage region.

The production catalog references immutable shards in
`s3://marin-us-east-02a/marin/rl-data/migrations/2026-10-15/`.
Retain this archive: it remains part of production storage. The original GCP
execution artifacts and model-request cache remain in their original locations.

For a local preview, start disposable Marina and Postgres, then run the same
loader against a local curation cache using the printed app ID and origin:

```bash
uv run marina release infra/marina/apps/rl_data_catalog --local --json
uv run python infra/marina/apps/rl_data_catalog/load.py \
  --catalog-root ~/.cache/marin/rl-curation/campaigns/catalog \
  --app-id PRINTED_ID --url PRINTED_ORIGIN
```

Inspect the inventory, an assessment and its task evidence. Stop the local stack
with Ctrl-C when finished; its database is disposable.

## Curriculum coverage

**By curriculum** opens a heatmap of all curriculum domains and their topics.
Choose a domain from the picker or open an area to see its topics and skills.
Breadcrumbs return to parent areas or all domains. Search names and descriptions
across the curriculum, and filter counts by source or training/evaluation use.
The URL preserves the selected area and filters. Select a count to read sampled
examples, then open an example for its public instruction preview, embedding
text, cosine similarity to curriculum anchors and alternative matches.
Long instruction previews record the original character count and truncation.

Displayed cosine scores are similarities; distance is `1 - similarity`.
The export uses fixed maximum distances of 0.45 for subjects and 0.25 for
capabilities. A task can have a capability match, a subject-only match, no
match within the cutoff, insufficient context, or a skipped embedding.
Alternative subject and capability matches remain available in sampled task details.

Counts shade each area on a logarithmic scale; zeros stay visible to expose gaps.
Domain counts include tasks that match the subject but fall outside the
capability cutoff. Topic and skill counts require a capability match. Opening an
area loads its sampled examples below the map;
**Read sampled examples** jumps to that list. Empty areas explain when no
examples are available.

Heatmap counts and outcome totals describe every task
instance in the exported population. A Zephyr pass computes these counts by
source and curriculum node, including hierarchy rollups. Postgres sums these
small statistics for dataset and train/eval filters. Overview requests do
not scan task or match tables.

Examples combine two independent deterministic samples: up to 100 tasks per
source and 10 per curriculum node, including subjects, groups and capabilities.
The combined sample removes repeated source/task identities. The task list
and details show this bounded review sample; their size does not change the
full-population counts. Curriculum entries, statistics and samples form the
compact serving dataset. The complete task and embedding outputs stay in
object storage.

Converted populations contain successfully converted TaskSpecs before admission.
They retain training/evaluation intent. Selecting a source shows its full
conversion ledger in **About counts and matching** when available. Sources
outside the release remain in the source inventory, where **Not processed**
filters them for inspection. An inventory-only declaration with a pinned row
count joins the release on a *declared* basis: its Examples count shows without
placement statistics, area or processed-total participation.

Run the embedding graph through `--embed coverage`. The `publication` stage
counts assignment outcomes by source, reconciles complete converted populations
against source manifests, folds in declared-only sources, and writes `release.json` referencing the assignment Parquet. The subsequent `coverage` stage writes aggregated
statistics, bounded example Parquet and `coverage.json` without rerunning
embeddings or matching. Re-running from a completed campaign's `corpus.json`
merges the current dataset declarations over the recorded inventory, so added
sources or count and independent-QC edits reach the release without re-curation.
Load both manifests:

```bash
uv run python -m infra.marina.apps.rl_data_catalog.load_curriculum \
  --release IMMUTABLE_RELEASE_ROOT/release.json \
  --coverage IMMUTABLE_COVERAGE_ROOT/coverage.json \
  --app-id APP_ID --url MARINA_ORIGIN
```

The loader reads statistics and sampled task files. It checks sample lineage,
training/evaluation use, curriculum references and sample counts. It reconciles
statistics against complete-population totals in the task release manifest before atomically selecting
the release. Byte-bounded SQL requests keep import work proportional to the
compact export. Failed loads preserve the selected release; the current and
previous releases are retained. Run one curriculum loader per app at a time.
APIs read Postgres without cloud scans.

Start the local stack as shown in [Updating Atlas](#updating-atlas), then use the
same curriculum-loader command with its printed ID and origin. Stop the stack
with Ctrl-C when finished.

## Historical reviews

Historical reviews and raw artifacts remain in their original Postgres tables.
They do not affect current grades. Atlas retains an archive reader; the previous
manual review, source-verification and difficulty workflows are removed.

