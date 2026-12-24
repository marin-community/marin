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

**By source** lists individual sources with their catalog, converted example
count, training/evaluation use, current sampled quality, any independent QC the
pinned release performed, whether the source is Daytona safe, and the curriculum domain
with the most mapped examples. Search names, datasets or tags; filter by catalog,
use or quality; select a column heading to sort. Filters and sorting are included in the URL. CSV export
includes the filtered rows in the displayed order.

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
release's own admission evidence — verdict, method, reviewed count, admitted count
where the release claims one, and a link to its pinned manifest — beside, and
distinct from, the sampled quality. Open a source for
pipeline details and links to its original dataset, assessment and curriculum
coverage. The leading curriculum domain links directly to that source's coverage
within the domain. On small screens, the table keeps name, count and quality
visible; source details contain the remaining fields.

## Untracked candidates

**Untracked candidates** lists sources that no Atlas catalog row holds in any
status, so Pending, Excluded and Deprecated rows also count as tracked. Each row
carries the source name, its origin link, the use an input proposes, and the
inputs that name it: the Source queue app (`fd307791`), the seed-task
rollouts and the ingest queue in `CANDIDATES.md`. A source that several inputs
name is one row with every input recorded. The per-input counts reconcile each
input: how many rows it contributed, how many already have an Atlas row, and how
many are candidates.

The list is a seeded snapshot, not a live diff, so it records the Atlas load it
was diffed against. Rebuild it after the catalog or an input changes:

```bash
uv run marina apps sql fd307791-de6e-4d59-b89d-721a2ad64f8a \
  "SELECT key, name, url, kind, category, state FROM sources ORDER BY id" \
  > /tmp/source-queue.json
uv run python -m infra.marina.apps.rl_data_catalog.seed_untracked_candidates \
  --app-id "$ATLAS_APP_ID" \
  --source-queue /tmp/source-queue.json \
  --pool-sources <155-seed-task-rollouts>/repro/sources.json \
  --candidates-md <CANDIDATES.md> \
  --out /tmp/untracked-candidates.json \
  --parquet-out /tmp/untracked-candidates.parquet \
  --commands-out /tmp/untracked-candidates.sh
```

`--app-id` is the released Atlas app that owns the tables, which
`uv run marina apps list` reports. Review the JSON counts, then run the written
commands. They load the candidate rows, publish the load row that switches the
view, and delete the previous snapshot. Atlas serves only the newest load row, so
the switch happens after every candidate row is loaded.
`atlas_v2_untracked_candidates` holds the rows and
`atlas_v2_untracked_candidate_loads` holds the load and its per-input counts.

Atlas serves the catalog and has no declaration write path, so the page shows the
declaration step instead of a button: declare the source on main in
`experiments/post_training/task_curation/datasets/`, registered through
`sources.py::all_sources`, then run
`uv run python -m experiments.post_training.atlas_v2.cli spec-sync --on-main`
against the Atlas database, which registers it Pending.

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

