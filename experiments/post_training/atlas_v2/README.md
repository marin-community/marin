# Atlas v2

Atlas v2 records RL data ingestion in separate `atlas_v2_*` tables. Each source
resumes from its earliest missing valid receipt. Changes to a declaration,
upstream pin, converter, or grader can invalidate dependent stages.

## Ingestion

The pipeline checks the source license (Stage 1), archives pinned input files, converts
and deduplicates tasks, validates execution environments, and runs grader
controls. Per the 2026-11-27 user ruling, license provenance is established at
ingest time for each `source_id` and carried forward across revisions of that
same source (for mixed per-item sources repaired at ingest to permissive-only
items, such as OpenSWE, the permissive license set is the ingest record carried
forward). Updating an existing source's upstream pin therefore re-enters at
`archive` while preserving its valid `license_check` receipt; only a genuinely
new `source_id` runs a fresh `license_check`. It reviews retained tasks for quality and runs Datakit's benchmark
key scan followed by mmBERT encoder scoring. A successful commit records the final task
artifact and marks the source Available. Production workers require the
checkout commit to be on the locally tracked `origin/main`.

A declaration change to a source that is already Available invalidates the
stages its changed components feed. Instead of dropping back to Pending, the
source becomes **Drifted**: it keeps the task artifact, digest, task count and
commit receipt it last committed, so frozen loads and consumers keep using it,
and the registry records the drift's entry stage (the earliest invalidated
stage), the changed components, the old and new digests, and the commit that
detected it. The next pipeline run resumes from the entry stage; a successful
commit returns the source to Available and clears the drift record, a terminal
stage verdict excludes it, and an infrastructure failure leaves it Drifted with
its last committed tasks intact. Further drift while Drifted only moves the
entry stage earlier.

The Iris entry point is `python -m experiments.post_training.atlas_v2.iris_worker`.
It takes explicit source IDs and requires LLM and Daytona credentials for
production. The worker reads the Daytona data-account key from
`DAYTONA_DATA_API_KEY` by default. Run it on Iris in `cw-us-east-02a` and pass the pre-built Datakit
reference keys step directory with `--decon-keys-path`. The keys, pinned
[item table](../../datakit/decontam/items.py), and [encoder models](../../datakit/decontam/config.py)
must exist under `s3://marin-us-east-02a/marin` before ingestion starts. Datakit
schedules scoring on H100 workers in the same cluster.

The worker requires a registered conversion recipe and an explicit storage
root. Converted Parquet stores the TaskCompendium task in `task_json`.
Sandbox grader controls use a fresh Shellbox context for each trial. Judge
controls use the configured LLM endpoint.

`--decon-text-field` selects the task column and defaults to `prompt`. The
decontamination receipt records the column, keys, scorer version, and cutoff.
Permissive mode removes flagged tasks. Strict mode excludes a source with any
flagged task. A new input pin causes the next ingest to refresh the existing
decontamination receipt and its downstream promotion.

Use `--dry-run` with a local SQLite database, local storage root, and fixture
files for a smoke test.

PostgreSQL URLs using `postgresql://` use Marin's bundled pg8000 driver.

## Catalog releases

A release freezes source rows into a load and checks the v2 API and pages on a
local preview server. A live flip updates `atlas_v2_current` and rolls back if
the post-flip checks fail. The deployed Atlas app reads the existing catalog
tables. Deploying a v2 reader and checking its live responses is a follow-up.

## Declared use and tags

Every source spec carries the `intended_use` and tags its catalog declaration
states, and both are recorded in `atlas_v2_source_registry` at Stage 0 and again
at Stage 9 promotion. The API serves the declaration's own tags plus the derived
`atlas-v2` provenance tag, and derives `is_benchmark` from the served tags.

Nothing invents a use. A declaration that states no `intended_use` has no spec,
so `load_checkout_sources` reports every undeclared source and refuses the
request instead of promoting it as training data. A snapshot refuses an
`Available` source whose row states no use, and `project_api_sources` raises
`DeclarationMissingError` rather than serving an undeclared source.

A changed declaration is catalog metadata: `spec_sync` refreshes the registry
row's use and tags without revoking any stage, so a source keeps every artifact
it already published.

A source can be reprocessed while a previous catalog load keeps serving its
frozen rows. The QC-drop command prunes defective tasks using stored panel
verdicts or per-task math grader controls. The command queues the downstream stages for the production worker to
process over the retained tasks. Other enrichment commands report shared graders,
calculate cross-source overlap, or derive a source with a smaller environment.

## Local commands

Run a local preview with fixture data, service stubs, in-memory SQLite and
temporary object storage:

```bash
uv run python -m experiments.post_training.atlas_v2.cli run-source --source AI-MO:numina_math --playwright
```

Use the same SQLite database for commands that inspect or change an existing catalog:

```bash
atlas_db=/tmp/atlas_v2.db
atlas_store=/tmp/atlas-v2-artifacts

# Plan work and inspect one source in an existing catalog.
uv run python -m experiments.post_training.atlas_v2.cli plan --dsn "$atlas_db" --all
uv run python -m experiments.post_training.atlas_v2.cli status --dsn "$atlas_db" --source AI-MO:numina_math

# Revoke from one stage or prune tasks flagged by a stored QC panel.
uv run python -m experiments.post_training.atlas_v2.cli revoke --dsn "$atlas_db" --source AI-MO:numina_math --stage convert --reason "converter update"
uv run python -m experiments.post_training.atlas_v2.cli qc-drop --dsn "$atlas_db" --storage-root "$atlas_store" --source AI-MO:numina_math
```

Use `project-load --load-id` with a frozen load ID to inspect its API projection.
The `verify-parity` command replays recorded catalog outcomes into local SQLite
to check schema mapping. It uses recorded verdicts as inputs to the replay.
The default reference is the hosted Atlas applet with the legacy
`atlas_source_registry` installed by the `m0005` migration. Pass
`--reference-json` to replay a saved reference without Marina access.
Available rows require a recorded grader type and sharing mode, QC verdict,
issue rate, panel URI and panel digest. A Drifted row snapshots the receipts,
grader metadata and assessment pinned by the frozen load that last served its
committed release, so the load keeps the caveat beside usable tasks.
[Atlas stage audit and deployed schema](https://github.com/marin-community/marin/blob/024ef236ccf6775627dc42563fd03476d6917bea/docs/references/atlas-stage-audit.md#live-migration-verification).
