# Atlas v2

Atlas v2 records RL data ingestion in separate `atlas_v2_*` tables. Each source
resumes from its earliest missing valid receipt. Changes to a declaration,
upstream pin, environment, grader, or stage mode can invalidate dependent
stages. A converter change cannot: Atlas serves the archived converted tasks a
source already produced.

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
Conversion ends with the environment-profiling substage: it grid-searches the
smallest sandbox size (cpus, memory, disk, startup and per-turn timeouts, and
the network policy, denied first) at which a seeded sample of the source's
golden controls still pass and its negative controls still fail, stamps that
size on every task's agent and grader environment, and records the grid, sample
and per-point outcomes in the convert receipt. A machine-bearing environment
that is still unsized fails conversion rather than falling back to a default;
actorless tasks that need no machine stay exempt.
Sandbox grader controls use a fresh Shellbox context for each trial. Judge
controls use the configured LLM endpoint.

`--decon-text-field` selects the task column and defaults to `prompt`. The
decontamination receipt records the column, keys, scorer version, and cutoff.
Permissive mode removes flagged tasks. Strict mode excludes a source with any
flagged task. A new input pin causes the next ingest to refresh the existing
decontamination receipt and its downstream promotion.

Use `--dry-run` with a local SQLite database, local storage root, and fixture
files for a smoke test.

### Stage waves

Submit a stage wave from the repository root with the canonical launch contract
(`cw-us-east-02a`, `CONTAINER_PROFILE_USERNS`, the Daytona/HF/PyPI/Docker egress
allowlist, isolated `daytona`/`hf`/`evals` secret refs and `--no-wait`):

```bash
uv run python -m experiments.post_training.atlas_v2.cli submit-wave \
  --job-name atlas-pending-wave-01 \
  -- python _run_m3_batch.py \
    --batch-name wave-01 \
    --base-db-uri s3://marin-us-east-02a/marin/scratch/atlas-manager/base/atlas_v2.db \
    --batches-uri s3://marin-us-east-02a/marin/scratch/atlas-manager/batches/wave-01.json \
    --results-prefix s3://marin-us-east-02a/marin/scratch/atlas-manager/results \
    --storage-root s3://marin-us-east-02a/marin/rl-data/atlas \
    --decon-keys-path s3://marin-us-east-02a/marin/datakit/decontam/_keys_28c60fc2 \
    --spec-commit-sha <spec-sha> \
    --worker-commit-sha <worker-sha> \
    --worker-branch <branch> \
    --stop-after runtime_check
```

The command submits non-blocking and prints the job ID and dashboard URL. Pass
`--target-cluster <cluster>` to override the default execution peer and repeat
`-e KEY VALUE` for extra worker environment variables. Do not add the HF write
secret to a stage wave; the launcher only grants the standard stage refs.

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

## Drift reports

`drift-report` compares the specs declared on `origin/main` against the
component digests stored in `atlas_v2_source_registry`. It is report-only: it
opens no write transaction and never revokes stages, updates digests, or
registers a pending source, so it is safe to run against the live catalog on a
schedule. A registered source whose declared spec changed reports each differing
component digest (`upstream_digest`, `env_digest`, `grader_digest`,
`modes_digest`), the old and new digest, and the stages a real
`spec_sync` would revoke, including the downstream cascade of the stage the
changed digest gates. Sources declared on `main` but absent from the
registry are listed as `new_sources`. Registry rows absent from `main` are
listed as `undeclared_sources`: sources still in service that the checked-out
main no longer declares. The bucket excludes derived rows and rows in the
`Removed`, `Excluded` or `Deprecated` statuses, so it reports a declaration
gap rather than restating sources the catalog already took out of service.
Rows whose digests were never stamped report `uninitialized_digest` instead of
drift, so backfilled rows are not confused with post-stamp changes. The command
exits 0 whether or not it finds drift; read the `drift` field or the summary
line.

`--source` narrows the run to the sources named. A filtered run loads only
those declarations, so it judges only the registry rows it asked about: a
declared source it did not select is never reported as `undeclared_sources`.
A local `--dsn` must already hold an Atlas catalog. The command reads the
schema before it opens the database, so a path to some other SQLite file is a
usage error rather than a catalog it would create and then report as empty.

`converter_digest` is not a drift component. A source that was already converted
is served from its archived converted tasks, so the converter declared on `main`
has no bearing on it: changing the converter's name, version, source format, or
config revokes no stage, including `convert` and everything downstream of it.
The registry row keeps the digest it was stamped with, and neither `spec_sync`
nor `drift-report` compares it.

```bash
uv run python -m experiments.post_training.atlas_v2.cli drift-report \
  --dsn /tmp/atlas_v2.db --commit-sha "$(git rev-parse origin/main)" --json
```

Without `--commit-sha` the command requires `HEAD` to be on `origin/main`, the
same rule as `spec-sync`. Pass `--commit-sha` explicitly when the checkout has
no `origin/main` ref.

On Iris the report runs as a short CPU job in the catalog's region. The command
reads the DSN from the `ATLAS_DSN` secret, which Iris unpacks from
`--secret-ref` into `/run/rigging/secrets`, so the credential never appears in
the job command or its description. Reference the OpenBao entry that holds
`ATLAS_DSN`:

```bash
uv run iris --cluster=cw-us-east-02a job run \
  --job-name atlas-drift-report \
  --tracking-category data-processing \
  --description "Atlas v2 spec drift report" \
  --enable-extra-resources --cpu 1 --memory 4GB --max-retries 1 \
  --secret-behavior isolate --secret-ref "$ATLAS_SECRET_REF" \
  -- python -m experiments.post_training.atlas_v2.cli drift-report --json \
  --output-uri "s3://marin-us-east-02a/atlas/atlas_v2/drift/$(date -u +%Y%m%dT%H%M%SZ).json"
```

`--output-uri` writes the JSON report once to object storage; the store refuses
to overwrite an existing report with different content.

Iris schedules no repeating jobs, so the recurring trigger comes from an
existing Marin schedule mechanism: a watch under `infra/loom/watches/` wired
into `infra/loom-cw/Pulumi.cw-us-east-02a.yaml`, or a runner in
`infra/marina/runtime.toml` when the trigger belongs to an app. Both run a
command on a cron, so neither needs extra job code: point the trigger at the
`iris job run` command above.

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
