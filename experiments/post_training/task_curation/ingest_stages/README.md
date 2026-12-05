# atlas-ingest, atlas-repair, atlas-improve and atlas-continue

These commands qualify one source through the same sealed artifact graph. Each
has its own eligibility gate, checked before a queue claim, issue comment or
payload transfer:

- `atlas-ingest` accepts an unknown source or an existing Pending intake source.
- `atlas-repair` accepts an existing, immutable pinned Excluded source with typed
  Reasons. Its configured dataset and revision must match the declaration.
- `atlas-improve` accepts an existing, immutable pinned Admitted (Available) source
  whose config carries a typed improvement: a closed allowlist of change classes
  (`environment-rebuild`, `grader-repair`, `row-content-repair`, `ruled-row-exclusion`,
  `binding-reconciliation`), an evidence pin naming the release the improvement answers
  to, and — for environment rebuilds — the digest-keyed build-context root. Available
  status stays Available until the improved evidence passes every required check
  and commits atomically in Atlas Postgres. Any other starting state is refused,
  and a change outside the allowlist defaults to exclude + repair.
- `atlas-continue` accepts an existing, immutable pinned Pending source whose declaration
  carries at least one typed pending claim (`PendingClaim`): it claims that declaration
  and reasons, and reuses prior sealed stage receipts through the shared carry-forward
  verifier — each listed receipt binds by byte identity and exact-input digest, and a
  receipt recorded under an older stage implementation version refuses. Everything else
  re-measures. An intake-queued row with no pinned declaration enters through
  `atlas-ingest`'s `CANDIDATES` row instead.

An Available, Pending, Deprecated, unpinned or reasonless source cannot enter
repair. Ingest also accepts a known Pending intake source. These commands do not change the
status taxonomy. Declaration status follows the measured receipts.

## Configure one source

Work in a dedicated Marin worktree and run commands from its root. A reviewed
config lives in `ingest_stages/configs/`; its schema is `IngestConfig` in
`ingest_config.py`. For example:

```json
{
  "source_id": "Nvidia:Nemotron-RL-litmus-bench-v0.2/train",
  "upstream": {
    "repository": "nvidia/Nemotron-RL-litmus-bench-v0.2",
    "revision": "c180425444ebcc6db8dafdb897e51a94927df62a",
    "path": "train.jsonl"
  },
  "intended_use": ["train"],
  "converter_module": "experiments.post_training.task_curation.datasets.litmus.convert",
  "cluster": "cw-us-east-02a",
  "mode": "ingest"
}
```

Each config has exactly one canonical intended use: `train` or `eval`. Separate
uses need separate configs and source identities. Counts, output paths, registry
pointers, license decisions and acceptance claims are measured or resolved from
authoritative state. The converter exports `INGEST_CONVERTER`, a
`RowConverterBinding` containing a row converter, source format, task format,
grader environment and positive control. Every input, including existing
TaskSpecs and Harbor tasks, passes through QUICK TaskSpec conversion and dedup.

The companion `configs/code-contests-repair.json` requalifies the pinned code-contests
retained release: it verifies each canonical row's recorded hash, keeps the digest-pinned
grader environments, and records the new ingestion identity. A dry run supplies no grader verdict;
actual controls require reproducible environments, including hashed dependency
locks. An unpinned workspace install must be fixed before trusting those controls.

## Preflight and dry-run

Install the workspace's normal CPU/test environment with `uv sync --frozen
--all-packages --extra cpu --group test`. Infrastructure credentials (`HF_TOKEN`, `CW_KEY_ID`,
`CW_KEY_SECRET`) belong in the operating environment. Issue writes use
`GITHUB_TOKEN`, or the authenticated `gh` session. Never put credentials in config.

```bash
uv run --no-sync atlas-ingest preflight \
  --config experiments/post_training/task_curation/ingest_stages/configs/litmus-train.json
uv run --no-sync atlas-ingest dry-run \
  --config experiments/post_training/task_curation/ingest_stages/configs/litmus-train.json
uv run --no-sync atlas-repair dry-run \
  --config experiments/post_training/task_curation/ingest_stages/configs/code-contests-repair.json
```

Both local modes capture small catalog, license, queue and registry metadata.
They validate the worker's package and extra selection with `uv sync --dry-run`
without changing the environment, type-check the stages and invoke the worker's exact argv with
local metadata references. This exercises parsing, imports, source attestation,
eligibility, converter loading, GPU placement and graph construction. It does
not run graders, scan dataset payloads, call models, mutate the queue or submit
jobs. The JSON output includes every stage fingerprint, planned job names, reviewer
version and resolved QC cluster.
Production stage behavior is covered separately by behavior tests and a regional run.

To resume an existing sealed execution after a host integration fix, add
`--execution-revision <full-worker-revision>` to `run` or `dry-run`. The command
uses the reviewed `--config` as its source policy. The revision is the earlier
dry-run's `source_revision`, or `revision` in its durable `atlas-ingest-start`
event in `--watchdog-feed`; it is also stored in the sealed `execution.json`.
The command resolves that configuration's execution manifest at the chosen worker revision; output paths are
not operator inputs. It refuses a missing manifest or mismatched policy, argv,
artifact version or location. Fresh live eligibility and queue checks still run.
For submission, both the current host and the original worker must be clean and
landed. The worker is preflighted and bundled from an isolated checkout at its
original revision; receipts are not transplanted into the host's new graph.

Completed SAMPLE observations are resolved through the producer campaign
manifest's actual review-artifact pointer. The host verifies the frozen panel,
reviewer identity, observations and counts before binding them. Missing,
ambiguous or corrupt successful results fail closed. During resume, each existing
prepare, SAMPLE or complete Iris root job is reattached instead of submitted
again. A completed review remains evidence
even if the driver later failed during cleanup; returned judgments are preserved.

The equivalent module entrypoint is:

```bash
uv run --no-sync python -m experiments.post_training.task_curation.ingest_stages \
  ingest dry-run --config experiments/post_training/task_curation/ingest_stages/configs/litmus-train.json
```

`--queue <path>` overrides the maintained `CANDIDATES.md` intake queue.
Ingest requires exactly one matching row and refuses conflicting pins or issue
links. Repair derives its work claim from the existing declaration and Reasons;
it leaves the new-source queue unchanged. `--watchdog-feed <path>` and
`--landing-log <path>` select the shared alert feed and atlas-push landing log.
No local scheduler or background polling service is installed.

## Run and resume

Land the converter, config and command code through `atlas-push` first. `run`
requires a clean checkout and proof that its exact source revision landed.
Register the planned job names with the coordinator before submission.

```bash
uv run --no-sync atlas-ingest run \
  --config experiments/post_training/task_curation/ingest_stages/configs/litmus-train.json
```

Replace `atlas-ingest` with `atlas-repair` for the repair config. The host freezes
execution metadata before claiming work. It submits interactive CPU roots in
`cw-us-east-02a`, where all upstream downloads, conversion, census, overlap,
lexical scans and private publication run. Full source populations stay on regional
workers. These roots request the admin-gated `CONTAINER_PROFILE_PRIVILEGED`,
matching the maintained curation driver, to host Shellbox's nested bubblewrap
sandbox for grader controls. Each worker probes that sandbox before dataset work;
an unavailable sandbox fails the run. The host reads small metadata,
frozen review panels and receipts. SAMPLE has its own root, resolved from the pinned
reviewer's scratch-bucket region and accelerator requirements in checked-in storage
and Iris configurations. Only its selected panel crosses to that region.

The stages are claim, license, upstream staging, conversion, dedup, census,
fingerprint/overlap, backend/oracle controls, lexical scan, SAMPLE and declaration.
The license assessment precedes acquisition. Population resolution checks the
exact pin, digest and declared count before opening shards. Fingerprint inputs
map file URIs to SHA-256; locators stay in the data region. Overlap uses the
maintained CI implementation. Oracle-bearing tasks run the reference control
beside the noop control; a no-oracle task proves its grader fails closed
through the noop control and the source's filtration ends as No Oracle with a
static-retention receipt. Unknown or unsupported grading outcomes refuse
qualification.

Training contamination uses the existing full raw archive and mechanical
retention publishers. Evaluation keeps its measured benchmark population.
Changed retained bytes receive a fresh overlap survey. Previous populations
remain immutable evidence; only the new exact pin and locators are registered.
No later survey discovers populations by a staging-folder convention.

SAMPLE is informational. At most 5% no-verdict observations qualify a SAMPLE
receipt; provider failure or an inconclusive panel records no passing receipt
and does not block admission. Corrupt observations fail verification.

Re-running the same code and config reuses its frozen execution and sealed stage
receipts. Atlas Postgres owns current lifecycle and stage receipt selection. A
cached receipt must match the DB row's source, population pin, implementation
version, URI and digest; its regional inputs and outputs are still byte-verified.
Changed inputs remeasure and replace the stage's current DB measurement; conflicting
results for identical inputs refuse. Stage implementation versions also participate
in the graph fingerprint.

Qualification verifies the DB-owned declaration receipt, locks the source without
waiting, repeats eligibility, and commits the new lifecycle and retired claims in
one transaction. An identical completed qualification can retry after interruption.
The requester receives a policy-marked pickup and terminal comment when its queue
row identifies an open issue. Source lifecycle changes no longer create Git commits.

The [next-release stage audit](../../../../docs/references/atlas-stage-audit.md)
records which responsibilities remain and which projection stages move into DB queries.

See [INVENTORY.md](INVENTORY.md) for the maintained-helper mapping and historical
script retirement policy.


## Publication-only continuation

When publication code needs a correction after SAMPLE has completed, keep the
original execution and its receipts sealed. Run a new publication execution at
the current landed revision:

```bash
atlas-ingest dry-run --config path/to/source-train.json \
  --publish-from-execution <full-original-worker-sha>
atlas-ingest run --config path/to/source-train.json \
  --publish-from-execution <full-original-worker-sha>
```

The dry-run reports one publication root and its validated HF destination. The
command binds the original execution and SAMPLE receipt by URI and digest,
requires unchanged converter bytes, and repeats eligibility, queue and license
checks. The regional worker verifies the parent evidence and reviewer identity,
then publishes and qualifies the retained population. Original conversion and
QC provenance stay attached to their original producers; the publication and
retained measurements record the new code revision. Fresh catalog inputs and
registry pointers govern the final overlap check. The host then commits the
qualification through the same Atlas DB transaction as a full execution.

This option and `--execution-revision` are mutually exclusive. Source starting
state gates apply to each invocation. Register the reported Iris root before
submission under the standing operating procedure.


## Database configuration and migration

Ingest hosts and regional workers require an explicitly configured database and
schema. Set `MARINA_DATABASE_URL` and `ATLAS_DATABASE_SCHEMA`, or use Marina's
`CLOUDSQL_CONNECTION`, `PGDATABASE`, and `PGUSER` IAM configuration together with
`ATLAS_DATABASE_SCHEMA`. There is no production default. Iris receives a database
URL through its secrets mechanism; schema and IAM connection settings are worker
metadata. The worker identity must already have access to the selected database.

Apply the packaged Atlas migrations to the chosen schema before ingestion. Migration
`m0005_source_registry_and_receipts` adds the current registry and stage receipts, plus full registry/receipt snapshots on `atlas_loads`;
the migration runner discovers numbered migration files automatically. Do not apply
this migration to production or change release selection until cutover is approved.

For a disposable local database, apply migrations with the same configured store
that runtime ingestion uses. This creates the named schema if it does not exist:

```python
import os
from marina.db import UrlDatabase
from experiments.post_training.task_curation.atlas_db_store import atlas_store, cut_release_load
from infra.marina.apps.rl_data_catalog.migrate import apply_migrations

with atlas_store(UrlDatabase(os.environ["MARINA_DATABASE_URL"]), os.environ["ATLAS_DATABASE_SCHEMA"]) as store:
    apply_migrations(store.connection)

# After importing and verifying the reviewed baseline:
with atlas_store(UrlDatabase(os.environ["MARINA_DATABASE_URL"]), os.environ["ATLAS_DATABASE_SCHEMA"]) as store:
    cut_release_load(store, "local-cut-1", "reviewed-snapshot-id")
```

The legacy importer resolves SHA-pinned Hugging Face registry JSON and preserves
every JSON document under `datasets/`, plus its sibling `retired-inventory-only.json`.
It never dereferences corpus, population, or receipt payload URLs in object storage.
A first import requires a lifecycle snapshot shaped as:

```json
{
  "provenance": {"snapshot_id": "reviewed-catalog-snapshot"},
  "sources": {
    "Example:source": {
      "id": "Example:source", "display_name": "Example", "status": "Pending",
      "stage": "Measurements pending", "owner": "intake", "dataset_id": "example/repo", "dataset_revision": "full-git-sha"
    }
  }
}
```

For a public-view export, join [sources](https://atlas.oa.dev/api/sources) with
[source statuses](https://atlas.oa.dev/api/source-statuses) on `id`; require the
responses' `snapshot_id` values to agree. Export full declarations and lifecycle
rows from one reviewed catalog snapshot;
retain its identity and export location in `provenance`. Public APIs redact private
content, so an API export establishes parity with that exported view only. It does
not prove parity with private declarations or later branch-only lifecycle changes.
SHA-pinned registry references are read from each local JSON pointer; the
`repo`, `revision`, `path`, and `sha256` fields select and verify its HF document.
The importer keeps the baseline in Postgres for repeat imports and verification.
Current local manual claims demote sources to Excluded and merge their exact
claims; Deprecated sources retain their replacement semantics. Local carried-admission
and consumer decisions replace the corresponding declaration metadata. Historical
receipts and retirement records never promote a source by inference:


```bash
uv run --no-sync python -m experiments.post_training.task_curation.atlas_db_store import \
  --database-url "$MARINA_DATABASE_URL" --database-schema "$ATLAS_DATABASE_SCHEMA" \
  --lifecycle-snapshot path/to/lifecycle-snapshot.json
uv run --no-sync python -m experiments.post_training.task_curation.atlas_db_store verify-parity \
  --database-url "$MARINA_DATABASE_URL" --database-schema "$ATLAS_DATABASE_SCHEMA"
```

Repeat import refuses to overwrite lifecycle changes made after the baseline.
Parity compares every source field, exact local JSON bytes, resolved registry
payload, receipt digest, and row count. Archive rows use reserved `legacy-document:`
and `legacy-entry:` subjects and never count as passing ingestion evidence.
Historical receipt families retain their original shapes; remeasurement is required
before they can serve as the current graph's typed stage receipts. DB carry-forward
accepts one current passing stage receipt for the exact source, pin and version.

`atlas-repair close-source --config path/to/closure.json` verifies sealed typed
evidence and commits the Excluded status, claim, replacement source and closure
receipt atomically. Duplicate closures require a distinct Available keeper. The
command uses the configured DB and creates no Git commit or push. `--dry-run`
verifies evidence and prints the proposed claim without writing. For example, a
license closure config has this shape (`sha256` is the digest of the receipt bytes):

```json
{
  "source_id": "Example:source", "reason": "license-ban", "ruling": "Reviewed policy ruling",
  "license_ban": {"assessment": {"uri": "s3://bucket/license-assessment.json", "sha256": "64-hex-digest"}}
}
```

For a duplicate closure, use `reason: "duplicate-of-source"` and
`duplicate_of_source: {"canonical_source_id": "Example:keeper", "receipt": {"uri": "...", "sha256": "..."}}`.
The keeper must be a different source whose current DB status is Available.
The complete config schema is `SourceClosureConfig` in `source_closure.py`.

`cut_release_load(store, load_id, snapshot_id)` cuts an unselected load from one
SQL snapshot of the registry and latest passing receipts at each source's selected
pin. It writes `atlas_loads` and `atlas_source_lifecycle` in the caller's transaction.
Full registry rows and selected receipts live in `atlas_loads.source_registry_snapshot`
and `atlas_loads.stage_receipts_snapshot`; the lifecycle projection retains its
existing typed API shape. An existing load ID refuses; later registry updates do not change prior cuts. A
Pending source must already carry a typed stage and owner. Invalid lifecycle rows
roll back the whole cut. This helper supplies lifecycle snapshots;
the [Atlas release procedure](../../../../infra/marina/apps/rl_data_catalog/RELEASE.md)
remains necessary before serving a load.
