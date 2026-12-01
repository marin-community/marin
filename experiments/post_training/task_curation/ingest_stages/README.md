# atlas-ingest, atlas-repair, atlas-improve and atlas-continue

These commands qualify one source through the same sealed artifact graph. Each
has its own eligibility gate, checked before a queue claim, issue comment or
payload transfer:

- `atlas-ingest` accepts an unknown source, absent from both the Atlas catalog and
  its maintained pending intake and metadata exclusions.
- `atlas-repair` accepts an existing, immutable pinned Excluded source with typed
  Reasons. Its configured dataset and revision must match the declaration.
- `atlas-improve` accepts an existing, immutable pinned Admitted (Available) source
  whose config carries a typed improvement: a closed allowlist of change classes
  (`environment-rebuild`, `grader-repair`, `row-content-repair`, `ruled-row-exclusion`,
  `binding-reconciliation`), an evidence pin naming the release the improvement answers
  to, and — for environment rebuilds — the digest-keyed build-context root. Available
  status is never violated: the served release keeps serving until the improved evidence
  passes every required check and lands atomically. Any other starting state is refused,
  and a change outside the allowlist defaults to exclude + repair.
- `atlas-continue` accepts an existing, immutable pinned Pending source whose declaration
  carries at least one typed pending claim (`PendingClaim`): it claims that declaration
  and reasons, and reuses prior sealed stage receipts through the shared carry-forward
  verifier — each listed receipt binds by byte identity and exact-input digest, and a
  receipt recorded under an older stage implementation version refuses. Everything else
  re-measures. An intake-queued row with no pinned declaration enters through
  `atlas-ingest`'s `CANDIDATES` row instead.

An Available, Pending, Deprecated, unpinned or reasonless source cannot enter
repair. A known source cannot enter ingest. These commands do not change the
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

Install the workspace's normal CPU/test environment with `uv sync --extra cpu
--group test`. Infrastructure credentials (`HF_TOKEN`, `CW_KEY_ID`,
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
receipts. Changed or missing evidence refuses reuse. A changed config or source
revision derives a new graph identity. Source registration and license/index
updates are immutable documents selected through Git pointers. `atlas-push`
checks their expected base inside its landing lock, then runs catalog tests,
source-fingerprint CI and the declaration audit. A moved shared pointer requires
rebasing and a new survey; entries cannot be dropped by replacing an index.
The requester receives a policy-marked pickup and terminal comment when its queue
row identifies an open issue.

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
registry pointers govern the final overlap check and guarded Git landing.

This option and `--execution-revision` are mutually exclusive. Source starting
state gates apply to each invocation. Register the reported Iris root before
submission under the standing operating procedure.
