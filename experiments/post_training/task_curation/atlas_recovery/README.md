# Atlas database recovery experiment R1

This package runs synthetic execution fixtures against a disposable PostgreSQL 16
server on Iris. It creates no admitted source, release, serving schema, infrastructure
role or live writer. The reusable commands remain in `finestore.atlas`; these modules
bind the commands to native Iris requests, object storage and fault injection.

Code review and exact-job approval are required before either submission verb.
The image build and recovery experiment have separate approvals. Preparing small
code/context objects does not submit a job. The launcher requires a clean commit
landed through [`atlas-push`](../../../../infra/ci/atlas-push) and refuses an existing Iris parent context.
The experiment owner assigns an approving coordinator and a read-only auditor.
Record their identities and approval decision references in `review.json` beside
the prepared `build-plan.json`. The build's executable freeze is that plan, its
referenced spec, the landed code and the exact job names and resource bounds below.
For recovery, add the prepared manifest reference and pinned runtime image receipt.
Send this review packet and validation evidence to both reviewers; obtain the
coordinator's exact-job approval after independent review before submission.
Changed inputs or an expired deadline require a new packet and approval.

## Bounds and identities

The direct controller is `cw-us-east-02a`, region `US-EAST-02A`.
`manifest.jobs()` supplies every recovery job name and allocation:

- `/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-pg`: 2 CPU, 4 GiB RAM.
- `/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-control`: 2 CPU, 4 GiB RAM.
- At most five deterministic children of the control root: 1 CPU and 1 GiB each,
  at most two concurrently. Each has a five-minute runtime limit; the application-failure
  child has one retry (ten minutes reserved). Other children have zero retries.
  The budget-refusal case never launches a child.

The recovery allocation is capped at 6 CPU and 10 GiB RAM concurrently. A persisted
45-minute deadline bounds retries. PostgreSQL retains immutable CPU reservations
and concurrency permits; provider absence or unknown usage never releases them.
A scratch-only database trigger commits the dispatch marker and its matching permit
in one transaction. A pre-marker validation or quota refusal commits neither; there
is no special bypass for the budget-refusal fixture.
All recovery jobs use the default container profile and `CLUSTER` egress, with no
runtime dependency installation. Native task identity and secret-file mounting are
preserved. Only the scratch PostgreSQL job receives its bootstrap password and TLS
private key. The independent verifier uses a read-only role. The launcher generates the one-run
PostgreSQL passwords and TLS key/certificate in memory, passes them in isolated
native secret mounts and never writes their values to the manifest. Existing
`CW_KEY_ID` and `CW_KEY_SECRET` entries are required for both phases.
The desktop launcher resolves the maintained publisher's version-pinned
`REGISTRY_CREDENTIAL_SOURCE` through [`rigging.secrets`](../../../../lib/rigging/src/rigging/secrets.py)
and passes the value in memory to the native `TASKFORGE_REGISTRY_CREDENTIAL` mount.
Use the existing Google credentials; no local registry-credential export is needed.
Storage entries resolve from named secret files, then environment variables if absent.
Prepare the standard CPU workspace environment, including `marin-rigging[secrets]`,
before using the `--no-sync` commands below:

```bash
uv sync --frozen --all-packages --no-default-groups --extra cpu --extra dedup --group test
```

The third runtime-build root is
`/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-runtime-build-r3`. It uses 1 CPU, 2 GiB RAM,
zero retries and at most 45 minutes. Its maintained Taskforge build/push children
run sequentially, each using 2 CPU for at most 18 minutes; the build gets 8 GiB RAM
and the push uses 4 GiB. This preparation uses `CLUSTER` egress to reach the controller,
object store, public dependencies and registries.
[`INTERNET` blocks private controller access](../../../../lib/iris/docs/container-profiles.md#egress-policy),
including bundled-workdir staging and publisher child submission.

The Dockerfile has one pinned PostgreSQL 16 base. It installs uv 0.13.5 from the
publisher's checksum-verified release archive, avoiding the `/uv` image-stage file
that collided with Iris's `/uv/cache` mount. A fixed, signed Debian snapshot supplies
the C compiler required by the locked `pycosat` dependency. The build uses its own
temporary uv cache. Production image construction and publication run in-region;
a small local validation image must pass the complete Dockerfile and its
import/PostgreSQL smoke checks before source freeze.

The new build reserves 7,020,000 allocated CPU-milliseconds (1.95 CPU-hours);
recovery reserves 12,600,000 (3.5 CPU-hours). Preparation also captures both prior
failed builds from Iris. The original `runtime-build` root's native window
contributes a conservative bound with metering kept unavailable. The
`runtime-build-r2` root and its only build child contribute complete native attempt
lifetimes, checked against their exact job names and attempt identities. Missing
observations, unexpected children or identity mismatches refuse preparation.
Version-3 build inputs, receipts and recovery manifests retain both kinds of
evidence. Typed scratch-database rows preserve the original bound and the two
completed R2 attempts. Database checks require their calculated CPU allocation to
equal the historical amount charged to the preparation budget. The six-hour cap
includes all of these allocations. Unknown usage is never settled to zero, and
provider prices are never invented. The ledger budget-refusal fixture uses
explicitly labelled synthetic cost units in its own execution, separate from CPU accounting.

## Prepare and submit

Run from the dedicated, clean worktree after landing the harness. Store local
outputs outside the checkout. Supply secrets through the maintained secret store;
never add them to a plan, manifest, command line or receipt.

```bash
uv run --no-sync python -m experiments.post_training.task_curation.atlas_recovery.launcher \
  prepare-build --repository "$PWD" --output /tmp/atlas-recovery-build-plan
```

This writes `build-plan.json` and uploads bounded code/context/spec objects under
`s3://marin-us-east-02a/atlas-db-recovery/`. Review the exact code identity, root
name and spec deadline with the coordinator before submitting. The deadline is
absolute; an expired plan must be prepared again before any launch attempt.

```bash
uv run --no-sync python -m experiments.post_training.task_curation.atlas_recovery.launcher \
  submit-build --repository "$PWD" \
  --build-plan /tmp/atlas-recovery-build-plan/build-plan.json \
  --output /tmp/atlas-recovery-build.attempt.json
```

The build writes its immutable receipt to `BuildPlan.receipt_uri`. `prepare-gate`
automatically reads that known path, seals its object version and SHA-256, and binds
the pinned runtime image into the recovery manifest:

```bash
uv run --no-sync python -m experiments.post_training.task_curation.atlas_recovery.launcher \
  prepare-gate --repository "$PWD" \
  --build-plan /tmp/atlas-recovery-build-plan/build-plan.json \
  --output /tmp/atlas-recovery-manifest-ref.json
```

Send the manifest, landed harness commit, runtime image digest and exact job names
for independent audit and coordinator sign-off before submitting:

```bash
uv run --no-sync python -m experiments.post_training.task_curation.atlas_recovery.launcher \
  submit-gate --repository "$PWD" \
  --build-plan /tmp/atlas-recovery-build-plan/build-plan.json \
  --evidence-ref /tmp/atlas-recovery-manifest-ref.json \
  --output /tmp/atlas-recovery-launch
```

The launcher independently requires the image-build root and its build/push children
to have succeeded before it allocates the two recovery roots. It persists a launch
attempt before each RPC, uses `EXISTING_JOB_POLICY_ERROR` and never retries an
ambiguous submission. Preserve all attempt files. A missing job lookup does not
prove permission to submit again.

## Faults and evidence

An intent is the durable job request, committed before launch preparation.
The later dispatch marker records the single RPC attempt immediately before the
scheduler call. The intent fixture kills its caller before that marker; the
marker-to-RPC interval remains unpassed.

The experiment kills fresh caller processes after intent commit and after native
scheduler acceptance. The acceptance fault is checked before any `accepted`,
`reconciled` or `terminal` dispatch observation is committed. A new caller records
the same native job identity without a second launch RPC. Output-registration replay
and competing completion calls run inside one workload allocation, preserving the
dispatch owner and fencing token granted by `start_work`. The accepted worker
waits on a database barrier so it cannot record acceptance before the killed
submitter's missing observation is checked. A real application failure through its
one configured retry must record exactly two failed attempts and `FAILED`/`integration`, releases its lease and retains its
unknown monetary reservation. A synthetic over-budget execution must refuse before
both the dispatch marker and workload RPC. The gate also requires the exact refused
job to return native `NOT_FOUND`; a lookup outage does not establish absence. The
accepted-job case must record the recovered attachment before releasing its worker
to complete the stage.

Typed `atlas_recovery` rows contain the manifest identity, bounds, permits, provider
terminal observations, CPU attempt observations, image-build provenance and gate
assertions. Live PostgreSQL/control root attempts are sampled before the report;
their unfinished lifetimes remain explicitly partial. Native output-registration and completion receipts remain in
`atlas_ledger`. The control root exports `recovery-gate.json` to `IRIS_OUTPUT_DIR`;
its assertions are derived from read-only SQL. The PostgreSQL root reserves its final
minute for a consistent `pg_dump` with per-table counts and SHA-256 in its output
archive. Normal shutdown and exceptions after schema initialization attempt this
export. A killed server or expired export deadline cannot promise a completed dump.

Two gates remain explicitly `unpassed`: the interval between committing a dispatch
marker and sending the RPC needs a durable Iris submission-idempotency contract;
whole-control-root restart recovery is outside the fresh-caller scenarios.
`scenario_outcome=passed` means every required R1 scenario assertion passed.
`overall_passed` remains false while either gate is unpassed, even when the control
job exits successfully. Partial success does not authorize a live Atlas writer or
reader cutover.

## Local evidence

Real PostgreSQL tests cover fencing, reservations, role isolation, concurrent
completion, killed caller recovery and consistent dump/restore. Their scheduler
boundary is a file-backed substitute and is not real Iris acceptance evidence.

```bash
uv run --no-sync pytest \
  experiments/post_training/task_curation/tests/test_atlas_recovery.py \
  experiments/post_training/task_curation/tests/test_atlas_recovery_processes.py -m docker -q
uv run --no-sync pytest \
  experiments/post_training/task_curation/tests/test_atlas_recovery.py \
  experiments/post_training/task_curation/tests/test_atlas_recovery_metering.py \
  experiments/post_training/task_curation/tests/test_atlas_recovery_tls.py -q
```
