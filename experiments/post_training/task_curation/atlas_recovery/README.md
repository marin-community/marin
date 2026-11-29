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

- `/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-pg-r3`: 2 CPU, 4 GiB RAM.
- `/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-control-r3`: 2 CPU, 4 GiB RAM.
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

The fresh runtime-build root is
`/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-runtime-build-r4`. It uses 1 CPU, 2 GiB RAM,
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

The version-4 build spec and producer receipt pin the fresh image context and all
prior allocations. The version-6 recovery manifest separately records the harness
code and workspace, the image producer, package-context equivalence and complete
allocation for the new image root and both publisher children. Preparation compares
every runtime-context file, normalizing only the exact `atlas.code_revision` Dockerfile
label. Changed package, lockfile, recipe or configuration bytes require a new image.
Submission repeats this comparison before any RPC. The original receipt is cited;
it is never copied or assigned the consumer's code identity.

Roots and workload commands use `/opt/atlas/.venv/bin/python` explicitly. Iris runs
its native wrapper through `bash -lc`, which resets PATH and checks `/app/.venv`.
The image's interpreter lives at `/opt/atlas/.venv`; relying on `python` on PATH
caused both original recovery roots to exit 127 before the harness started.

Iris's Kubernetes runtime supplies named port `0` for assignment at runtime.
PostgreSQL requires a positive port, so the server uses the maintained
`find_free_port` helper when Iris supplies zero and retains a positive assigned
port. The server, Unix socket client and registered endpoint all use that resolved
port. Control waits for PostgreSQL's registered endpoint before connecting with its
isolated role and pinned TLS certificate. A PostgreSQL startup failure therefore
leaves control waiting for an endpoint that was never registered.

`postgres-startup.log` is copied into the native output directory after `initdb`
and after server readiness, including failed startup. Copies stop before any
credential-bearing role SQL runs; later server logs are not exported through this
diagnostic. A temporary-directory cleanup therefore preserves the startup cause.

The coordinator raised the cumulative cap to 6.29 CPU-hours because the runtime
package files `finestore/rl/{curation,status_taxonomy}.py` and `uv.lock` changed after
the previous image was built. Those changes require a fresh image; recovery cases
and retries retain their approved bounds. Before image submission, accounting
reserves its maximum allocation plus the full recovery run:

| Allocation | CPU-ms | Evidence |
| --- | ---: | --- |
| Original runtime-build failure | 418,954 | Conservative native job-window bound; metering unavailable |
| Failed R2 runtime build | 1,410,541 | Complete root and build-child attempt lifetimes |
| Successful R3 runtime build | 458,493 | Complete root, build and push attempt lifetimes |
| Original recovery roots | 173,692 | Conservative native job-window bounds, retaining all three attempts |
| Failed recovery R2 | 541,028 | Complete PostgreSQL/control attempt lifetimes, including the configured retry |
| Fresh runtime build R4 | 7,020,000 | Full root and publisher reservation |
| Recovery run R3 | 12,600,000 | Full root and workload reservation |
| Maximum total | 22,622,708 | 6.284086 CPU-hours, below the 6.29 cap |

Recovery preparation requires the exact three new image jobs to have succeeded and
captures their complete native allocation. It replaces the new build reservation
with that allocation. The publication receipt's partial root observation stays
unchanged; the complete observation must preserve its attempt UID, start time and
resource identity. Typed scratch rows retain both observations and reject missing
attempts, foreign subjects or totals below the complete allocation.

The original recovery attempts have 64,390 CPU-ms of observed allocation, recorded
separately from their conservative window bounds. The failed R2 recovery contributes
its complete 541,028 CPU-ms of attempt allocation; its 608,692 CPU-ms window bound
remains diagnostic evidence. The completed R3 allocation
replaces its obsolete future-build reservation. Typed scratch tables preserve all
attempt identities, timestamps, bounds and package-context digests. Database checks
reject missing historical rows or undercharged totals. Unknown monetary usage is
never settled to zero; provider prices are never invented. The budget-refusal
fixture uses labelled synthetic cost units, separate from this CPU accounting.

## Prepare and submit

Use a clean, landed harness worktree. Keep preparation outputs outside the checkout
and supply credentials through the maintained secret store. Prepare a fresh image
build plan, then send its spec, exact root name, context digest, history, bounds and
validation evidence for independent audit and coordinator exact-job approval:

```bash
uv run --no-sync python -m experiments.post_training.task_curation.atlas_recovery.launcher \
  prepare-build --repository "$PWD" --output /tmp/atlas-runtime-r4-build
```

After approval, submit the approved plan before its deadline:

```bash
uv run --no-sync python -m experiments.post_training.task_curation.atlas_recovery.launcher \
  submit-build --repository "$PWD" \
  --build-plan /tmp/atlas-runtime-r4-build/build-plan.json \
  --output /tmp/atlas-runtime-r4-launch
```

The exact-job approval names the outer root and permits its two maintained children,
`taskforge-image-build-<run_id>` and `taskforge-image-push-<run_id>`, with the bounds
above. Their generated suffix inherits that approved root identity. The build receipt
records their actual names. After all
three image jobs succeed, `prepare-gate` reads that receipt, checks package
equivalence, seals the current workspace and captures complete native accounting.
It creates no job.

```bash
uv run --no-sync python -m experiments.post_training.task_curation.atlas_recovery.launcher \
  prepare-gate --repository "$PWD" \
  --build-plan /tmp/atlas-runtime-r4-build/build-plan.json \
  --output /tmp/atlas-recovery-manifest-ref.json
```

Send the manifest, landed consumer commit, producer receipt, equivalence evidence,
runtime image digest, native accounting and exact new root/child names for independent
audit. Obtain the coordinator's exact-job sign-off before submission. The prepared
manifest has a fresh absolute deadline of 45 minutes. Expiry or changed inputs require
new preparation and approval; failed job identities remain reserved by ERROR policy.

```bash
uv run --no-sync python -m experiments.post_training.task_curation.atlas_recovery.launcher \
  submit-gate --repository "$PWD" \
  --build-plan /tmp/atlas-runtime-r4-build/build-plan.json \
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

Build the local validation image from a clean source checkpoint. Use fresh output
paths; the context generator refuses existing paths or a dirty checkout. The pinned
Kaniko invocation retains the `/uv/cache` mount that exposed the earlier image-stage
collision. These commands build only a local test image and submit no Iris jobs:

```bash
uv run --no-sync python -m experiments.post_training.task_curation.atlas_recovery.runtime_image \
  --repository "$PWD" --directory /tmp/atlas-r4-context --archive /tmp/atlas-r4-context.tar.gz
mkdir /tmp/atlas-r4-kaniko-cache /tmp/atlas-r4-kaniko-output
docker run --rm --platform linux/amd64 --cpus 2 --memory 4g --pids-limit 512 \
  --mount type=bind,source=/tmp/atlas-r4-context,target=/context,readonly \
  --mount type=bind,source=/tmp/atlas-r4-kaniko-cache,target=/uv/cache \
  --mount type=bind,source=/tmp/atlas-r4-kaniko-output,target=/output \
  ghcr.io/osscontainertools/kaniko@sha256:5403600dff8ed44de5d643b07e4962dfed1078d188dcc52f8719f79ae6a4d482 \
  --context=dir:///context --dockerfile=/context/Dockerfile --pre-cleanup \
  --destination=atlas-recovery-r4-validation:frozen --no-push \
  --tar-path=/output/runtime.tar --custom-platform=linux/amd64
docker load --input /tmp/atlas-r4-kaniko-output/runtime.tar
```

The native-wrapper startup regression requires the locally validated fresh image tagged
`atlas-recovery-r4-validation:frozen`. It executes the unmodified K8s script assembled
from `bootstrap_request` and `build_runtime_entrypoint`, including the Bash prelude,
inside that image with `bash -lc`. Both role commands must read and validate a fixture
manifest, then refuse the missing native Iris identity. This proves interpreter,
imports and manifest startup; it does not claim full role execution or Iris acceptance.
Local storage uses a loopback fixture and fixture credentials only.

```bash
uv run --no-sync pytest \
  experiments/post_training/task_curation/tests/test_atlas_recovery_native_startup.py \
  -n 0 -m 'docker and manual' -q
```

The PostgreSQL runtime tests also exercise Iris's named-port-zero contract,
an assigned positive port, a port collision and `initdb` failure. A real control-role
connection bootstraps the scratch schema and verifies the shared connection helper,
TLS, password authentication and the frozen manifest check at the resolved port.
These tests use the local image and fixture credentials. Native Iris endpoint
registration and discovery remain part of the real-Iris acceptance run.

```bash
uv run --no-sync pytest \
  experiments/post_training/task_curation/tests/test_atlas_recovery_postgres_startup.py \
  -n 0 -m 'docker and manual' -q
```
