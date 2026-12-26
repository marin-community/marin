# Daytona operations for agentic RL

Use this runbook when task attempts fail during sandbox setup, snapshot quota
prevents a launch, or completed attempts leave provider capacity occupied. Iris
job operations remain in [Iris OPS](../../lib/iris/OPS.md).

## Credentials and account selection

Agentic RL uses the dedicated `DAYTONA_RL_API_KEY`. A generic Daytona key can
authenticate successfully against the wrong account. Do not substitute it for
the RL key. Resolve the credential through the launcher's supported secret
indirection and verify that the coordinator and rollout workers receive it.

For checkpoint presets that select Daytona, evaluation uses the Daytona **eval**
account for declarative image builds. Training and evaluation use the preset's
same backend order. The evaluation settings override the credential and image
build mode for Daytona.
A `DaytonaValidationError` about declarative builds identifies an account or
build permission failure.

Save the keys in the submitter's
[job secrets directory](../../docs/tutorials/installation.md#credentials-for-iris-jobs).
Name the training key file `DAYTONA_RL_API_KEY` and the validation key file `DAYTONA_EVAL_API_KEY`.

Under `environment.task_sessions.daytona`, set `api_key_env: DAYTONA_RL_API_KEY`.
Under `environment.task_sessions.evaluation_backend_options.daytona`, set
`api_key_env: DAYTONA_EVAL_API_KEY` and `image_build: declarative`.
The coordinator and worker get credential names from the configured Shellbox
deployments. These paths are relative to `skyrl` in the generated launch config.
To check whether the credential exists, use `bool(get_secret(name))` from `rigging.secrets`.
Run the provider preflight to verify account access.
The standalone evaluation launcher has a separate credential-resolution path;
see [evaluation credentials](../../experiments/evaluation/README.md).

For an Iris job that expects the RL credential under `DAYTONA_API_KEY`,
pass `--secret DAYTONA_API_KEY secret:DAYTONA_RL_API_KEY`.

Report presence and successful access only; never print key values. Do not copy
private secret files into launch records or source control. The legacy
OpenThoughts-Agent Jupiter launcher also uses `DC_AGENT_SECRET_ENV` to identify
its private secrets file. That is a launcher-specific setting, not an Iris
requirement. See the source Jupiter runbook below for that workflow.

## Purge idle sandboxes

`shellbox-daytona-stale` lists every sandbox page in the selected accounts.
It uses the freshest valid activity or update timestamp. Sandboxes without a
timezone-aware timestamp are skipped. Sandboxes in `destroying` or `destroyed`
are also skipped. Other states use the same idle threshold, which defaults to
60 minutes. Cleanup is account-wide and includes sandboxes created outside
Shellbox. The command does not change snapshots.

Use named credential files for the accounts you intend to inspect:

```bash
uv run --project lib/shellbox --frozen --extra daytona shellbox-daytona-stale \
  --all --dry-run --threshold 60

uv run --project lib/shellbox --frozen --extra daytona shellbox-daytona-stale \
  --all --delete --threshold 60 --ledger /tmp/daytona-stale-deletions.jsonl
```

`--all` reads `DAYTONA_EVAL_API_KEY`, `DAYTONA_RL_API_KEY` and
`DAYTONA_DATA_API_KEY`. Use `--api-key-env DAYTONA_RL_API_KEY` to select one account.
Deletion rechecks activity by exact ID, then waits for provider confirmation.
Requests are sequential with a one-second pause between sandboxes per account.
The ledger appends and flushes candidate requests and outcomes, including
skips on recheck and errors. Errors produce a nonzero exit status; the
remaining IDs and accounts still run.
Activity can change between the final check and deletion; use the command
when that brief race is acceptable for the selected workload. The idle rule
uses provider timestamps. Whether Daytona updates activity timestamps while
long, silent commands run has not been verified. Until that behavior is
confirmed, set `--threshold` above the longest command timeout for those
workloads.

## Pi HTTP idle timeout

Pi's HTTP idle timeout is separate from Harbor task and agent deadlines and
provider execution deadlines. For a prepared policy that already selects Pi,
pass the optional `http_idle_timeout` agent kwarg in seconds:

```bash
uv run --isolated --project vendor/harbor --frozen --extra runtime \
  harbor run --config prepared-policy.yaml \
  --agent-kwarg http_idle_timeout=360
```

Harbor writes Pi's existing `httpIdleTimeoutMs` setting in milliseconds and
preserves other settings, including compaction. Omit the kwarg to keep the
image's setting; the pinned Pi 0.87.0 defaults to five minutes. This override
does not extend Harbor or provider execution deadlines.

## Snapshot preflight and reclamation

Shellbox identifies snapshots for all launchers. One snapshot
covers one image source (a registry image, or a Docker build context with its
Dockerfile contents) and one CPU, memory, disk and GPU request. Memory and disk
round up to whole GiB. The name is `shellbox-` plus the first 40 hex characters
of `sha256(image_source_key(source) + json(resources))`, so a changed image
reference, build context or resource request selects a different snapshot. A
moved registry tag keeps its snapshot name. Harbor passes its task
image and resource values to Shellbox and does not name, round or build
snapshots itself.

Use `shellbox-daytona-snapshots` from a checkout instead of ad-hoc SDK scripts.
Pass the account's named credential using `--api-key-env`.

```bash
# RL account used by training.
uv run --project lib/shellbox --frozen --extra daytona shellbox-daytona-snapshots \
  --api-key-env DAYTONA_RL_API_KEY inventory
```

Pass `--api-key-env DAYTONA_EVAL_API_KEY` to inventory or purge the eval account
used for validation builds.

Read the account's current quota and inventory before submission. Snapshot quota
and live sandbox capacity are separate limits. A successful GPU allocation proves
neither is available.

`shellbox-daytona-usage` reads every page of the sandbox inventory and reports
headroom per region. It does not call the organization-usage endpoint, which
rejects API keys with 401. The quota presets are the `ACCOUNT_LIMITS` mapping in
`lib/shellbox/src/shellbox/backends/daytona/usage_cli.py` — the single source of
record. They hold the account owner's limits (2026-11-19) for the `us` region,
the one Daytona region Marin launches in (`DAYTONA_TARGET`); add further regions
to that mapping when the owner supplies their rows.

```bash
uv run --project lib/shellbox --frozen --extra daytona shellbox-daytona-usage \
  --api-key-env DAYTONA_RL_API_KEY --cpu 2 --memory-gib 8 --disk-gib 8 --json

uv run --project lib/shellbox --frozen --extra daytona shellbox-daytona-usage \
  --all --cpu 4 --memory-gib 8 --disk-gib 10 --headroom 0.2 --json
```

`--all` uses the dedicated keys: eval = `DAYTONA_EVAL_API_KEY`,
rl = `DAYTONA_RL_API_KEY`, data = `DAYTONA_DATA_API_KEY`. Missing keys produce
explicit skipped-account entries. A single standard key selects its quota
preset. For a different credential name, specify the account's limits, for example
`--api-key-env DAYTONA_API_KEY --limits eval`. Check that the file holds the key for that account. The ambient `DAYTONA_API_KEY` never selects an
account by itself.

Daytona enforces quota per region (and per sandbox class) with no organization
total, so the command groups inventory usage by each sandbox's `target` and
compares it only with that region's recorded limits; it never sums across
regions. Each preset also caps one sandbox at 4 vCPU, 8 GiB RAM and 10 GiB
disk. The report converts decimal GB quotas to GiB to match inventory
allocations, and `--memory-gib` and `--disk-gib` take whole GiB. The command
does not fetch live quotas.

The report counts every state. Compute is charged for `creating`, `restoring`,
`started`, `starting`, `stopping`, `pending_build`, `building_snapshot`,
`unknown`, `pulling_snapshot`, `forking`, `pausing` and `resuming`.
`resizing` and `snapshotting` also charge compute when their desired state is
`started`. Disk is charged for every compute state plus `stopped`, `paused`,
`archiving`, `resizing` and `snapshotting`, regardless of desired state.
`destroyed`, `destroying`, `error`, `build_failed` and `archived` consume
nothing. These rules follow the provider's
[compute](https://github.com/daytonaio/daytona/blob/b5a5d9e/apps/api/src/organization/constants/sandbox-states-consuming-compute.constant.ts)
and [disk](https://github.com/daytonaio/daytona/blob/b5a5d9e/apps/api/src/organization/constants/sandbox-states-consuming-disk.constant.ts)
quota state definitions. Unrecognized API states and missing desired states for
conditional compute fail the reading. For each resource, `remaining` is `max(0, quota - used)`,
and `available` is `max(0, quota * (1 - headroom) - used)`. The default
`--headroom 0.2` reserves 20% of each region's quota. Each region's
`max_concurrency.limit` is the minimum of `floor(available / per_sandbox_request)`
across CPU, RAM and disk. A profile above any per-sandbox maximum gets a zero
limit.

JSON includes `organization_id`, `observed_at`, `usage_source`, `quota_source`,
`headroom_fraction`, `per_sandbox`, account-wide `sandboxes` (`total`,
`started`, `by_state`), and `regions`. Each `regions` entry is keyed by region
and carries that region's `limits`, `resources`, and `sandboxes` (`total`,
`compute_charged`, `disk_charged`). A supplied profile adds `max_concurrency`
per region (`profile`, `by_resource`, `exceeds_per_sandbox_maximum`, `limit`).
Resource fields are `quota`, `used`, `remaining` and `available`.
An empty inventory reports zero usage and a null organization ID, without
querying snapshots or volumes. Duplicate IDs, mixed organizations, regions
without recorded limits, or missing active allocations fail the reading instead
of reporting free capacity.

Inventory estimates capacity at read time. It reserves no capacity. Re-read it
before and during submissions, include the entire simultaneous batch, and
back off when it does not fit. Keep lane admission locks and pending-create
reservations: this read-only command does not coordinate concurrent submitters
or enforce creation-rate limits. Snapshot quota is separate.

1. Inventory snapshots in the intended account, including every result page:

   ```bash
   uv run --project lib/shellbox --frozen --extra daytona shellbox-daytona-snapshots \
     --api-key-env DAYTONA_RL_API_KEY inventory --json
   ```

   The command paginates through the inventory and reports state, organization
   ownership, resources, last use and whether each snapshot is stale, fresh,
   unclassified or provider-owned (`general`). `general=true` snapshots are
   outside account cleanup scope. Never substitute another account's key to
   overcome a quota limit.
2. Determine the snapshots required by the dataset and pinned backend. Count
   distinct environment contents, including fixtures, rather than assuming one
   snapshot per task or counting Dockerfiles alone. Emit the effective inputs
   from the job config that launches the trials:

   ```bash
   PYTHONPATH=lib/marin/src uv run --isolated --project vendor/harbor --frozen \
     --extra runtime python lib/marin/src/marin/evaluation/harbor/trial_driver.py \
     snapshot-specs experiments/evaluation/configs/harbor/ot-tblite.yaml \
     > /tmp/required-snapshots.json
   ```

   `snapshot-specs` applies the job's `environment.override_*` values and resource
   enforcement policy as a trial does, resolves each dataset task, and emits the
   Shellbox spec JSON. Do not hand-write task-level CPU or memory values: the
   snapshot name follows the effective request. For example, `ot-tblite` launches
   at 2 CPU, 8192 MB memory and 8192 MB storage regardless of task-level values.
   For SkyRL, use the selected TaskRolloutSpecs and the deployment's
   `environment.task_sessions.task_spec` bindings to determine the effective
   image and resource requests. Use `--specs -` on the next commands to read stdin.
   When the launch overrides the dataset through a runtime overlay file, pass it
   as a second argument (`snapshot-specs <policy> <overlay>`); otherwise the
   stable policy's own task set is emitted.

   `plan` reports each required name as `missing` or its current state:

   ```bash
   uv run --project lib/shellbox --frozen --extra daytona shellbox-daytona-snapshots \
     --api-key-env DAYTONA_RL_API_KEY plan \
     --specs /tmp/required-snapshots.json
   ```

   Creating missing snapshots is the preflight itself. Run `ensure` in the account
   that launches the trials:

   ```bash
   uv run --project lib/shellbox --frozen --extra daytona shellbox-daytona-snapshots \
     --api-key-env DAYTONA_RL_API_KEY ensure \
     --specs /tmp/required-snapshots.json
   ```

   `ensure` waits for every snapshot to become active. The RL account rejects
   declarative image builds, so a Dockerfile-only task must be prepared as a
   digest-pinned registry image before preflight. The worked example above does
   not clear this bar as-is: `ot-tblite` resolves only Dockerfile-based tasks
   (every emitted spec names a `dockerfile`, not an image), so running `ensure`
   with that output in the RL account fails with the declarative-build
   rejection. Prebuild those environments, publish them as registry images, and
   repin the task configs to the digest-pinned references before relying on
   `ensure` in the RL account; a dataset whose tasks already use registry
   images needs no extra step. Do not create trial snapshots in the eval
   account. If validation creates declarative snapshots there, purge that
   account with the same commands and `--api-key-env DAYTONA_EVAL_API_KEY`.
3. On every snapshot check, classify a snapshot as stale when its last use was
   more than one hour ago (`now_utc - last_used_utc > 3600 seconds`). Use actual
   last-use evidence, not creation time, snapshot state, or an unfamiliar name.
   Exactly one hour does not exceed the threshold. If last-use evidence is
   missing or ambiguous, report that snapshot as unclassified; do not invent a
   timestamp or silently treat it as fresh. The command uses the provider's
   timezone-aware `last_used_at` value and compares it in UTC.
4. Purge **all stale snapshots** in the authorized account on every check,
   whether or not quota is exhausted. Do not stop after freeing the slots needed
   for the next launch:

   ```bash
   # Preview exact targets first.
   uv run --project lib/shellbox --frozen --extra daytona shellbox-daytona-snapshots \
     --api-key-env DAYTONA_RL_API_KEY purge
   # Delete them. Every target is revalidated immediately before deletion.
   uv run --project lib/shellbox --frozen --extra daytona shellbox-daytona-snapshots \
     --api-key-env DAYTONA_RL_API_KEY purge --apply
   ```

   `purge` enumerates the account's sandboxes before deleting anything, keeps every
   stale snapshot that a sandbox still references (`kept <name> (referenced by a
   sandbox)`), and aborts without deleting when sandbox references cannot be
   enumerated. It re-reads each remaining target's last use so a snapshot used
   since the inventory is also kept. Provider deletion is asynchronous: `removal
   pending <name>` means the delete was accepted but a follow-up inventory still
   observes it. Do not repeat the deletion merely because removal is asynchronous.
5. Re-inventory after cleanup. Report remaining stale targets and deletion
   failures rather than claiming cleanup succeeded. Recheck quota, create any
   required snapshots that are now missing with `ensure`, and verify their active
   state before launching trials. A reference in a future launch configuration
   alone does not exempt an unused snapshot from the one-hour purge rule.

`--min-idle-seconds` changes the idle threshold for a deliberate one-off check;
the default is 3600 and matches the policy. The same operations are available as
Python entrypoints from `shellbox.backends.daytona.snapshot` (`list_snapshots`,
`classify_snapshot`, `purge_stale_snapshots`, `snapshot_name`) when a launcher
must embed them.

Existing authorization to remove stale snapshots need not be requested again.
The default one-hour rule and full stale-set purge were explicitly supplied by
the operator on 2026-10-07. They apply within the authorized account; they do not
grant access to other accounts or authorize deleting unclassified snapshots.
Report what was removed and whether rebuilding is possible; deletion is not a
recoverable local-cache operation.

Do not assume launcher cleanup enforces this rule. MarinSkyRL campaign revision
`f8d6cf25235c20cb8365069c7561026100231ca7`, in
[`cloud/iris/iris_backend.py`](https://github.com/marin-community/MarinSkyRL/blob/f8d6cf25235c20cb8365069c7561026100231ca7/cloud/iris/iris_backend.py),
uses a two-hour cutoff, selects only names starting with `harbor__`, falls back
to creation time for never-used snapshots, and skips cleanup when the optional
Daytona SDK is unavailable. That implementation does not satisfy the newer
one-hour, all-stale-account-snapshots policy. Run the account-wide check above
with an installed SDK until the selected launcher implements the current rule.

Use the pinned provider SDK through these Shellbox entrypoints for remote
snapshot operations. Harbor's `cache clean` command cleans local Docker images
and the local Harbor cache; it is not a Daytona snapshot-quota remedy.

Quota exhaustion can fail every trial before scoring. Inspect an actual trial
exception and preserve it separately from model errors. After any backend or
snapshot change, run the campaign's end-to-end smoke before scaling collection.

## Sandbox lifecycle and idle cleanup

Shellbox creates each sandbox with a 15-minute auto-stop and deletion on stop,
and an open machine renews the sandbox's activity every five minutes. Daytona
does not count a running command as activity. A sandbox stops only when its
owning process stops renewing it, and Daytona then deletes it. Many stopped
`shellbox-` sandboxes that each lived 15 to 20 minutes mean the renewal is
missing. Long commands then fail mid-trial with `failed to resolve container IP
... Is the Sandbox started?`. A provider failure on a sandbox that is no longer
started surfaces as `MachineTerminated`. So does a timed-out command that Shellbox
cannot stop or clean up, because Shellbox then closes the machine. A lost
provider connection, or a 502, 503 or 504 from Daytona's proxy for a started
sandbox, surfaces as `ConnectionError`. A sandbox whose disk is too full to
start a command surfaces as `MachineDiskFull`. Curated evaluations record these
errors as retryable infrastructure.

Hard termination can orphan in-flight sandboxes. Reap only sandboxes proven idle
and covered by cleanup authority. Correlate provider IDs/labels with the owning
trial and job; a quiet agent can still be waiting for model inference or tool
execution. Check queued consumers before applying an idle-reap policy.

Cancellation during sandbox creation can leave a live provider sandbox even
when Harbor never receives its handle. In one incident, a sandbox remained
`STARTED` after an `EnvironmentStartTimeoutError`, consuming capacity until
reaping. [Harbor PR #109](https://github.com/marin-community/harbor/pull/109)
added a bounded, instance-label-scoped orphan sweep on
that cancellation path. Check the installed revision rather than assuming that
finalized trials imply successful teardown. See [the incident and fix](https://marina.oa.dev/echo/wiki/320).

Delete only sandboxes that your own run created. Use the exact sandbox IDs from
your own logs. Do not select sandboxes by name pattern, label, state, age or an
account-wide list. Do not convert a local time window to UTC by hand. If you
cannot get the IDs from your own logs, do not delete. Report the candidates.

Sandbox-not-found errors during queued work can indicate an overly aggressive
idle-reap policy. Uniform setup failures point toward image, dependency, account,
or capacity problems; identify the concrete exception before assigning a cause.

## Evidence and progress

SkyRL writes agentic training attempt receipts under `task-health/` in the run
export. These record setup and verifier outcomes and bounded diagnostics. The
standalone Harbor evaluator and older runs store trial artifacts under `trace_jobs/`.

Inspect actual rewards, verifier results, stop reasons, and exceptions. All-zero
rewards from the first step can reflect sandbox, data, verifier, or weight-sync
failure. Very short or empty attempts suggest a broken request path or agent
loop. Incoherent output following weight synchronization requires correlation
with reload logs and importance-ratio metrics before concluding learning failed.

Fresh inference heartbeats, trace counts, and a running controller job can
coexist with a stalled trainer. Require advancing trainer phases/steps and
durable artifacts for training progress. Report dispatched, completed, scored,
correct, retained, and accepted-for-training counts separately.

Measure sandbox demand across all concurrent workers and replicas. SkyRL divides
`trajectory_runner.max_concurrent_training_machine_tasks` among its rollout
workers. Compare demand with model-serving capacity (`max_num_seqs` times
inference-engine count), then inspect scheduler queues, KV-cache use, and request flow. Before
attributing under-feeding to Daytona, check coordinator CPU/GIL pressure and
staleness throttling.

Separate environment setup, agent setup, agent execution, and verifier timing.
Use bounded-sample medians/tails and state the sampling window. Per-request model
API timing isolates inference within agent execution; the remainder includes
tool work. Startup provisioning bursts do not establish steady-state churn.

Aggregate large trial sets near the running workload and transfer bounded
summaries. Compare timezone-aware timestamps in UTC. Resolved configurations,
logs, and trial metadata can contain capability JWTs inside model ingress URLs;
redact those as well as named API keys before publication.

## Making a dataset Daytona-safe

A dataset is Daytona-safe when it runs on the RL org as configured: its tasks
require at most `DAYTONA_SAFE_SNAPSHOT_LIMIT` (ten) unique environments, and no
task's declared execution requirements are refused by
`shellbox.machine.check_execution_requirements` with the Daytona capability set
(`{shell, filesystem, python, process, network, git_repository}`; no Docker-in-
Docker, no privileged mode, no host mounts). The count and the verdict come from
the tasks' own specs. Never substitute a shared image for an environment a task
specifies: the spec is part of the data.

Only these options are faithful. Each ends with a new dataset version and a
re-measurement; none changes a task's own instruction, files or grader.

1. **Lower onto a few fixed digest-pinned bases.** Keep the archived recipe's
   `RUN` and `COPY` behavior by emitting a TaskCompendium spec whose resources
   carry the copied files and whose `environment_requirements.setup_commands`
   stage them, as `experiments/post_training/task_curation/calibforge_rebuild.py`
   does. Pin every base by digest; a floating tag fails spec validation. A step
   the lowering cannot express (a multi-stage build, a user creation, an
   unsupported interpreter) defers the task instead of approximating it.
2. **Normalize the machine shape.** Identity includes the machine resources, so
   declare one shape (for example 2 CPU / 4096 MB / 10240 MB) for task and
   verifier machines. Differing shapes multiply snapshot names without changing
   the environment.
3. **Keep the archive's environment in the converted task.** A converted task
   runs in the environment its archive specifies:
   `environment_fidelity.environment_unused` rejects a spec that replaces the
   archive's recipe with another image, and a replayed recipe must lower onto the
   digest-pinned base with the archive's steps, working directory and variables.
   A conversion that changes the environment is a rewrite, so it ships as a new
   dataset version whose declaration records the basis.
4. **Build the archived environment as the task image.** When lowering cannot
   express the recipe and the image is available to the RL org, build it, pin the
   resulting digest, and count each distinct image as one identity.

Build the machine requests using the execution path and pass them to a
Daytona-only Shellbox context for admission. Use the same image staging helper
as the factory so inline Docker contexts produce the same snapshot names.

```python
from dataclasses import replace

from shellbox.backends.daytona.snapshot import snapshot_request_for_spec
from shellbox.image import stage_image
from shellbox.machine import UnsupportedMachineSpec

names = set()
refused = 0
for request in requests:
    try:
        context.check(request)
        with stage_image(request.source) as source:
            names.add(snapshot_request_for_spec(replace(request, source=source)).name)
    except UnsupportedMachineSpec:
        refused += 1
```

Record the number of names and refusals, the ten-snapshot
threshold and the basis on the source; the verdict
(`finestore.rl.curation.daytona_verdict`) is derived from them. Nothing in this
procedure creates or deletes a snapshot; cleanup stays with the operator
procedure above.

Publish the converted cohort to the `open-athena` Hugging Face org as a **private**
repository (`experiments/post_training/task_curation/calibforge_publish.py`), with a
card that states it is private pending release, and read the upload back through the
same login to compare hashes. Keep the Atlas entry pinned to that repository and
revision.

## Rehost an unreachable task image

A cohort whose image answers an anonymous pull with HTTP 401 admits but never
starts. Rehost the image into a private `cr.hf.co/open-athena` container
repository, which the Daytona account can pull, and repin the cohort at a
revision that differs only in the image string.

1. Take the cohort's own frozen build context from the campaign's
   `native-image-build-census-v1` stage: one archive per distinct context at
   `contexts/<context_sha256>.tar.gz`, mapped per task in
   `task-image-context-map.jsonl` and hashed per context in
   `image-build-plan.json`. A sealed build record repeats the same
   `context_sha256` and `original_Dockerfile_sha256`.
2. Build it in-region on `cw-us-east-02a` with a pinned Kaniko executor. Pods
   have no Docker daemon and reject the `DOCKER_ACCESS` profile, and `gcr.io`
   does not resolve there, so pin a GHCR-published executor. Without write
   access to the destination, build with `--no-push --tar-path=<archive>
   --destination=<owner>/<name>:<tag>`: `--no-push` skips the push, and the
   executor still requires a destination to name the image the archive carries.
   Keep the archive and its receipt under the campaign root.
3. Create the destination repository as private before pushing with
   `POST https://huggingface.co/api/containers/<owner>/<name>` and
   `{"private": true}`. A push does not create the repository: a push to a name
   that does not exist fails with `name unknown`. The token needs container
   repository write permission; a token that can only read answers the create
   request with 403.
4. Push with `skopeo copy --preserve-digests --digestfile=<digest-file>
   --authfile=<auth-file> docker-archive:<archive>
   docker://cr.hf.co/<owner>/<name>:<tag>`. The job's resolver answers only
   names on its egress allowlist: `cr.hf.co` resolves, but the
   `uploader.cr.hf.co` host that blob writes use does not, so pass
   `--egress-allow uploader.cr.hf.co` on the push job. A private repository
   answers an unauthenticated manifest request with 401, so read the digest back
   with the same credential (`--digestfile`, or `skopeo inspect --authfile`),
   and confirm `GET /api/containers/<owner>/<name>` reports `private: true`.
5. Republish the cohort at a new revision whose rows differ only in the image
   string, recompute each row's `task_sha256`, read the release back through the
   importer's own validation, and pin the new revision in the declaration with
   the rebuild's provenance.

Only a consumer with the `cr.hf.co` registry credential can pull the private
destination. The Daytona training account has it; an Iris worker sandbox pulls
without a registry credential. An image an Iris worker must run belongs in the
public package instead; the [image guide](../../experiments/post_training/task_curation/images/README.md)
states which repository each image uses.

A rebuild yields a different manifest digest than its source, so record the
archive, context and Dockerfile hashes beside the pinned digest.

## Source provenance

Transferred from MarinSkyRL revision
`544d5d6f14116a06bde0209352585903133bd618`:

- [CoreWeave operations](https://github.com/marin-community/MarinSkyRL/blob/544d5d6f14116a06bde0209352585903133bd618/.agents/ops/coreweave.md):
  provider preflight, idle-only authorized cleanup, trial artifacts, and secrets.
- [Jupiter operations](https://github.com/marin-community/MarinSkyRL/blob/544d5d6f14116a06bde0209352585903133bd618/.agents/ops/jupiter/README.md):
  dedicated RL credentials and legacy environment-variable mapping.
- [RL diagnostics](https://github.com/marin-community/MarinSkyRL/blob/544d5d6f14116a06bde0209352585903133bd618/.agents/ops/rl-diagnostics.md):
  agentic failure interpretation, progress, concurrency, and timing semantics.

The snapshot-reclamation checklist incorporates the operator's 2026-10-07
instruction to purge every snapshot unused for more than one hour on every
check. This threshold was supplied separately from the source runbooks. The
cancellation incident is additional operational evidence, not cross-account
cleanup authority.
