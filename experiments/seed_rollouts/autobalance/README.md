# Autobalancing the #155 teacher fleet

Three layers of automatic load balancing for the seed-task teacher fleet. Each layer is useful alone;
they ship in this order. The libraries live in `lib/marin` so a rollout lane adopts them without a
per-teacher change:

| layer | library | what it does |
| --- | --- | --- |
| 1 | `marin.inference.routing`, `marin.inference.worker.KvCacheGate` | resolve an alias to its least-outstanding live registration; a brokered worker stops pulling while its KV cache is nearly full |
| 2 | `marin.rollouts.shard_queue.TeacherQueue` | one leased shared queue per teacher, claimed atomically by runners in any region |
| 3 | `marin.rollouts.replica_scaling`, this directory | decide and apply replica add/retire from queueing telemetry plus unclaimed work |

## Queueing a teacher (layer 2)

Publish an ordered plan from a manifest whose exclusion proof already passed, then let every runner for
that teacher claim from it instead of reading a per-stream deal:

```python
from marin.rollouts.shard_queue import TeacherQueue

queue = TeacherQueue(queue_root, teacher)          # one queue per teacher
claim = queue.claim_next(owner=current_root)       # atomic; None when no unclaimed shard remains
if claim is None:
    return
with lease_refresh(claim.lease):                   # heartbeat while the shard runs
    rows = run_shard(claim.row)
queue.complete(claim, rollout_parquet=..., rows_written=rows, region=region)
```

A stream may hold more than one claim at a time: claim the next shard while the current one drains, start
it when in-flight falls below the stream's threshold, and refresh each claim's lease. Keep the number of
overlapping claims small so a dead runner only strands a bounded amount of work.

`claim_next` uses S3 conditional writes, so a claim is never handed to two runners, including runners in
different clusters. A runner that dies stops refreshing and its shard is taken over once the lease is
stale. The completion receipt records the owner root, region, rollout object and rows, which is the same
owner/rollout pairing `owner_check.py` already checks.

`queue_admin.py` publishes and inspects queues and proves concurrent claims:

```bash
uv run iris --cluster=marin job run --target-cluster cw-rno2a --cpu 2 --memory 8GB --disk 10g \
  --priority interactive --enable-extra-resources --no-wait --secret-behavior isolate \
  -- uv run --no-sync python -c "$(cat experiments/seed_rollouts/autobalance/queue_admin.py)" \
     publish --manifest s3://.../manifest.redeal-driver-v4.parquet \
     --teacher deepseek-v4.1-flash-1214 --queue-teacher deepseek-v4.1-flash-1214 \
     --queue-root s3://.../rollouts-20261222-autobalance --release redeal-driver-v4 \
     --rollout-root s3://.../agentic-v2/rollouts
```

`--teacher` is the manifest's label; `--queue-teacher` is the key `fleet.json` names. `--rollout-root`
names the directory of completion markers (the lane's rollout objects) so the queue counts shards finished
by runners still on their static deal, and the unclaimed count stays honest while a lane migrates.

## Scaling replicas (layer 3)

`autoscaler.py` runs in-region on `cw-us-east-02a`. It reads `telemetry_v1.vllm` from the regional
Finelog `marin-cw` view, the teacher's queue state, and the alias's live registrations, then applies
`decide_scale`. It only adds or retires whole single-instance roots it submitted itself (the
overlap-root swap), at interactive priority, and writes one JSON action record per change.

```bash
uv run iris --cluster=marin job run --target-cluster cw-us-east-02a --job-name autobalance-02a \
  --cpu 2 --memory 8GB --disk 5g --priority interactive --enable-extra-resources --no-wait \
  --secret-behavior isolate --secret-ref secret/tasks/users/me/hf \
  -- uv run --no-sync python -c "$(cat experiments/seed_rollouts/autobalance/autoscaler.py)" \
     --cluster cw-us-east-02a --serve-teacher experiments/seed_rollouts/autobalance/serve_teacher.py \
     --once --dry-run
```

`--serve-teacher` selects the serving launcher in this repository. For each region, `fleet.json`
records the teacher endpoint, telemetry model name, model config, queue key, replica bounds,
and any regional weights override.

`load_probe.py` measures the fleet on a window, so before/after figures are not single reads:

```bash
uv run ... -- uv run --no-sync python -c "$(cat experiments/seed_rollouts/autobalance/load_probe.py)" \
  --samples 12 --interval 10
```

## Feeding claimant streams

`feeder.py` runs as one Interactive CPU job per Iris cluster. Each controller uses the local
Iris task identity to launch and drain its own claimant children. An S3 lease coordinates
admission across controllers that share the DATA and EVAL accounts. Shellbox inventory supplies
the 20% reserve. Region-specific reservation records cover feeder streams that have yet to
allocate their sandboxes. During a handoff, the feeder also reserves known legacy commitments.

Agree on ownership with the #155 lead and start with read-only passes. Run this example in an
Interactive West-01a CPU job with the standard DATA and EVAL workload configuration.

```bash
python -m experiments.seed_rollouts.autobalance.feeder --cluster cw-us-west-01a \
  --route mistral-west-0830 --once --dry-run
```

For live claimants, start one Interactive controller per region with the normal claimant workload
configuration for DATA and EVAL, and omit `--once --dry-run`. Each controller manages its regional
routes. The fleet's `sandbox_accounts` order admits DATA first and then EVAL when a full stream
fits under the 20% reserve. Use `--legacy-data-slots` or `--legacy-eval-slots` to account for
manual allocations still starting during a handoff. The RNO2A controller updates the shared
Hublot sample. The feeder calculates throughput from distinct Hublot index refreshes. The fleet's
`receipt_roots` set where each controller writes its launch plans, actions,
and pass summaries. East-02a, East-08a, and RNO2A use their regional buckets. West-01a uses
East-02a storage alongside its Iris controller state. Shared leases and reservations use
`log_root/feeder/`. When adding a reservation peer, roll the existing controllers forward
before the new peer admits claims so every controller counts its reservations.
The pass reports physical Daytona inventory and reservation credits. A credit covers only charged
allocations with an exact claimant match. Untagged and starting reservations keep their full
allowance under the same 20% reserve.
Existing claimants keep their recorded allowance when a route's concurrency changes.
A route can set `fallback_min_concurrency` to use capacity left after standard-width
admissions in its region. On a low-load route the feeder can admit one smaller DATA or EVAL
claimant per pass under the same reserve. It runs one shard, and the route can have one such
claimant at a time, including during a controller handoff.
After three low-pressure passes near a learned running limit, the feeder raises that limit
by one claimant's concurrency, up to the configured target.
Each action also emits a Finelog event in `telemetry_v1.seed155_feeder_actions`.
The Daytona client exposes runner assignment after creation. Claimants write regional receipts
when Shellbox discards an offline start. The feeder deduplicates receipts, telemetry, and logs
by sandbox ID and reports discard rates per runner. Six discards in 30 minutes trigger backoff
for the affected route and account. A healthy account can supply the route while fenced
claimants finish their shards. Those claimants still count toward the route's serving
load and Daytona commitments.
Set `pi_bundle` on a route when its claimant and Daytona sandbox use different CPU
architectures. The claimant verifies the regional bundle's SHA-256 before claiming work.
For a live route canary, pass `--canary` with one `--route`. The controller reserves capacity
for one claimant and keeps the reservation current while the claimant processes one shard.

The lead maintains each teacher's ordered `backlog` in `fleet.json`. An entry with a `source`
alone approves that source in the shared base plan. Claimants try those sources in backlog order
and fall back when the earlier sources have no claimable shards. A previously published standalone pool also
names its `release`, `cluster`, and publication `receipt`. The controller uses the first local
pool with unclaimed tasks and shares its lease namespace with existing claimants. A route can
also set `queue_receipt` to bind it to a specific publication receipt. For a new pool, add its
`release`, `source`, and exact exclusion-checked parquet `manifest`. When runway drops below
three hours, the controller appends the first pending manifest. The append keeps the base digest
used by the coverage receipt and uses the
same shard lease namespace. Base-plan replacement is disabled after the first append. Older
claimants can finish their base-plan work while the feeder's claimants pick up appends. Failed
claimants leave their leases to expire and be reclaimed.

Run `feeder --cluster cw-rno2a --publish-fleet` in an Interactive RNO2A CPU task after updating
the approved backlog in `fleet.json`. Standing controllers read the published catalog in their
next pass. Deploy route changes and queue or coverage-receipt migrations with a new controller.
An empty backlog closes admissions on a teacher's shared queue. To retire a teacher, publish
the empty backlog, then fence its active claimant jobs at shard boundaries. Keep its queue
and completion receipts for historical coverage.
Use the action receipt to verify the catalog was published. Run a dry pass in the affected
region to check that the new pool appears in the queue runway and that older pools retain their
existing leases and priority.

For Hublot-driven refill, set `canonical_refill` in the shared fleet configuration for the
teachers being cut over. Provide the pinned production agentic manifest and matching revision,
the #155 assignments parquet, the current legacy ownership inventory in the queue builder's
active-slots format, and the defect holds. The canonical Hublot instance must serve its agentic
work list and key-coverage endpoints. RNO2A refreshes the shared selection once a teacher has
less than two hours of work. Other regions read that selection and use the existing queue
leases. Hublot partials take priority, with previously indexed keys removed across both modes.
An existing queue shard keeps its ID and lease when selected. The feeder appends only remaining
keys outside existing plans and live legacy assignments. Apply the setting after a dry pass
with the same canonical revision and verified owner inventory, then check the action receipt and
the first claimant's shard ID.

To replace a controller that has registered regional ownership, launch the replacement in the same
cluster with `--takeover-from /benfeuer/feeder-<outgoing-controller>`. The replacement takes
admission ownership during its first pass. The outgoing controller stays alive while its own
claimants finish their current shards. The replacement can claim unleased shards and counts the
outgoing streams in the Daytona budget. Claimants take one shard at their route's normal width
and report their remaining trials after the evaluation has selected its work. The controller
reserves the part of that demand the provider inventory has yet to charge. Older claimants keep
their launch allowance through handoff. A provider inventory failure defers admission and
offline-runner backoff is reported separately from the measured quota. Use `--wait-for-controller`
when migrating a legacy controller that uses the regional lease and has no ownership record.
Archive resumes take priority. Among routes without a resume, the feeder tries routes without
an active stream first. Within each group, it favors idle and lightly loaded routes based on
serving utilization and active streams per replica. Otherwise equal routes are ordered by time
since their last launch.
When recovering saved archive rows into a partial rollout object during a migration, call
`TeacherQueue.request_archive_resume` for that shard. The queue prioritizes the resumed shard
among eligible work and the next claimant skips its already saved task keys.

Run `feeder --cluster cw-rno2a --handoff-188` in an Interactive RNO2A CPU task to drain the two
West-188 feeder routes at their next claim boundary.

For a coordinator-directed Daytona RL closure, run `feeder --cluster cw-rno2a --handoff-rl` in an
Interactive RNO2A CPU task. Each controller stops taking RL claims and drains its own RL children at
shard boundaries. Keep the RNO2A sampler running while earlier regional deployments use its shared
reservation to enforce the closure. DATA admissions continue under the normal reserve.
