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

`autoscaler.py` runs in-region on `cw-us-east-02a`. The rno2a serving hold reserves H100 capacity for
#162. The autoscaler reads `telemetry_v1.vllm` from the regional Finelog `marin-cw` view, the teacher's
queue state, and the alias's live registrations, then
applies `decide_scale`. It only adds or retires whole single-instance roots it submitted itself (the
overlap-root swap), at interactive priority, and writes one JSON action record per change.

```bash
uv run iris --cluster=marin job run --target-cluster cw-us-east-02a --job-name autobalance-02a \
  --cpu 2 --memory 8GB --disk 5g --priority interactive --enable-extra-resources --no-wait \
  --secret-behavior isolate --secret-ref secret/tasks/users/me/hf \
  -- uv run --no-sync python -c "$(cat experiments/seed_rollouts/autobalance/autoscaler.py)" \
     --cluster cw-us-east-02a --serve-teacher experiments/seed_rollouts/autobalance/serve_teacher.py \
     --once --dry-run
```

`--serve-teacher` is required because the fleet's launcher lives in the logbooks repository; a checkout
that carries both trees runs the command above. `fleet.json` is the per-region teacher table: endpoint,
telemetry model name, model config, queue key, replica bounds, and any region-local weights override.

`load_probe.py` measures the fleet on a window, so before/after figures are not single reads:

```bash
uv run ... -- uv run --no-sync python -c "$(cat experiments/seed_rollouts/autobalance/load_probe.py)" \
  --samples 12 --interval 10
```

## Feeding claimant streams

`feeder.py` runs as one Interactive CPU job per Iris cluster. Each controller uses the local
Iris task identity to launch and drain its own claimant children. An S3 lease coordinates
admission across controllers that share the RL and DATA accounts. Shellbox inventory supplies
the 20% reserve. Region-specific reservation records cover feeder streams that have yet to
allocate their sandboxes. During migration, the pilot also reserves known legacy commitments.

Agree on ownership with the #155 lead and start with read-only passes. Use `--legacy-rl-slots`
and `--legacy-data-slots` for outstanding commitments outside the feeder.

```bash
uv run iris --cluster=marin job run --target-cluster cw-us-west-01a \
  --job-name feeder-mistral-west-dry --cpu 2 --memory 8GB --disk 20GB --priority interactive \
  --enable-extra-resources --extra daytona --egress-policy egress_policy_cluster \
  --tracking-category evaluation --tracking-gh-issue marin-community/marin-logbooks#155 \
  --description 'Inspect West Mistral claimant capacity' --no-wait --secret-behavior isolate \
  --secret-ref secret/tasks/users/me/daytona --secret-ref secret/tasks/users/me/rl \
  -- python -m experiments.seed_rollouts.autobalance.feeder --cluster cw-us-west-01a \
     --route mistral-west-0830 \
     --max-streams-per-route 1 --once --dry-run
```

For live claimants, use a distinct controller job name, inherit the normal claimant workload
secrets from the controller, and omit `--once --dry-run`. Select regional routes with repeated
`--route` arguments or teachers with repeated `--teacher` arguments. Use `--canary` with one route
or set `canary` on a fleet route to submit one claimant for one shard. For approved DATA-first
EVAL overflow, use `--eval-route` and add `--eval-canary` to limit the regional controller to one
EVAL claimant for one shard while continuing DATA admissions. Run the RNO2A controller
with `--cluster cw-rno2a --hublot-only` while the lead owns RNO2A claimant slots. It updates
shared Hublot samples. Add `--once` for a single sample. The feeder calculates throughput from distinct Hublot index
refreshes. The fleet's `receipt_roots` set where each controller writes its launch plans, actions,
and pass summaries. East and RNO2A use their regional buckets. West-01a uses the configured RNO2A
bucket while West-01a lacks a regional bucket. Shared leases and reservations use `log_root/feeder/`.
Each action also emits a Finelog event. The Daytona client exposes runner assignment after
creation. The feeder reports discards per runner and drains its streams on an account with
six or more offline discards in 30 minutes.

The lead lists already approved base-plan sources and ordered `backlog` entries in each feeder
queue in `fleet.json`. Use `source_pins` when approval covers a specific pool revision and shard
prefix. A route can also set `queue_receipt` to the lead's publication receipt for an already
filtered queue. That route claims from the receipt's existing queue after verifying its plan
digest and uses the receipt's approved source. Each backlog entry names its `release`, the exact
exclusion-checked parquet `manifest`, and its `source` label. Append manifests whose shards are
clear of existing owners. The append keeps the base digest used by the coverage receipt and uses the
same shard lease namespace. Base-plan replacement is disabled after the first append. Older
claimants can finish their base-plan work while the feeder's claimants pick up appends. Failed
claimants leave their leases to expire and be reclaimed.

Run `feeder --cluster cw-rno2a --handoff-188` in an Interactive RNO2A CPU task to drain the two
West-188 feeder routes at their next claim boundary.

For a coordinator-directed Daytona RL closure, run `feeder --cluster cw-rno2a --handoff-rl` in an
Interactive RNO2A CPU task. Each controller stops taking RL claims and drains its own RL children at
shard boundaries. Keep the RNO2A sampler running while earlier regional deployments use its shared
reservation to enforce the closure. DATA admissions continue under the normal reserve.

Use `--eval-route` for each approved route with the authorized EVAL workload configuration.
The route uses DATA when a whole stream fits within its reserve, then checks EVAL under the same
20% reserve. Record outstanding manual EVAL commitments with `--legacy-eval-slots`.
