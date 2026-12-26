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
