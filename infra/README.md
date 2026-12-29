# Marin infrastructure

This page routes infrastructure work to the repository's operational and
deployment documentation. New team members should start with
[Internal onboarding](../docs/dev-guide/guidelines-internal.md). Most experiment
development does not require the deployment procedures on this page.

## Start here

| Task | Documentation |
| --- | --- |
| Operate CoreWeave control plane, OpenBao, Pulumi, and rollouts | [CoreWeave operations](../docs/ops/coreweave-operations.md) |
| Submit, inspect, or debug a job | [Iris operations](../lib/iris/OPS.md) |
| Understand Iris scheduling and configuration | [Iris README](../lib/iris/README.md) |
| Build or debug a data pipeline | [Zephyr README](../lib/zephyr/README.md) and [operations guide](../lib/zephyr/OPS.md) |
| Add or change Pulumi-managed infrastructure | [Pulumi project guide](pulumi.md) |
| Deploy Marin services | [Deployment guide](deploy/README.md) |
| Deploy Loom on CoreWeave | [Loom CoreWeave README](loom-cw/README.md) |
| Build or operate a Marina app | [Marina README](marina/README.md) |

## Shared compute

Marin compute runs on CoreWeave GPUs (`cw-us-east-02a`, `cw-rno2a`, `cw-us-east-08a`,
`cw-us-west-01a`, and CI spoke `cw-us-west-04a`), orchestrated through the CoreWeave `marin` federation hub
on `cw-us-east-02a`. The files in `lib/iris/config/` are the source of truth for named
clusters, regions, and accelerator pools. Use `iris cluster list` to list the clusters
available in the current checkout; do not copy a static fleet list into other
documentation.

## Cluster infrastructure

Marin clusters run on [Iris](../lib/iris/README.md) for orchestration (job/task
scheduling, node provisioning), fray for distributed execution (Iris-backed),
and [zephyr](../lib/zephyr/README.md) for data pipelines.

## Worker loss and durable state

Google TPU workers are preemptible. CoreWeave GPU nodes are non-preemptible,
but node and runtime failures still occur. Code for both platforms as though a
worker can disappear at any time. Its local disk is not durable.

- Keep worker startup and task environment setup fast.
- Split work into checkpointable units that Iris can reschedule.
- Make each unit idempotent so retrying it after partial output is safe.
- Write checkpoints and other durable artifacts to the cluster-provided
  `MARIN_PREFIX`, not to a worker's local disk.

The [Datakit sampling pipeline](../experiments/datakit/cluster/domain/v0/sample.py)
shows the data-processing pattern: each shard has an independent output and the
writer uses `skip_existing=True`, so a restart preserves completed shards. For
training, see [Grug checkpoints and resume](../experiments/grug/README.md#checkpoints-and-resume).

Use [Iris operations](../lib/iris/OPS.md) for current scheduling and recovery
procedures. Do not start, stop, or restart a shared cluster without explicit
approval.

## Data Processing with Zephyr

For data processing jobs (downloads, transforms, deduplication, etc.), we use **Zephyr**, a lightweight Dataset
abstraction that handles parallelism and fault tolerance automatically.

### Quick Example

```python
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

def process_file(input_path: str, output_path: str) -> None:
    # Your processing logic here - no manual worker orchestration needed
    ...

def main():
    ctx = ZephyrContext(max_workers=100)
    pipeline = (
        Dataset.from_list(input_files)
        .filter(lambda task: not output_exists(task["output"]))
        .map(lambda task: process_file(task["input"], task["output"]))
    )
    ctx.execute(pipeline)
```

### Documentation

- **Quick start**: See `lib/zephyr/README.md`
- **Operational notes**: See `lib/zephyr/OPS.md`
- **Archived migration patterns**: See `.agents/docs/zephyr-migration.md` for historical examples of replacing legacy distributed loops with Zephyr patterns

### Design Principles

Jobs should follow these principles for fault-tolerant distributed compute:
- **Idempotent**: Can be restarted without side effects (use `skip_existing=True` in writers)
- **Checkpointable**: Write checkpoints frequently to object storage (`MARIN_PREFIX`), using small atomic units of work
- **Streaming**: Avoid materializing entire datasets in memory
