# Maintain the vendored SkyRL runtime

SkyRL lives in `vendor/skyrl` with its own `pyproject.toml` and `uv.lock`.
Source and dependency changes land directly in Marin. SkyRL is excluded from
Marin's workspace and root dependency resolution.

Marin invokes the nested `marinskyrl` executable in an isolated child process:

```bash
uv run --isolated --project vendor/skyrl --frozen --extra cpu --no-group dev marinskyrl --help
```

`--isolated` builds the environment once in the shared uv cache; without it, uv
materializes a `vendor/skyrl/.venv` (about 2 GB with the `cpu` extra) in every
checkout. The `cpu` extra runs on macOS. The `vllm` and `megatron` extras and
GPU torch builds do not run on macOS; run GPU work through Iris.

The launcher clears the parent's Python environment selection. SkyRL installs
Marin libraries and Harbor as editable dependencies from this checkout, using
the paths in `vendor/skyrl/pyproject.toml`. Marin calls SkyRL through the executable.
See [launching RL experiments](../references/rl-launching.md)
for the artifact entry point, launch document, and resource configuration.
For model-owned preset selection, experiment status and saved results, see the
[RL experiments recipe](../recipes/rl-experiments.md).
See [Serving Numerical Parity](../references/serving-parity.md) for SkyRL,
Megatron, and vLLM numerical-parity knobs (router replay, batch invariance, and
FP32 LM heads).

The Marin CLI uses SkyRL's `cpu` extra. Include `local` in
`environment.task_sessions.factory_order` to enable the local task backend.
The backend probes Linux bubblewrap during sandbox startup.
The launcher forwards `iris.container_profile` to the coordinator and trainer;
local execution requires a successful sandbox capability check.

## Runtime and dependencies

Iris bundles the Marin repository through its standard workspace submission.
Workers run SkyRL from `/app/vendor/skyrl` and install the project in editable
mode using the `megatron`, `vllm`, and `telemetry` extras from the nested lock.
`cloud/iris/bootstrap_runtime.sh` installs these extras for training. Marin artifacts and SkyRL run
records use `rigging.provenance` to record the checkout and launch context
alongside the resolved configuration. Use a fresh RL artifact version after
runtime changes unless checkpoint compatibility has been established.

The runtime supports Megatron training. Marin's curriculum arms use Megatron
for both Qwen and Snowball.

Marin library edits are available to SkyRL without publishing wheels. When
changing dependency declarations, refresh SkyRL's independent lock:

```bash
uv lock --project vendor/skyrl
```

Run the
[train, resume, and evaluation smoke](#train-resume-and-evaluate-through-marin)
to check runtime behavior after dependency changes.

When checking an NCCL upgrade, read the loaded library version. Torch's
`torch.cuda.nccl.version()` returns the version used to build Torch, so it can
remain older after a dependency override. In the frozen CUDA runtime, run:

```bash
python - <<'PYTHON'
import ctypes
from pathlib import Path
import torch

paths = {
    line.split()[-1]
    for line in Path("/proc/self/maps").read_text().splitlines()
    if "libnccl.so" in line and line.split()[-1].startswith("/")
}
assert len(paths) == 1, paths
library = ctypes.CDLL(paths.pop())
version = ctypes.c_int()
status = library.ncclGetVersion(ctypes.byref(version))
assert status == 0, status
print("Loaded NCCL:", version.value, "Torch build NCCL:", torch.cuda.nccl.version())
PYTHON
```

NCCL 2.32.6 reports `23206`. Set `NCCL_DEBUG=VERSION` before a collective test
and capture its stdout and stderr to save the version banner with the numerical
results.

The launcher lock targets Linux x86_64, Linux aarch64, and macOS ARM64.
The pinned Ray release has no Intel macOS wheel.

## Task errors

[rigging.task_errors](https://github.com/marin-community/marin/blob/main/lib/rigging/src/rigging/task_errors.py)
owns `ErrorCategory`, `RetrySettings` and names shared by task producers and SDKs.
Each framework owns its remaining categories: Shellbox owns machine and Daytona
errors, Harbor owns its native errors, and SkyRL owns its rollout errors.
SkyRL composes the shared, Shellbox and SkyRL maps. Composition rejects names
assigned by more than one owner.

With error classification enabled, `skyrl_train.task_error_handling` maps
infrastructure failures to masking, agent failures to zero reward, and passthrough
failures to the available verifier reward; without it, the projection masks all
failed rollouts. Unknown names use the configured fallback and emit an error log.

Add a new persisted exception name to its producer's category map. Put a name
used by several producers in the shared map once. Per-name training overrides
belong in `ErrorHandlingConfig`.

The shared `ErrorIdentity` records the task error name, category, provider cause, operation,
provider status, and retry disposition. Native Harbor exception records extend this identity with
message and traceback details, TaskCompendium grades preserve it, and evaluation JSONL exports it
under `failure`. Consumers use its stored category and disposition without loading the producer
framework; structured provider status and permanent causes take precedence.

Configure task retries at `environment.task_sessions.retry`; the settings apply to every task kind
with a base budget of zero. Mixed-task Snowball and Mochi recipes select one retry for every task
kind, and checkpoint-evaluation recipes default to one retry unless a launch sets its own. The budget
counts retries after the first attempt; backoff starts at `min_wait_sec`, grows by `wait_multiplier`
to `max_wait_sec`, then applies proportional `jitter`. `exclude_exceptions` names never retry, for
example `[AgentTimeoutError, VerifierTimeoutError]`.

`rigging.task_errors.retry_delay` makes the retry decision for the task worker: only transient
dispositions retry; permanent and unknown dispositions stay terminal. An authored setup command
classifies itself at raise time: a timed-out or signal-killed command retries on a fresh machine,
while a normal non-zero exit is the task's own failure. The worker retries only attempts with no
recorded rollout steps and confirmed cleanup, and it keeps passthrough results terminal so retries
do not discard usable verifier output; failures after sampled work retain their original retry
disposition but do not restart the task.

## Unfinished responses

With telemetry and `trainer.rollout_spans` enabled, the trainer samples its
task workers every 15 seconds. The `rollout_response_activity` event in
`telemetry_v1.marinskyrl` gives the count and oldest age in milliseconds
for each active source dataset across training and evaluation.
A response starts when the worker begins collecting it. It includes local
queueing, retries and individual grading.
It ends before group grading, buffer writes and archiving.

A complete snapshot with no families means idle. If any worker fails to
report within five seconds, the trainer withholds the totals. It continues
checking the other workers while a slow read is outstanding. Late replies
are discarded. Treat missing or old snapshots as unknown. Up to 24 dataset
names fit in a snapshot. Longer names and overflow
share the Other row. Workers send no task IDs or response content.

When every worker has a training machine limit, the same event reports
`machine_in_use`, `machine_free` and `machine_waiting` across the pool.
`machine_queued_workers` counts workers with a queue and `machine_max_waiting`
gives the largest local queue. Sustained waiting alongside free permits
suggests uneven placement. Workers answer at different times within a sample.
Check several complete samples during training.

Each attempt takes its training machine permit, if required, before its
task permit. `task_waiting` counts responses waiting for the second limit
across all tasks. A held machine permit can cover that wait, sandbox
startup, execution, grading and cleanup. Check provider throttling and
startup failures separately.

The attempt archive records seconds spent acquiring each configured permit
in `timing/training_machine_slot_wait` and `timing/task_slot_wait`. Each retry
has its own measurements. These waits precede `timing/attempt`. A missing
measurement gives no evidence of zero wait.

## Run records

Native receipts and numeric metrics use the [FineStore run-record contract](https://github.com/marin-community/marin/blob/main/lib/finestore/README.md#package-boundary).
See [RL launching](../references/rl-launching.md) for checkpoint continuation and retry procedures.

Native task workers commit completed train and evaluation rollouts under
`<export_path>/run-records` before buffer admission. Evaluation answers link
to `rollout_attempts` by rollout ID. A retry has its own rollout ID and
records the same group and repetition with a higher retry index.

`rollout_conversations` stores one transcript per row. Read it with
`finestore.rl.rollouts.read_rollout_conversation` using the catalog's FineStore
URI and the attempt ID, rollout ID and conversation index. Each transcript
holds ordered messages with plain text in `content` and structured content in
`content_json`. Generations keep the exact request options and token IDs, with
sampled log probabilities and per-token policy steps when the engine supplies
them. Grades for a specific response sit with that response. Attempt rows
hold the input artifact and pre-filter row index, the worker's outcome, and the
attempt-level grader results with captured process streams and truncation flags.
FineStore commits both tables with the captured file blobs.
The attempt's `policy_step` identifies the training lease. For an evaluation,
`evaluation_step` identifies its checkpoint in the evaluation table.
The archive keeps the grader's captured streams as emitted by the capture layer.

`finestore.rl.run_records.read_attempt(export_path, attempt_id)` returns shared
metadata in `rollout_metadata`. The tokenizer source, revision, and vocabulary
fingerprint identify the vocabulary for decoding token IDs. The record also
identifies the inference backend. Use the input row to recover each task's
grader configuration and the resolved launch config for run-wide settings.

Pass the catalog's FineStore URI, attempt ID, and group ID to
`finestore.rl.rollouts.read_rollout_group` to assemble the group's records,
including masked and rejected rollouts. SkyRL keeps optimizer rows in its
runtime buffer.

Generate-only launches through Marin allocate the inference engines' nodes and
reserve no trainer or reference nodes.

## Grug activation storage

With full/uniform recomputation and pipeline parallelism, Grug can store saved
activation inputs in pinned CPU memory:

```bash
+trainer.policy.megatron_config.transformer_config_kwargs.grug_checkpoint_cpu_offload=true
```

This opt-in uses PyTorch's `save_on_cpu` on non-final model stages, including
the embedding stage. Backward restores each input to its original device before
recomputation. Scoring and the final pipeline stage keep their normal storage
policy. It trades host memory and device-to-host/host-to-device copies for GPU
headroom; update time can increase. It cannot be combined with Megatron's other
activation-offload modes.

## Hero EP MuonH

Set `trainer.policy.optimizer_config.optimizer: MuonH` and
`trainer.policy.optimizer_config.optimizer_kwargs.expert_normalization: all_experts`
to preserve one Frobenius norm per layer's routed gate, up and down expert
projection across GPUs. Only norm scalars are exchanged. Each shared expert's
projections and logical Q/K/V and gate/up matrices keep separate updates.
Supported routed names end in `mlp.experts.linear_fc[12].weight<N>` or
`mlp.experts.experts.linear_fc[12].weight<N>`. Unrecognized trainable routed
expert names raise an error in this mode.

The default `expert_normalization: per_expert` keeps each expert matrix's norm
separate. Both modes use corrected BF16 rounding and square-matrix orientation,
so existing per-expert numerical updates also change.

MuonH owns matrix weights, AdamH owns the readout, and Adam owns embeddings,
routers, attention gates, scalar norm gains and ShortConv kernels. Set
`optimizer_kwargs.adam_lr` separately. The Hero pretraining settings come from
`experiments/grug/moe_hero_ep/heuristic.py`.

To match Hero pretraining, set `max_grad_norm: 1.0` (the
`HERO_MAX_GRAD_NORM` setting in `experiments/grug/moe_hero_ep/hero_recipe.py`).
Use `weight_decay: 0`, TP=ETP=1, FP32 master parameters and
`megatron_config.optimizer_config_kwargs.use_distributed_optimizer: false`.
Megatron's AdamW CPU offload and precision-aware optimizer are unsupported.
`optimizer_kwargs.offload_momentum: true` keeps Muon momentum in pinned CPU memory.

Native checkpoints record `MuonH:hero_ep_all_experts` or `MuonH` for whole-bank
or per-expert state. Training-state restore rejects a mismatched recipe;
model-only restore can start a fresh optimizer with a different recipe.
Extracted from [the Mochi experiment](https://github.com/marin-community/marin/pull/11199),
using [Hero EP at 4af96607](https://github.com/marin-community/marin/tree/4af966070e5d0252e87d404196400c35bd04883b/experiments/grug/moe_hero_ep)
as the numerical reference.

## Batch assembly

The driver builds batches by default. Recipes that support policy-worker slicing can set
`trainer.batch_builder=worker`. Keep `driver` for these configurations:

| Worker startup refusal | Configurations |
| --- | --- |
| Objectives and credit | Reference objectives, FTPO, distillation, unsupported estimators, trajectory selection, step-wise training, advantage normalization, loop advantage credit or marker-target penalties |
| Placement and output | Colocation, MoE ETP (or its TP fallback) greater than one, rows requiring DP padding, dense batch dumps |

Outcome estimators and SFT/uniform support scalar and per-turn token rewards. Unexpected loop, teacher or route metadata reports its group uid. Worker mismatch metrics omit p95/p99/p999, ESS, KL/chi-square and collapse-tail statistics, plus rollout/train probability-difference standard deviation. Two-phase payload sharing precedes rank reads and assembly (`timing/load_worker_batch`). Resume rebuilds per-row summaries with bounded parallel reads for either builder. Checkpoints work in either mode.

### Policy update sizes

With one row per response, the driver pads the batch with zero-weight rows
to divide it evenly across policy and reference replicas. For one update per
epoch, set `trainer.policy_mini_batch_size` equal to `trainer.train_batch_size`.
Each policy replica accumulates its full shard. For example, 1,024 responses on
three replicas give 342 rows per replica. Choose a
`trainer.micro_train_batch_size_per_gpu` that divides the padded row count
per replica for each update.

For multiple fixed mini-batches, choose sizes that avoid padding after trajectory
selection. The batch must divide evenly across both sets of replicas.
Each mini-batch must divide evenly across policy replicas. The driver pads only
the end of the batch, so it cannot pad each mini-batch separately.

Step-wise training produces one row per model turn. The driver pads each
scoring pass to full forward microbatches on each replica. It discards the
extra scores before computing advantages. The global target is the policy
mini-batch size in prompts times the number of responses per prompt.
To count updates, divide the number of real turns by this target and round
down, with a minimum of one update per batch. The driver spreads the turns
evenly across those updates and pads each replica's share to full microbatches.

For example, with a target of 16 rows, 37 turns give two updates of 18 and
19 real rows. On two policy replicas with four rows per microbatch, each
replica processes 12 rows per update, including padding. With a target of
ten rows, 18 turns give one update even on three replicas. Padding for
reference scoring never adds a policy update.

The step-wise batch log reports real turns, rows after padding and updates per
epoch. A large microbatch can increase padding substantially. For example,
the 37 turns above occupy 48 training rows. Padding has zero loss weight.
PPO clip fractions average over microbatches, so a microbatch made entirely
of padding can lower the reported fraction.

## S3 checkpoint staging

SkyRL assigns checkpoint records to policy ranks before copying them into CPU
memory. Each rank streams its assigned records to S3 and releases buffer space
as it serializes them. Training can resume after all ranks have copied their
records and Megatron has written its small local control files. The resume
marker is published after all shards and trainer state have committed.

`trainer.policy.megatron_config.checkpoint_max_staged_host_bytes` sets the per-policy-rank budget. The default is 16 GiB.
When the largest rank's share fits in its buffer, the remaining upload
can overlap the next update. If a share exceeds the buffer, staging waits as
records drain. A single record larger than the budget runs alone. Leave room on
each node for the buffers of all its ranks and their separate multipart upload
buffers. Each rank logs its assigned bytes and peak staged bytes.

With `fully_reshardable` optimizer checkpoints, Megatron gathers optimizer
state on DP rank zero for each model slice before staging. That rank can
dominate the save, and its gathered state consumes host memory in addition to
the staging budget. Mochi uses `dp_reshardable`, which leaves optimizer shards
on their owning ranks and supports changing DP geometry on restore. Changing
TP, PP, CP, or EP geometry while preserving optimizer state requires a checkpoint
saved in a compatible format.

If a native resume fails after a layout change, restore the saved layout to
recover training state. To use a new layout with a fresh optimizer, start a new
run from the checkpoint's Hugging Face policy export with
`trainer.resume_mode=none`. Mochi's MuonH loader uses the configured optimizer
format to interpret the saved state. Changing that setting during resume does
not convert a saved checkpoint.

`timing/save_checkpoints` includes rollout-state collection, snapshot
preparation, and the staging wait. `timing/checkpoint_upload_blocking`
measures the later wait when a complete checkpoint is required.

## CI checks

The `skyrl-wheel` unit lane checks the independent lock and runs the packaging,
launch configuration, checkpoint export, and verifier tests in SkyRL's CPU
environment. Changes to its editable dependencies also select this lane.
The lane discovers `test_*.py` files directly in `infra/tests`, `cloud/iris/tests`,
and `skyrl-gym/tests`; new files matching these globs need no workflow edit. The
pytest configuration excludes the `docker` marker. Run these tests locally
from `vendor/skyrl`:

```bash
uv run --isolated --frozen --extra cpu --no-group dev --with pytest==8.4.2 --with pytest-asyncio==1.4.0 \
  pytest -q infra/tests/test_*.py cloud/iris/tests/test_*.py skyrl-gym/tests/test_*.py
```

Check the lock locally with:

```bash
uv lock --project vendor/skyrl --check
```

`Marin - SkyRL CPU Nightly` runs CatCount
learning and checkpoint/resume gates at 06:00 UTC using the nested lock.

## Grug training communication

On GB200, a BF16 Hero policy with CP4 and TP1 can keep sliding-window queries
local and exchange only the preceding keys and values between neighboring ranks.
Enable the experiment with

```text
+trainer.policy.megatron_config.transformer_config_kwargs.grug_bounded_sliding_attention=true
```

This requires FlashAttention 4, a 2,048-token window, plain softmax and
zero attention dropout. The optimization applies to one document per packed
microbatch when each of the eight mirrored chunks spans a whole number of
windows. Global layers and other input layouts still use Transformer Engine.
Backward sends the next chunk's first 2,047 queries, outputs, output gradients
and log normalizers to the key owner. This lets FA4 accumulate each key and
value gradient in one pass before rounding to BF16. Leave the option off for
the baseline.

Batch-invariant workers inherit vLLM's one-channel NCCL limit. Megatron policies
with TP1 and expert TP1 can set a separate training limit:

```text
trainer.algorithm.batch_invariant=true
trainer.policy.megatron_config.tensor_model_parallel_size=1
trainer.policy.megatron_config.expert_tensor_parallel_size=1
trainer.policy.megatron_config.nccl_max_channels=8
generator.weight_sync_transport=broadcast
```

The default `nccl_max_channels=null` preserves existing behavior. Broadcast
publication keeps vLLM's channel limit on both ends; `expert_block` requires
`null` or `1`. Leave `NCCL_MAX_CTAS` unset when using this option.

Eight channels is a tested starting point for Hero on 192 H100s at 65K, not a
universal setting. More channels consume GPU memory: automatic selection ran
out on its second update, while eight completed eight updates. See the
[paired measurements](https://marin-us-east-02a.cwobject.com/marin/users/romain/hero-nccl-auto-01a13c0f/reports/HERO-NCCL-AUTOMATIC-SELECTION.md).
One and eight channels produced identical scores and expert choices at each
tested batch shape, but both retained existing batch-shape sensitivity. This
option does not establish exact batch invariance; see the
[numerical checks](https://marin-us-east-02a.cwobject.com/marin/users/romain/hero-nccl-invariance-01a13c0f/reports/HERO-NCCL-BATCH-INVARIANCE.md).

## Keep each model group within one NVLink domain

On NVL72, set `IrisSkyRLExecution.role_topology` to
`RoleTopologyMode.NVLINK_DOMAIN` (from `skyrlrecipe.locality`), or use
`iris.role_topology: nvlink.domain` in a launch document, to keep the trainer
within one rack and each vLLM engine within one rack. Each group may use at
most 16 four-GPU hosts (64 GPUs) in one rack. Each trainer or engine must fit
within that limit. Groups may share a rack when capacity permits. This mode
uses separate trainer and inference GPUs. Inference requires tensor and pipeline
parallelism of one (TP=PP=1), with expert parallelism equal to data parallelism
(EP=DP). A reference model may share trainer GPUs.
For example, a 32-GPU trainer and a 64-GPU engine request 24 four-GPU
hosts in groups of eight and sixteen. Marin rounds each group up to whole hosts.
Iris admits the job together; Ray confines each role to its group. Deploy an Iris
controller with [grouped coscheduling](https://github.com/marin-community/marin/pull/11449)
before enabling this mode. Explicit groups lose the default preference
for nearby racks on InfiniBand. Cross-rack transport between trainer and
inference still needs validation on main. Omitting the option keeps existing placement.

## Mochi inference on GB200

Use a retained BF16 Mochi (535B-A23B) export with
`grugmoe_artifact_schema_version: 3` in its `config.json`, retained data handles,
and a recipe that already validates on main with a 64-GPU Megatron trainer
at TP1/PP16/CP4/EP4. This configuration uses eight
TP1/PP1/DP16/EP16 inference engines on another 128 GPUs. Required NVLink placement
packs the trainer into one 16-host domain and four inference engines into each of
two further domains: 48 four-GPU hosts in total.

Keep the existing context limit, optimizer, n=8, staleness three, trainer batch,
task setup, evaluation and recovery settings. The base recipe must use local
vLLM engines, Triton MoE and NCCL expert-block weight sync. Commit the following
fragment as `mochi-inference.yaml` beside your experiment:

```yaml
trainer:
  rollout_buffer:
    max_in_flight: 128
generator:
  num_inference_engines: 8
  inference_engine_tensor_parallel_size: 1
  inference_engine_pipeline_parallel_size: 1
  inference_engine_data_parallel_size: 16
  inference_engine_expert_parallel_size: 16
  model_dtype: bfloat16
  vllm_attention_backend: FLASHINFER
  max_num_seqs: 128
  max_num_batched_tokens: 2048
  gpu_memory_utilization: 0.90
  enable_prefix_caching: false
  expert_block_sync:
    verify: true
    timeout_seconds: 1800
  engine_init_kwargs:
    enable_return_routed_experts: true
    compilation_config:
      mode: 3
      cudagraph_mode: FULL_AND_PIECEWISE
      splitting_ops:
        - vllm::unified_attention_with_output
        - vllm::unified_kv_cache_update
        - vllm::grug_moe_short_conv
      inductor_compile_config:
        enable_auto_functionalized_v2: false
        combo_kernels: true
        benchmark_combo_kernel: true
```

In your artifact main, apply it to the existing `SkyRLSpec` named `spec` and
`IrisSkyRLExecution` named `execution` before calling `skyrl_step`. These public
interfaces are described in [RL launching](../references/rl-launching.md).
The role plan below reads its inference topology from the same patch that replaces
the recipe's old declarations. The file stays in the submitted checkout so the
coordinator reads the same recipe.

```python
from dataclasses import replace
from pathlib import Path

import yaml
from skyrlrecipe import RecipePatch, SkyRLRecipe
from skyrlrecipe.locality import RoleTopologyMode

recipe = SkyRLRecipe.from_document(yaml.safe_load(spec.config_yaml))
inference = RecipePatch.from_document(
    yaml.safe_load(Path(__file__).with_name("mochi-inference.yaml").read_text())
)
role_plan = replace(
    spec.topology.role_plan,
    num_inference_engines=inference.generator.num_inference_engines,
    inference_engine_tensor_parallel_size=inference.generator.inference_engine_tensor_parallel_size,
    inference_engine_pipeline_parallel_size=inference.generator.inference_engine_pipeline_parallel_size,
    inference_engine_data_parallel_size=inference.generator.inference_engine_data_parallel_size,
    inference_engine_expert_parallel_size=inference.generator.inference_engine_expert_parallel_size,
)
spec = replace(
    spec,
    config_yaml=yaml.safe_dump(recipe.merge(inference).to_skyrl(), sort_keys=False),
    topology=replace(spec.topology, num_nodes=role_plan.num_nodes, role_plan=role_plan),
)
execution = replace(execution, role_topology=RoleTopologyMode.NVLINK_DOMAIN)
```

The 128-group admission limit is separate from the trainer batch. The native
buffer allows up to `(staleness + 1) * batch_size` untrained groups by default.
At staleness three, a six-group batch admits at most 24 groups.
Set `trainer.rollout_buffer.dispatch_batches` to limit the number of outstanding batches further. The 128-sequence
limit applies to each vLLM DP worker, which uses one GPU in this layout. To keep a smoke
run's admission cap at two groups, use
`inference = inference.with_settings(("trainer.rollout_buffer.max_in_flight=2",))`
before updating `spec`. Use a new artifact version for the changed
inference layout and inspect the rendered launch document before submitting it.

This example was composed for vLLM build `marin-vllm-gpu-20261113-0ac9dcb157ee`.
CPU validation covers recipe composition,
native launch loading, training configuration and three-domain placement, with
and without existing inference topology declarations. It also checks the two-group
admission override. These checks provide no GPU execution or performance evidence.
GPU memory fit, updated-weight publication, long-context training and recovery
need validation on your runtime. [Issue #11430](https://github.com/marin-community/marin/issues/11430)
tracks serving work.

## Expert-block weight sync placement

Expert-block sync publishes each Grug expert from the Megatron rank that owns it to the
vLLM expert-parallel rank that serves it. The local vLLM engine must use the TRITON MoE
backend, NCCL weight sync, TP=1, and EP equal to DP. Megatron needs TP=ETP=1 and
`nccl_max_channels` unset or set to 1.

| Placement | Supported layout | Lifecycle |
| --- | --- | --- |
| Separate policy and inference GPUs | Local TP=1 vLLM, EP=DP; trainer and receiver parallel sizes may differ | Receivers stay awake; placement and transfer groups are checked at startup. |
| Shared GPUs (`colocate_all=true`) | Standard training entrypoint on one four-GPU node; Megatron TP=PP=ETP=1, EP=4; one vLLM TP=PP=1, DP=EP=4 engine; no LoRA or eager mode | Level-2 sleep during training; receiver placement and Gloo transfer groups are rechecked and rebuilt after each weight wake. Verification is required before generation resumes. |

Colocated transfer groups use Gloo's CUDA broadcast support because the pinned NCCL
2.29 runtime rejects two ranks on one physical GPU. [NCCL's shared-GPU rank mode](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-multi-rank-gpu-enable)
starts in 2.30 and is experimental. The config's
`weight_sync_backend: nccl` remains required for the vLLM weight-sync interface; the
expert-block transport selects Gloo only for its colocated groups.

Other colocated shapes fail during launch validation, before GPU allocation. A colocated
recipe must explicitly declare these settings in its SkyRL YAML:

```yaml
trainer:
  strategy: megatron
  placement:
    colocate_all: true
    policy_num_nodes: 1
    policy_num_gpus_per_node: 4
  policy:
    megatron_config:
      tensor_model_parallel_size: 1
      pipeline_model_parallel_size: 1
      expert_tensor_parallel_size: 1
      expert_model_parallel_size: 4
generator:
  backend: vllm
  run_engines_locally: true
  weight_sync_backend: nccl
  weight_sync_transport: expert_block
  expert_block_sync:
    verify: true
  num_inference_engines: 1
  inference_engine_tensor_parallel_size: 1
  inference_engine_pipeline_parallel_size: 1
  inference_engine_data_parallel_size: 4
  inference_engine_expert_parallel_size: 4
  engine_init_kwargs:
    kernel_config:
      moe_backend: triton
```

The four-GPU gate runs an initial publication and two train/sleep/wake/publication/generation cycles.
After each update it exports the policy checkpoint, then compares the serving ranks'
dense and expert tensors byte-for-byte with a fresh vLLM load of that export. Fixed-input
prompt log-probabilities use a maximum absolute tolerance of `2e-3` for BF16 kernel-order
variation. Stale or swapped experts must still fail the exact tensor comparison.

Submit the test from the root of your local Marin checkout using your Iris login.
The example requests four H100s on one node in `cw-rno2a`. Use your H100 cluster
as the target if it differs.

```bash
test_file=skyrl-train/tests/gpu/test_grug_megatron.py
test_name=test_grug_megatron_four_gpu_colocated_expert_block_matches_fresh_load_after_two_updates
uv run iris --cluster=marin job run --target-cluster cw-rno2a \
  --tracking-category ci-testing --description "Check SkyRL colocated expert-block weight sync" \
  --enable-extra-resources --gpu H100x4 --cpu 32 --memory 256GB --disk 200GB --timeout 7200 \
  --no-sync --include 'vendor/skyrl/skyrl-train/tests/**/*' \
  -e GRUG_MEGATRON_TESTS "${test_file}::${test_name}" \
  -- env -u PYTHONPATH -u UV_PROJECT_ENVIRONMENT -u UV_WORKING_DIRECTORY -u VIRTUAL_ENV \
  bash vendor/skyrl/skyrl-train/ci/marin_nightly/run_grug_megatron.sh
```

## Train, resume, and evaluate through Marin

The artifact smoke uses Qwen2.5-0.5B-Instruct, procedural CatCount training
data, and two colocated H100s on `cw-rno2a`. It performs two Megatron steps,
saves a distributed checkpoint, exports HF weights, then submits a fresh
training job against that checkpoint root with a four-step limit. Its final
artifact evaluates the resumed HF policy on the 128-row GSM8K smoke preset
in Marin's separate serving environment.

Run from the repository root. Build and inspect the graph first:

```bash
uv run python -m experiments.post_training.skyrl_port_smoke \
  --version <new-version> --stage evaluate
```

Submit it with:

```bash
uv run python -m experiments.post_training.skyrl_port_smoke \
  --version <new-version> --stage evaluate --run
```

Choose a new immutable version for each runtime change or independent rerun.
Require successful training and export jobs, evidence that the fresh job
loads step two and advances to step four, a complete final export, and a
successful evaluation artifact. This smoke checks pipeline handoffs. Use
the nightly learning gates to assess learning behavior.

## Author typed recipes

Experiments can import `SkyRLRecipe` and generated section classes from `skyrlrecipe`, the
unpublished `marin-skyrlrecipe` workspace library. SkyRL installs the same library from its editable
path source. The library depends only on Pydantic; Hydra composes runtime defaults in SkyRL.

The typed object is the sparse authored document. Unset fields read as the base YAML default, or
the unset sentinel where no single base value exists. Only Hydra composition gives the values training uses:
`algorithm_recipe=gspo` leaves `eps_clip_high` at `0.2` on the object and composes it to `0.0004`.

```python
from skyrlrecipe import ContextBudget, SkyRLRecipe
from skyrlrecipe.sections import Trainer

recipe = SkyRLRecipe(
    context_budget=ContextBudget(request_window_tokens=2048, max_new_tokens_per_turn=512, max_turns=1),
    trainer=Trainer(max_steps=2),
)
```

Serialize `recipe.to_skyrl()` to YAML for `SkyRLSpec.config_yaml`. Supply the seed and checkpoint
retention through the launch envelope. Closed sections reject unknown and launcher-owned fields;
open mappings also check owned paths. `merge` and `with_settings` apply explicit overrides.
Set the enabled task backends with `environment.task_sessions.factory_order`.

After changing SkyRL YAML or group options, regenerate the author classes from the nested environment:

```bash
uv run --isolated --frozen --project vendor/skyrl --extra cpu --no-group dev python vendor/skyrl/scripts/generate_recipe_schema.py
```

Types and open mappings that YAML cannot express belong in `vendor/skyrl/scripts/recipe_schema_sidecar.py`.
A renamed or retired author key needs a migration message in `skyrlrecipe.ownership.REMOVED`.

## Reference-likelihood diagnostics

Add `type: reference_likelihood` to `trainer.callbacks`, with `reference_paths`
(a list of Parquet paths), `output_path`, and optional `batch_size` (default 8).
It runs inside the existing evaluation session, after rollout weights have been
synchronized. Keep an evaluation callback to schedule those sessions.

Each Parquet row needs a unique `id`, `validation_domain`, `reference_token_ids`
(the complete prompt and answer), and `reference_start` (the first answer token).
Render the native chat template, including thinking-mode delimiters, before
creating these rows. A nonempty prompt is required to score the first answer token.
The tokenizer must match the serving model. The scorer requests prompt logprobs
and one disposable output token; it does not grade that generated token.

Metrics distinguish equal-example NLL from token-weighted NLL. Per-step JSONL
records contain the full token IDs, answer start, and chosen answer-token logprobs.
Use them to locate distribution changes. Lower NLL does not establish factual
correctness, better generated answers, or preserved behavior. The callback does
not select checkpoints, enforce preservation gates, or stop training.
Missing or misaligned scores fail that step's scoring: the trainer logs a
warning, omits the step's reference metrics and JSONL, and continues training.

## Outcome-gated loop judge

`generator.loop_judge.enabled=true` (default off) enables the frozen-rubric LLM
loop judge in TaskCompendium rollout workers. Judging needs a judge endpoint:
set the job's `environment.task_sessions.remote_judge` session (`base_url` and
`api_key_env`) — a launch with judging enabled and no session fails at launch
translation. The launch also derives the trace root as
`<ctx.output_path>/trace_jobs/loop_judge_traces`; the recipe never sets it.

**Which rows are judged:** the judge checks verified failures with nonpositive
raw outcomes and trainable tokens that count toward the group baseline. This
includes failures in mixed pass/fail groups. During evaluation, the judge
records verdicts and preserves the existing rewards.

**Masked wall-clock timeouts:** Set `judge_masked_timeouts` explicitly when
enabling the judge. Setting it to `true` adds failed, masked `total_turn_timeout`
rows with trainable transcripts and any required behavior logprobs. This requires
`AgentTimeoutError`'s effective training treatment to be mask — the same
classification the projection applies, so listing the exception in
`error_handling.passthrough_exceptions` as well as `mask_exceptions` is rejected
— plus whole-trajectory projection. A run with `apply_overlong_filtering` keeps
a timeout whose response does not end in EOS unjudged, because the overlong
filter would strip its tokens. A flagged training verdict restores the loss
mask, returns the row to the group baseline, refreshes
`generate/tis/aligned_tokens` by the restored tokens, and applies the loop
penalty to its zero task reward. Clean verdicts, failed calls, and evaluation
preserve the mask.

**Effect:** a `looping` or `rambling` verdict applies `-penalty` to the row's
terminal reward (down to `reward_floor`, default −2.0, `0` disables); the
charge is recorded under the row's `reward_shaping_components.loop_judge`, on
top of existing shaping. Raw verifier rewards remain in `unshaped_rewards`.

**Failure behavior:** judge transport or parse failures apply no penalty and
count under `generate/loop_judge/fail_closed_transport` / `fail_closed_parse`.
Trace-storage errors fail the run rather than train on an unrecorded verdict.
Every attempted call writes a JSON trace (input, verdict, reply, usage,
latency, error) to the trace root before any penalty applies.

**Metrics:** per-step `generate/loop_judge/` counters sum calls, flags,
failures, token counts, latency, and penalties; `timeouts_judged`,
`timeouts_flagged`, and `timeouts_unmasked` count the masked-timeout policy's
effect. `latency_total / calls` is the mean call latency. `max_concurrent`
(default 4) bounds concurrent calls per worker; a group's admission waits for
its verdicts.
