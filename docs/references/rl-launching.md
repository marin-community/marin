# Launching RL experiments

Marin RL experiments use one artifact entry point for planning and execution. The entry point
constructs the complete graph locally, which makes deterministic configuration errors fail before
Iris accepts a coordinator job or allocates GPUs.

## Experiment entry point

An RL launch module defines a `main` that returns the terminal artifact handles and uses
`rl_build_options`:

```python
import click

from marin.execution.lazy import ArtifactStep
from marin.rl.cli import rl_build_options


@click.command()
@click.option("--scale", type=click.Choice(["smoke", "full"]), required=True)
@rl_build_options
def main(scale: str) -> ArtifactStep:
    return build_workflow(scale).evaluation


if __name__ == "__main__":
    main()
```

Run the module without `--run` to build, validate, and print the graph:

```bash
uv run python -m experiments.post_training.example --version 2026.09.21 --scale smoke
```

Add `--run` to submit it:

```bash
uv run python -m experiments.post_training.example --version 2026.09.21 --scale smoke --run
```

Outside Iris, `--run` submits a 4-CPU coordinator with 16 GB RAM and 64 GB disk. Each
`IrisSkyRLExecution` sets the coordinator deadline for its workload. CoreWeave coordinators route
through the Marin hub to their target cluster. The coordinator runs the same module and arguments
inside Iris, where `--run` executes the artifact graph. This preserves one construction and
validation path. Use named files for application credentials, including `DAYTONA_RL_API_KEY` for rollouts,
`DAYTONA_EVAL_API_KEY` for evaluation, and `TOGETHER_API_KEY` for judges that use Together.
Iris delivers the bundle as read-only files to ordinary jobs and their children.
The Marin hub issues temporary CoreWeave storage credentials.
See [secret delivery](https://github.com/marin-community/marin/blob/main/lib/iris/docs/secrets.md).

For a direct launch, `--tracking-category` overrides the coordinator category from
`rl_build_options(tracking_category=...)`. The default is `rl`. Pass a GitHub issue URL or
`<owner>/<repo>#<number>` to `--tracking-gh-issue`. The SkyRL job inherits these two tags.
Use `--description` for a coordinator note of up to 1,000 characters. Finelog keeps the tags
and description permanently. Do not include sensitive information.

If you start the launcher through `iris job run`, put all three options before `--`.
Inside that job, `--run` executes the graph in place and rejects these options because it submits no coordinator.

Use `--sft PRESET` on the RL command to train a starting model and use its export for RL.
Both stages run on the RL layout's cluster and use its storage prefix, so the RL preset chooses the
cluster. CoreWeave clusters read each other's object storage without transfer fees, so an SFT preset
pinned to one CoreWeave cluster, such as `mixture-262k-32node`, trains on any CoreWeave RL cluster and
reads its data from the original bucket.

| Cluster | Long loop | Quick loop |
|---|---|---|
| cw-us-east-02a | `--preset train-long --sft mixture-262k-32node` | `--preset train-long --sft openthoughts-32k-4node --set trainer.max_steps=10` |
| cw-rno2a | `--preset train-long-rno2a --sft mixture-262k-32node` | `--preset train-long-rno2a --sft openthoughts-32k-4node --set trainer.max_steps=10` |

```bash
MARIN_PREFIX=s3://marin-us-east-02a/marin uv run python -m experiments.post_training.snowball_rl \
  --preset train-long --sft mixture-262k-32node --version 2026.11.19.1 --plan
```

The Mochi RL presets default to the verified CoreWeave copy of the production Mochi SFT
step-400407 export. Its SkyRL model manifest binds the weights to the SFT run's tokenizer.
Use the `train-long` preset to plan the standard one-rack loop with the default initializer.

```bash
uv run python -m experiments.post_training.mochi_rl \
  --preset train-long --version YYYY.MM.DD --plan
```

The one-rack presets use the pinned two-layer DSpark draft with four proposals when
the resolved initializer matches step 400407. Selecting a different task mix with
`--tasks` keeps that default. Three-rack presets use plain decoding pending
measurements with their 262k context and FlashInfer serving configuration.

Use `--init NAME@VERSION`
to start from another published model or select an SFT preset with `--sft`.
Mochi writes artifacts under the cluster's
`tmp/ttl=3d/` prefix. Set `MARIN_PREFIX` to use a durable prefix.

```bash
uv run python -m experiments.post_training.mochi_rl \
  --preset train-medium --sft mixture-262k-176node --version 2026.11.19.1 --plan
```

Use Mochi's `train-medium-agentic` for two updates on a task mix. Pass a versioned selection
containing both task families with `--tasks NAME@VERSION`. Enable recovery with
`--checkpoints latest`. Add `--export latest` to export the final policy.

The Snowball and Mochi preset commands use `--resume NAME@VERSION` to start from
the newest retained recovery checkpoint of a finished run. Use a checkpointing
preset and an immutable version. If the source checkpoint changes between
submission and coordinator startup, the command refuses the launch and shows
both step numbers. The source checkpoint stays in temporary storage for the
retention period recorded by its run.

Use the run's resolved launch document to export its best committed native
checkpoint, including after an early stop.

```bash
uv run --isolated --frozen --project vendor/skyrl --extra cpu python -m cloud.iris.export_hf_checkpoint \
  --launch-config ./training-launch.yaml --recover-best
```

The `cpu` extra runs on macOS. The `vllm` and `megatron` extras and GPU torch
builds do not run on macOS; export and training jobs run on Iris.

## One Hydra launch document

Marin and MarinSkyRL share one `SkyRLLaunchConfig` YAML document. There is no parallel request
envelope and no internal command-line rendering layer.

SkyRL runs prepared TaskSpecs through RolloutEngine and Shellbox. It supplies the serving engine's
sampled token IDs and log probabilities to the same session for shell, Pi, and Terminus-2 tasks.
The launch recipe binds agent settings, machine resources, and separately scoped training and
checkpoint evaluation Daytona credentials. See [task rollouts](task-rollouts.md) for execution
and backend limits.

The policy checkpoint supplies the model for generation. Pi and the optional OpenAI API
use the runtime ID `policy`. SkyRL leaves `model` out of requests to vLLM so each engine
uses its default, even when it loads weights from a different path.

The launcher runs the vendored uv version through `uv tool run`, then starts
SkyRL's frozen CPU environment with `uv run --project vendor/skyrl`. Both uv
selections prefer a compatible system interpreter over cached managed builds,
matching Iris task setup. SkyRL has its own lock and is excluded from Marin's
workspace. The child discards the parent's Python environment selection. SkyRL
installs the Marin libraries from editable paths in the checkout.
Marin calls SkyRL through the executable.

Iris submits the Marin repository through its standard workspace bundle.
Workers run SkyRL from `/app/vendor/skyrl` and install the project in editable
mode with the frozen Megatron/vLLM profile. Marin artifacts and SkyRL run
records use `rigging.provenance` for checkout and launch context alongside
the resolved configuration.
Outside a Marin checkout, the launcher raises `RuntimeError` before submission.

```text
Marin experiment
  SkyRLSpec + IrisSkyRLExecution + resolved artifacts
                         |
                         v
  source launch.yaml: run, runtime, iris, ray,
                      artifacts, inputs, skyrl recipe
                         |
                         v
MarinSkyRL launch host
  compose skyrl recipe against ppo_base_config once
  inject canonical model/data/output values
  validate topology, strategy, entrypoint, TP, and batches
                         |
                         v
  resolved launch.yaml ---------> Iris allocation and submission
           |                               |
           +-------------------------------+
                         |
                         v
Iris task
  stage immutable inputs -> patch task-local paths -> run(cfg.skyrl)
```

Before submitting the GPU job, the CPU coordinator mirrors each Hub policy,
`local_inference` teacher, and Hub draft model into the regional bucket. It reuses
the existing cache and its retention period without refreshing object ages.
Resolved mirror locators are recorded in `inputs.hugging_face_models`.

GPU nodes restore policy and teacher snapshots from the mirror into their local
HF cache before Ray starts. A missing mirror marker or file falls back to the
existing direct-Hub download. Draft locators are rewritten to the mirror before
submission; warm drafts read it without a cache lock. If any listed draft file or
the completion marker is missing, node preparation repairs the mirror through
the existing Hub cache path. Local and object-store inputs keep their loading paths.

Coordinated vLLM data-parallel startup uses `trainer.model_load_retry` for both
staged local weights and S3 streaming. An actor startup failure recreates the
whole engine gang with fresh rendezvous ports, within the existing
`generator.engine_init_timeout_seconds` deadline.

Rigging allocates DP rendezvous ports from 20000–23999 on the engine's target
node. The same RPC and process-group ports are passed to every rank. Iris
reserves this pool from automatic kernel assignment when GCP hosts run the
updated bootstrap. On older hosts, an outbound connection can still take a
port before vLLM binds it. A failed actor startup retries with fresh ports
within the same deadline.

`prepare` only validates the config. Submitting Hub models requires Iris job
context; run the [experiment entry point](#experiment-entry-point) with `--run`
to start its CPU coordinator. A local launcher fails before downloading weights.

The top-level sections name what they configure: `iris` owns allocation and routing, `ray` owns
cluster bootstrap, `inputs` owns immutable model and data locators, `artifacts` owns durable and
temporary outputs, and `skyrl` is the trainer's Hydra subtree. `launch_config` means the complete
declarative input to a launch. `role_plan` means a derived resource calculation. Neither is called a
protocol because no independently versioned message exchange exists.

Experiments render their final source recipe directly into the `skyrl` mapping. There is no
`SkyRLSpec.overrides` escape hatch and MarinSkyRL never translates fields into dotted command-line
arguments. The launch host resolves Hydra defaults once; the resolved document is the input to
allocation, task bootstrap, training, checkpoint export, and the persisted run manifest.

```text
                    +-> derive Iris resources
resolved launch.yaml +-> configure Ray and staging
                    +-> call the registered run(cfg.skyrl)
                    +-> derive checkpoint-export launch.yaml (only when requested)
```

This shape keeps validation mechanical. Adding a launch setting means adding one structured field and
reading it where the behavior lives; it does not require adding matching CLI flags, argv builders, and
forwarding tests at every process boundary.

Iris invokes SkyRL's checked-in task setup script with the selected runtime
profile. The GPU node entry point loads the runtime and runs the transport probe
before starting the controller. The controller prepares Ray spill storage. Training
and generation include the vLLM transport check. Checkpoint export runs the
PyTorch transport check with its export profile.

## Publish a checkpoint export

The checkpoint-export GPU job stops after writing and verifying the object-store
export. When its request includes `hf_hub_repo_id`, the launcher waits for that
job to exit, then submits a CPU Iris job to upload through the existing Hub
publisher. The CPU job targets the export's CoreWeave cluster or pins the GCS
bucket's region on GCP. It reserves staging disk from the export manifest's file
sizes and downloads up to four files at a time into Iris's disk-backed `/cache`
mount. This bounds concurrent shard buffers and avoids Docker's memory-backed
`/tmp`.
Hub credentials and object-store credentials use Iris's inherited secret files.
`hf_hub_private`, `hf_hub_revision`, and both `hf_upload_mode` values are preserved.

A failed upload leaves `hf_export_request.json` pending. Rerun the same request:
a verified object-store export skips GPU conversion and submits only CPU
publication. A missing or corrupt export still requires conversion. For example,
with the original checkpoint directory, resolved training configuration, and
export placement in these variables:

```bash
uv run --isolated --frozen --project vendor/skyrl --extra cpu --no-group dev \
  python -m cloud.iris.export_hf_checkpoint \
  --request "$CHECKPOINT_PATH" --launch-config "$LAUNCH_CONFIG" \
  --cluster "$CLUSTER" --gpu-variant "$GPU_VARIANT"
```

Requests become complete only after all requested publication succeeds. Manual
`--no-wait` exports remain available without a Hub destination; Hub publication
requires waiting so the CPU job starts after the GPU allocation is released.

## SkyRL role plan

`SkyRLRolePlan` is the source of truth for policy, rollout, and batch geometry. Every parallelism
field is required:

- policy node and per-node GPU counts;
- inference engine count;
- tensor, pipeline, data, and expert parallel sizes;
- train, policy mini-batch, and per-GPU micro-batch sizes;
- samples per prompt and whether roles are colocated.

Render these values into `config_yaml` from the role plan. Do not maintain parallel literals or
dotted Hydra overrides for the same values. `SkyRLSpec` compares the rendered YAML to the role plan
when the experiment constructs the artifact, then writes that recipe into the launch document.

For one inference engine:

```text
engine slice = tensor parallel * pipeline parallel
engine ranks = engine slice * data parallel
```

Disaggregated vLLM engines can span hosts when TP=PP=1 and EP=DP exceeds the GPUs per host.
The runtime assigns one GPU to each worker. It checks that each worker runs on its assigned
host, uses a distinct physical GPU, and reports the parallel ranks required by the layout.
The rollout pool uses `ceil(engine count * DP / GPUs per host)` hosts. For example, 48 policy
GPUs plus one DP=EP=12 rollout engine require 15 four-GPU hosts. The planner also accepts
other configured counts with valid Megatron geometry, with no rack-size cap. Runtime evidence
for this cross-host path covers the 48/12 layout within one NVLink domain. Other layouts,
including engines that share or partly fill a host, need separate runtime qualification.

Resource-count validation alone does not keep an expert-parallel group within one
NVLink domain. Without a locality policy, Iris places the combined policy and rollout
allocation, and Ray assigns workers within it. An expert group may communicate across
the interconnect between hosts or racks. To keep the trainer and each engine local,
enable [NVLink role placement](../dev-guide/skyrl.md#keep-each-model-group-within-one-nvlink-domain).
Check placement and communication-backend support before running a new layout. Accepting a
72-GPU policy in the planner does not establish a full-rack NVL72 trainer with inference elsewhere.

Engines that fit on one host retain whole-engine packing: each host holds
`floor(GPUs per host / engine ranks)` engines. Other disaggregated engines must still fit
on one host. For colocated roles, each TP-by-PP slice must fit within and divide a policy node;
DP replicas occupy separate slices. Expert parallel size must divide `tensor parallel * data parallel`;
pipeline stages form separate expert groups. Total planned GPUs are:

```text
policy GPUs = policy nodes * policy GPUs per node
rollout GPUs = engine count * engine ranks

separate roles: policy GPUs + rollout GPUs
colocated roles: policy GPUs, which must equal rollout GPUs
```

The allocation must provide exactly the planned hosts, including whole-host rounding and
host-local packing gaps. For example, four 8-GPU policy nodes plus four node-sized rollout
engines require eight hosts. Leaving rollout DP at one needs only five hosts; an eight-host
allocation then disagrees with the derived role plan and is rejected before submission.

The preflight requires positive role dimensions, checks batch divisibility, and requires an explicit
forward microbatch size to equal the training microbatch size. It checks local engine placement,
rejects unsupported transport settings and requires an explicit KL-loss
setting. For every launcher, preflight checks policy and reference Megatron parallelism against
the GPUs assigned to each role. Megatron builds separate dense and expert grids. The role GPU count
must be divisible by both `TP * PP * CP` and `ETP * EP * PP`, where ETP is expert tensor
parallelism. An omitted or null ETP inherits the role's TP before these checks.
Context-parallel ranks participate in the expert grid, so EP need not divide dense
data parallelism.

The rollout window limits outstanding groups, including the current training batch. By default it
holds `max_staleness_steps + 1` batches. Set `trainer.rollout_buffer.dispatch_batches` between 1 and
that default to limit how far ahead workers can start prompts. The training pool needs one distinct
prompt per slot in the window and one spare after dataset preparation.

For example, at 32 groups per batch, `dispatch_batches: 2` allows 64 outstanding groups. With group refill
and `max_in_flight: 32`, at most 32 of them can generate at once. With rolling admission and
`max_staleness_steps: 8`, a group can still train up to eight updates after dispatch. Faster groups
can fill earlier batches while it runs. A one-batch window needs all slots to finish.
With `full_batch`, groups keep their assigned batch, so the window also limits their age to
`dispatch_batches - 1` updates.

When resuming, the window must fit all saved groups. With `full_batch`, each saved assignment must fit
its original batch within the new window and meet the configured staleness limit.

By default, a prompt frees generation capacity when its group commits. Set
`trainer.rollout_buffer.refill: completion` to pool finished responses across prompts.
With `max_in_flight: 128` and eight samples per prompt, up to 1,024 responses can run.
Four completions from each of two prompts free enough capacity to start another prompt
if the rollout window has room. Retries keep their slots. Only complete groups can train,
and the same family quotas and staleness limit apply. For refill to start extra prompts,
set `max_in_flight` below the number of group slots in the window. For example,
32 prompts per batch and three steps of lookahead leave no extra slots at 128 groups.

At each batch selection, `async/dispatch_wait_generation_seconds` reports how long
the dispatcher waited for enough generation slots to start another prompt.
`async/dispatch_wait_window_seconds` counts time waiting for room in the rollout
window while those slots were available. Both timers reset at selection and exclude
startup before the first weight publish. With completion refill, `async/partial_groups`
counts groups with at least one finished response and at least one unfinished response.
`async/partial_groups_peak` captures the highest count since the previous selection.

Set `trainer.rollout_buffer.groups_per_family` for fixed numbers of prompt groups per task family in
each training batch. Each Parquet training row supplies its `family`. The counts must sum to
`trainer.train_batch_size`. Leave `data.sampling.kind` unset. Each family needs at least
`dispatch_batches * groups_per_family[family] + 1` distinct prompts. The dispatch window defaults to
`max_staleness_steps + 1`.

The default `full_batch` policy waits for the groups leased for each batch. To fill each family’s
slots in commit order, set `trainer.rollout_buffer.batch_policy` to `rolling`. For example, a
SkyRL training config with four groups per batch can use this mix.

```yaml
trainer:
  train_batch_size: 4
  rollout_buffer:
    batch_policy: rolling
    max_staleness_steps: 1
    groups_per_family: {math: 2, code: 2}
```

With three math groups and one code group ready, the batch waits for a second code group.
The third math group goes to the next batch. A code group leased for that next batch can
fill the current one. This can shorten the wait, but faster groups within a family can train
more often. With zero staleness, both policies fill only the current batch.

A late group joins the earliest batch with room in its family. If that batch is more than
`max_staleness_steps` steps past the group’s policy step, the buffer discards the group.
The loader retries its prompt up to `trainer.rollout_buffer.max_stale_retries` times in a row.
After that the prompt waits for its next turn in the prompt order. A rejection frees capacity
in the same family.

With rolling quotas, `async/stale_count/<family>/<reason>` counts each attempt the buffer
rejects as stale, including retries. If the family’s next opening falls after the last
planned update, the buffer counts the attempt only under `beyond_run`, even if it arrived
late. Otherwise, `on_arrival` means the group already exceeded the age limit at the latest
published policy step. `at_next_slot` means the group was within the limit at that step
but would be too old at its family’s next opening. If the trainer has already taken the
last batch within the group’s age limit, raising the family quota cannot help.

W&B and FineStore batch metrics omit stale rejections after the trainer takes the last
batch. At shutdown, the trainer logs these counts under `rollout_drain` and sends them
to training telemetry if enabled. For a run total, sum the batch counts from either
W&B or FineStore. If the log has a final `rollout_drain` entry, add its counts once.

For Mochi’s `train-long-agentic` preset, [pass a setting](../recipes/rl-experiments.md#change-one-input)
with `--set trainer.rollout_buffer.batch_policy=rolling`. The runner derives the counts from
the preset’s batch mix and batch size.

Each family draws prompts from its own seeded passes. Checkpoints retain the position in each
family’s order. Omit the family counts to use the configured prompt order, including curriculum sampling.

With `trainer.rollout_spans` and telemetry enabled, SkyRL records the buffer when the trainer
starts waiting, when it takes a batch and every 15 seconds between reads. Each family has one
outstanding lease count across all batches and policy steps. In `full_batch` mode this total
includes reservations for later batches. In `rolling` mode the batch can change when the
group finishes. Only completed groups are broken down by assigned batch and policy step at
dispatch. Only those assigned to the current batch count toward its quota.

The selection snapshot includes the batch being taken. Counts start fresh on restart.
SkyRL omits the family breakdown when the window exceeds 4,096 groups or the breakdown exceeds
4,096 bytes.

## Artifact and runtime boundaries

Identity-bearing inputs belong in `SkyRLSpec`: model and tokenizer,
data artifacts, a starting native checkpoint, topology, seed, retention, and the rendered config. Cluster routing,
host resources, priority, and retry policy belong in `IrisSkyRLExecution`; changing placement must
not fork artifact identity.

The `records` tracker requires a fresh attempt ID and `iris.max_retries=0`.
Its Iris jobs also use zero preemption retries. After a preemption, start a fresh
attempt with `trainer.resume_mode=from_path` and `trainer.resume_path` pointing
to its saved `global_step_N` checkpoint. Known checkpoint ancestors contribute
metrics through the resumed boundary; a checkpoint without recorded ancestry
contributes only the new attempt's metrics. Other tracker backends retain Iris's
ordinary preemption retry budget.

`IrisSkyRLExecution.container_profile` accepts an `iris.rpc.job_pb2.ContainerProfile` enum for the
coordinator and trainer jobs. Enum names are serialized at the launch boundary. It defaults to `None`,
which leaves the Iris default in effect. In-pod sandbox graders need namespace capabilities: use
`job_pb2.CONTAINER_PROFILE_PRIVILEGED` and give CPU preflight children the same profile. Iris requires
admin authorization for this elevated profile. Grader commands still run inside their own sandbox.

On clusters that default to an egress allowlist, SkyRL jobs request access to
their configured Shellbox backends and remote judge. These destinations are
added to the [Iris allowlist](https://github.com/marin-community/marin/blob/main/lib/iris/docs/container-profiles.md#allowlist)
for the job.

Use artifact dependencies for model and data handoffs. A raw checkpoint path hides provenance and
can point at an incomplete export. Keep resume behavior and terminal export explicit. Use Marin's
temporary-storage helper for checkpoints and trajectories so paths have a bounded lifetime and do
not repeat a source bucket prefix.

For a single immutable Parquet task selection, the SkyRL driver caches validated rows and prompt
lengths for 14 days in the checkpoint storage backend's temporary bucket. The key includes the
selection's Parquet and manifest bytes, the loaded fast tokenizer and template, task runtime settings,
and the installed preparation code. Each launch applies its own prompt limit to the cached lengths.
A cache miss validates the selection, writes batches of prepared rows and lengths to driver-local disk,
and publishes the Parquet object when complete. A hit decodes the object in batches to driver-local
disk. The driver memory-maps the prepared rows during training, so its local disk needs space for
the uncompressed dataset as well as the staged Parquet file.

Shared W&B trackers bound final SDK uploads to 30 seconds per process. The
training entrypoint first waits up to 30 seconds for remote node loggers, then
finishes its own uploads using the same SDK deadline. These waits can take up to
60 seconds, plus other cleanup. Upload timeouts produce warnings and preserve
the workload's success or original exception. W&B may show the run as Crashed
or Failed after a primary upload timeout even when training succeeds. Some W&B
records may remain unuploaded.

The trainer worker arms a 300-second watchdog before draining checkpoint
uploads. It stays armed until the worker exits, including while Python joins
the event loop's executor. The Iris task runtime reclaims the training cluster
after the driver exits. The trainer closes external resources and flushes
reports before returning.

Each Ray node writes to its own Iris task's stdout and stderr. Use the job
logs to see output across the gang. Ray's C++ and Python services default to
warning-level logs. Set `IrisSkyRLExecution.job_timeout_seconds` to bound the
total runtime in Iris.

Before Ray starts on a multi-node launch, the NCCL preflight prints its JSON
report to each participating Iris task's log.

SkyRL writes crash receipts and NCCL flight recorder dumps to
`$IRIS_OUTPUT_DIR/skyrl-debug/` for the
[Iris attempt archive](https://github.com/marin-community/marin/blob/main/lib/iris/docs/task-outputs.md).
Check the attempt's archive status when Iris cancels a task.
Fatal stacks and termination summaries go to the task log. Distributed debug
mode adds process manifests, on-demand stacks, and collective phase traces.
Set `trainer.collective_phase_diagnostics: true` to collect the phase traces
with light debug mode.

Marin sets the run's export root (`trainer.export_path`) to `<run output>/exports`.
Set `trainer.dump_data_batch: true` to save diagnostic `TrainingInputBatch`
pickle files under `<trainer.export_path>/dumped_data/global_step_<step>_training_input.pkl`.
Local and cloud export paths use the same format. Dumps contain the batch after
importance-sampling corrections and advantage calculation. Group UIDs and raw
rewards are removed before dumping.

SkyRL keeps the two most recent recovery checkpoints by default. For an RSI loop
that needs only the latest recovery point, set
`retention=SkyRLRetentionPolicy(resume_checkpoint_count=1)` in `SkyRLSpec`.
Marin translates this policy to `trainer.max_ckpts_to_keep`; standalone SkyRL
recipes can set that field directly. Cleanup runs after the replacement checkpoint
has uploaded and its latest-checkpoint marker has been published. Pending HF
exports and the selected best native checkpoint remain protected beyond this
rolling window. On success, waiting preset launches apply `checkpoints` and `keep_every` after
writing the terminal receipt. Detached launches keep the trainer's rolling window. HF export is
opt-in. `skyrl_step(..., export_hf=True)` requests a durable terminal model and a separate export
job. With `run.export_hf: false`, `SkyRLRun.hf_model_uri` is null. Successful runs still write
evaluation, resolved configuration, and terminal result records. Pipelines that serve the
resulting model for downstream evaluation must request export.

Every HF export writes `generation_config.json` through SkyRL's Hugging Face
model lifecycle utilities. It keeps the explicit fields of the source model's
generation config and fills in the rest:
`bos_token_id`, `eos_token_id` as the union of the tokenizer EOS id and the
end-of-turn tokens the chat template emits (128001 and 128009 for the Llama 3
header template), and `do_sample: true`, `temperature: 0.6`, `top_p: 0.95`.
vLLM applies these sampling values to requests that omit them. SkyRL rollouts
send explicit sampling parameters, and behavior-logprob training sets
`generation_config: vllm` so the checkpoint's defaults never reach rollouts.

The `best_checkpoint` callback accepts a `selection_metric` whose values must be
finite normalized scores in [0, 1], with larger values preferred. Set
`save_after_fraction` to delay trained-checkpoint selection until that fraction
of the total steps has elapsed. Step-zero evaluation still records the initial
model as a candidate without saving weights; if it remains best, load the
`model_uri` recorded in `best_checkpoint.json`. Optional `preservation_max_drop`
entries map metric names to allowed absolute drops from their step-zero values;
all gates must pass before a candidate can replace the best checkpoint. The
step-zero evaluation must meet the configured coverage and eligibility checks
when preservation gates are set; otherwise the callback fails immediately. The
baseline and selection policy are recorded in `best_checkpoint.json` and the
baseline is restored on resume. Keep metric definitions and the selection policy
unchanged on resume.

The temporary checkpoint root is derived from the RL artifact name and version.
After runtime changes, use a fresh RL artifact version. Reusing the old
version with `resume_mode=latest` can load private Torch or distributed state serialized by the old
runtime. Reuse a version across runtime changes only after establishing checkpoint compatibility or
selecting a fresh checkpoint root.

### Native checkpoint inputs

Set `SkyRLSpec.starting_checkpoint` to an artifact handle for a completed
`global_step_N` directory. Give the checkpoint artifact an immutable name and
version. Give the continuation a new RL artifact version when changing that
input; reusing an existing run version with a different starting checkpoint fails.
The launch document records the starting checkpoint's URI and artifact identity
(`name@version:fingerprint`) under `inputs.starting_checkpoint`; the trainer reads native state directly.
The input requires `resume_mode=latest`; omit any recipe `trainer.resume_path`.
Completed immutable SkyRL artifact versions also reject configuration drift instead of
returning a cached result.

Automatic `resume_mode=latest` first uses the current run's latest checkpoint.
If that run has no checkpoint marker, it uses the supplied starting checkpoint,
or starts fresh if none was supplied. Repeat the same continuation command to
recover its progress. A corrupt marker, missing checkpoint or load error still
fails; it never silently falls back to older state. A continuation writes to
its own output root, leaving the starting run's checkpoints unchanged. Without
`starting_checkpoint`, the trainer's explicit `from_path` and `none` modes remain available.

The initial import starts the configured dataset from the beginning. Leave
`restore_dataloader_state=true` to recover this run's data position and queued
rollouts after interruption. Optional `reset_global_step_on_resume` and
`reset_distillation_token_count_on_resume` apply only to the initial import;
recovery preserves the counters saved by this run.

Training limits use the absolute trainer step. To apply two more updates from
`global_step_500`, set `max_steps=502` and enough `epochs` to reach that target.
A checkpoint already at or beyond the target completes without another update.
Set `reset_global_step_on_resume=true` to count a new stage from zero instead;
this leaves the restored optimizer and scheduler state intact.

## Launch on a Slurm cluster

`python -m cloud.slurm.launch` runs a launch config through `SlurmBackend` instead of Iris: one `sbatch` job, one
task per node, whole nodes. It reads the same launch config as `marinskyrl iris launch` and takes the Slurm settings
from a second file, so the launch schema and the Iris launcher are unchanged. The backend has been run on TACC
Horizon (GB200, four GPUs per node, aarch64).

```bash
python -m cloud.slurm.launch --config launch.yaml --slurm-config slurm.yaml
```

`run.submission: wait` blocks until the job ends and reports its Slurm state; `detach` returns after `sbatch`.
Interrupting a waiting launcher cancels the job with `scancel`.

**Allocation.** `iris.allocation.num_nodes` and `gpus_per_node` size the job (`--exclusive`,
`--gpus-per-node`), and the role plan is validated against them as for Iris. The launch schema still requires
`iris.cluster`, `iris.cluster_config` and `iris.allocation.cpu`, `memory` and `disk`; Slurm ignores them, so put any
placeholder value there (the smoke example uses `slurm`, `unused` and `1`, `1GB`, `1GB`).

**Slurm settings file** (`SlurmConfig`; unknown keys are rejected)

| Field | Meaning |
|---|---|
| `run_dir`, `time_limit` | Shared directory for rendered scripts, the config copy and job logs; the value of `sbatch --time` |
| `runtime_env`, `activation_file` | The environment and runtime file that `cloud/iris/bootstrap_runtime.sh` produces; sourced on every node |
| `runtime_archive` | Tarball of the environment's `lib` directory (`tar -chf ARCHIVE -C RUNTIME_ENV lib`). When set, every node extracts it and a copy of the checkout into `node_local_dir` (default `/tmp`) and runs from there |
| `broadcast_runtime_archive` | Default `false`: each node extracts the archive straight from the shared filesystem. `true`: the batch script first sends it to every node with `sbcast`. In one measurement on TACC Horizon, `sbcast` of a 17 GB archive to 10 nodes took about 11 minutes, against under a minute for the whole staging with direct reads |
| `preflight_files` | Each node reads the first 32 MiB of each file, with a 180 s limit, before staging; a node that cannot fails the job and names itself |
| `partition`, `account`, `qos`, `reservation`, `constraint`, `cpus_per_task`, `extra_sbatch` | Passed to `sbatch`; `extra_sbatch` takes options such as `--exclude=NODE` |
| `env` | Non-secret variables exported on every node. The node program starts from a clean environment (`env -i`) that keeps only `HOME`, `USER`, `LOGNAME`, `LANG`, `CUDA_VISIBLE_DEVICES`, `GPU_DEVICE_ORDINAL`, every `SLURM_*` variable and the forwarded secrets, so anything else it needs, such as NCCL settings, is listed here |
| `forward_env` | Names of secrets taken from the submitting shell. Their values are never written to disk. Keys the config itself requires, such as the Daytona or remote-judge key variables, are forwarded the same way |
| `ray_num_cpus` | Cap on the CPUs Ray starts workers for (`ray start --num-cpus`). Ray otherwise counts every CPU of the host, 144 on a GB200 node, which can exceed a per-user thread limit. The cap must leave room for the job's own actors: on one node, 32 hung the Qwen3-0.6B smoke (all four GPUs idle) and 64 passed; leave it unset unless a thread limit forces it. Applied by `cloud.slurm.runtime`, which the node program runs in place of `cloud/iris/task_runtime.py` |
| `advertise_interface`, `poll_interval` | Interface whose IPv4 address Ray advertises (default: the default route); seconds between state polls (default 30) |

`ray.rendezvous_dir` must be an absolute path on a filesystem every node sees. Each node's `IRIS_OUTPUT_DIR` is
`<run_dir>/<attempt_id>/output/rank-N`, where the runtime writes its debug receipts.

**Staged runtime.** With `runtime_archive`, the extracted environment and checkout live at `<node_local_dir>/skyrl-$USER`
and are removed when the node program exits. The path is fixed per user, not per job, because FlashInfer's JIT cache
records absolute paths; it assumes one job per user on a node, which whole-node allocation gives.

**Not supported on Slurm.** `run.export_hf` and `iris.role_topology` are rejected before submission: the export
runs as an Iris job, and role topology relies on Iris coscheduling groups.

**Smoke test.** `vendor/skyrl/cloud/slurm/examples/qwen_smoke.yaml` (launch config) and `qwen_smoke.slurm.yaml` (Slurm settings) are a complete launch for Marin's Qwen3-0.6B smoke
recipe: one node, four GPUs, one GRPO step. Its header lists every path it uses, all under `/shared`. A test renders it through
the Slurm backend, so it stays valid. To run it from a `marin` checkout:

```bash
ROOT=/your/shared/root; ENV=$ROOT/envs/skyrl-runtime
# 1. the runtime, and the archive the nodes extract
bash vendor/skyrl/cloud/iris/bootstrap_runtime.sh vendor/skyrl $ENV $ENV.runtime.env megatron production
tar -chf $ENV-site-packages.tar -C $ENV lib
# 2. the model and the data
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir $ROOT/models/Qwen3-0.6B
mkdir -p $ROOT/data/smoke && $ENV/bin/python vendor/skyrl/cloud/slurm/examples/make_smoke_data.py $ROOT/data/smoke/train.parquet
# 3. point both files at your root and launch (a new attempt_id for every launch)
sed -e "s#/shared#$ROOT#g" vendor/skyrl/cloud/slurm/examples/qwen_smoke.yaml > launch.yaml
sed -e "s#/shared#$ROOT#g" vendor/skyrl/cloud/slurm/examples/qwen_smoke.slurm.yaml > slurm.yaml
(cd vendor/skyrl && $ENV/bin/python -m cloud.slurm.launch --config ../../launch.yaml --slurm-config ../../slurm.yaml)
```

Presets such as Snowball's need more than this config: their recipes, inputs and the cluster-specific changes below.

**Observed on Horizon.** These are findings from one cluster, listed because each caused a failure or a slowdown:

- A default `srun` step is bound to one core (`TaskPluginParam=cores`). The launcher adds `--cpu-bind=none`; without it every process of the job shared one core and nothing reported an error.
- A per-user thread limit of 16,384 is below what Ray's default worker count needs on a 144-core node, which is why `ray_num_cpus` exists.
- `/scratch` is one NFS server. Triton and Inductor caches placed there failed with `Stale file handle` when eight engines compiled at once, so point them at the node-local directory as in the example.
- An input whose `local_path` equals its `uri` on a shared filesystem is rewritten by every node at once. Give each node its own `local_path` under the node-local directory.
- Jobs that start together and read the archive and model weights from the shared filesystem started slowly and unevenly in our runs, with one slow node holding up the others. Broadcasting the archive did not help: with `broadcast_runtime_archive: true`, 10-node staging took about 12 minutes, against under 1 minute with direct reads when the job ran alone. The weights are read from the shared filesystem either way.
- Small-file writes on the shared filesystem can be very slow (200 tiny files took 56 s to create and delete in one measurement, against 0.01 s on node-local disk). Keep package caches such as `uv`'s and compiler caches on node-local disk.

## Pre-launch review

Before submitting a large run:

1. Print the plan with the intended immutable version and selection options.
2. Check the resolved role plan and topology, especially engine count and DP/TP/PP/EP.
   Check that explicit forward and training microbatch sizes agree.
   For `fully_async`, confirm the train batch and policy mini-batch are equal.
3. Confirm the vendored runtime supports the chosen strategy, CUDA stack, model, and vLLM
   geometry. After runtime changes, use a fresh RL artifact version unless its checkpoints are
   explicitly compatible.
4. Confirm request and response token budgets match the dataset and chat template.
5. Check coordinator and worker CPU, host memory, disk, concurrency, timeout, and credentials.
6. Check W&B project/entity, Hub upload behavior, checkpoint retention, resume mode, and terminal
   export.
7. Run a smoke that follows the same runtime, artifact handoffs, and role geometry as the full run.

Past delayed failures have included missing coordinator dependencies, invalid nested job names,
wrong W&B entities, undersized coordinator or GPU-host memory, untyped checkpoint handoffs, backend
and CUDA capability mismatches, malformed Iris endpoints, tokenizer or chat-template drift, staging
races, rendezvous port collisions, and invalid draft artifacts. Add a construction-time check when a
failure is deterministic from the artifact inputs. Keep service outages, hardware faults, and
data-dependent numerical failures in runtime diagnosis rather than guessing at them in the launcher.

For live submission, monitoring, or recovery, follow the `launch-rl` and `use-iris` skills and
`lib/iris/OPS.md`. Do not restart a cluster or resubmit a failed run without explicit authority.

For the current curation, training and evaluation recipe, see the
[Snowball RL experiments](../recipes/rl-experiments.md) and the
[selection handoff](task-curation.md#define-and-lock-a-task-set).

### NCCL SIMPLE buffers

Policy and reference roles resolve `nccl_buffer_size_bytes` to 4,194,304 bytes
(4 MiB) by default. The role runtime environment sets `NCCL_BUFFSIZE` explicitly,
including inference engines that receive the policy's weight-sync setting. This
prevents an inherited small-buffer value from replacing the resolved default.
A `null` value deliberately delegates sizing to the process environment and NCCL
config files.

NCCL 2.30.7 can return incorrect NVLSTree reductions when its tuned staging payload
exceeds a SIMPLE FIFO slot. A 256-KiB buffer reproduced this failure through both
the native C API and ProcessGroupNCCL. A 1-MiB buffer also failed at 512-MiB
messages; 4-MiB controls passed the tested 16–512-MiB range. See
[the investigation and source-library A/B](https://github.com/marin-community/marin/issues/11649).
This mitigation uses the existing library and preserves byte verification. It
does not establish correctness for every message size or topology. Check resolved
role settings and the effective `NCCL_BUFFSIZE` in worker INIT logs before scaling
a new configuration. Reference workers now retain larger buffers, so include that
memory in colocated-role capacity estimates.
