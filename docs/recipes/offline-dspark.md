# Train a DSpark draft from a completed SFT export

`experiments.post_training.drafting.dspark_sft` trains a Qwen3-style DSpark draft on
fixed assistant replies. It runs the frozen Grug teacher on the rendered token
IDs to collect hidden states. The trainer applies the teacher's final RMSNorm,
gated norm and output projection to compute the distillation targets.
[Offline DSpark experiment](https://github.com/marin-community/marin/issues/10227#2-experimental-setup)

| SFT teacher | Hidden size | Teacher layers | Draft feature taps | Pre-norm logits tap |
| --- | ---: | ---: | --- | ---: |
| Snowball | 2560 | 26 | 2, 12, 22 | 26 |
| Mochi | 6144 | 48 | 2, 24, 45 | 48 |

Taps count completed decoder blocks. The three feature taps feed the drafter.
The last tap feeds the frozen teacher logits head. Snowball uses three
full-attention Qwen3 layers and a 3,840-wide FFN. The default Mochi draft uses
one Qwen3 layer and a 4,096-wide FFN, with 521M weights excluding the shared
teacher embedding. Both drafts use a block size of 8, a rank-256 Markov head
and a confidence head. Training retains the most
frequent 32,000 supervised token IDs from training, with the corresponding
frozen teacher head rows. Training runs for the lesser of `max_steps` and
one packed epoch. Linear decay uses that same step count. The optimizer is
Muon and the loss weights are 0.1 CE and 0.9 total variation.
[Reference training recipe](https://github.com/atutej/spec-experiments/tree/85d1dd3d1f793153d3e6c2aeab3f3c940987fd9d/pipelines/speculator_training)

## Bind the regional inputs

Use a completed Snowball or Mochi SFT export with its tokenizer and chat
template. A Hub export needs only `"source": "hf://org/model@<full commit>"`.
Marin's model download step stages that commit in regional storage. For a
Marin export, give the completed artifact's fixed-version directory and the
HF subdirectory. The runner adopts the existing directory as a dependency.
An archived export with a non-calendar directory can set `teacher.artifact_version`.
Set `teacher.tokenizer_source` to an immutable `hf://org/repo@<full commit>`
when the teacher export stores its tokenizer separately.

Use a completed Marin artifact containing OpenAI-format or Datakit Harmony chat Parquet shards
under `train/` and `validation/`. The shards must provide `messages` and may
provide `chat_template_kwargs`. Set the mixture and holdout membership when
building that artifact.

Save the JSON recipe in the region of the inputs and Iris worker. Each
Marin input directory ends in its fixed version.

```json
{
  "teacher": {
    "family": "snowball",
    "source": "s3://<regional-bucket>/<snowball-sft>/<version>",
    "relative_path": "hf/step-<N>"
  },
  "data": "s3://<regional-bucket>/<chat-mix>/<version>",
  "max_steps": 100,
  "teacher_replicas": 2,
  "trainer_ranks": 2,
  "draft_layers": 3,
  "draft_intermediate_size": null
}
```

`draft_layers` and `draft_intermediate_size` set the draft's shape and are required;
a `null` width uses 1.5 times the teacher's hidden size. The recipe also accepts
`markov_rank` (default 256), `max_sequence_length` (default 32,768 tokens),
`max_anchors` (default 12,288) and `seed` (default 42). `feature_taps` lists the teacher layers whose
hidden states feed the draft, in increasing order and before the final layer; it defaults to the family's
taps, `[2, 12, 22]` for Snowball and `[2, 24, 45]` for Mochi. Each tap widens the draft's input projection
and the hidden states extracted per token. Set `MARIN_PREFIX` to a
durable regional output prefix and `RECIPE_URI` to the stored recipe.

```bash
uv run python -m experiments.post_training.drafting.dspark_sft --config "$RECIPE_URI"
uv run python -m experiments.post_training.drafting.dspark_sft --config "$RECIPE_URI" --stage preflight
uv run --extra cpu python -m experiments.post_training.drafting.dspark_sft --config "$RECIPE_URI" --stage prepare
```

The default command prints the artifact graph. CPU preflight checks the
teacher config, tensor headers, tokenizer, template, and the train and
validation shard locations. It reports the requested GPU count and trainer
ranks. Run `--stage prepare` on CPU
to stage an uncached Hub teacher. Planning and preflight check the promoted
vLLM wheel against the recipe's source pin.

## Prepare the Mochi agentic smoke mix

The preset binds the retained BF16 Mochi Hero SFT step 400,407 export and the
tokenizer pinned by the Mochi SFT recipe. The default three-step config uses a
small sample of Nemotron tool calls, Nemotron reasoning-off instruction turns,
and AgentTrove conversations. The first user prompt assigns each conversation
to one split. Tool definitions and observations reach the teacher as context,
and the template supervises assistant replies and tool calls. The mix samples
shards, row groups, and rows with a fixed seed. Each split interleaves sources
in proportion to their sampled conversation counts, using up to 256 tool-call,
256 instruction, and 128 AgentTrove conversations per selected shard.
[Mochi export record](https://github.com/marin-community/marin/issues/8089#issuecomment-6841382920)

```bash
export MARIN_PREFIX=s3://marin-us-east-08a/marin
uv run --extra cpu --extra dedup python -m experiments.post_training.drafting.dspark_sft \
  --preset mochi-agentic --stage prepare
uv run --extra cpu python -m experiments.post_training.drafting.dspark_sft \
  --preset mochi-agentic --stage preflight
```

## Prefill Mochi teacher activations

Submit two four-GB200 tasks. The distributed BF16 teacher runs with TP1 and
DP8/EP8. Each activation file lands on the leader, moves to the S3 scratch
bucket selected by `marin_temp_bucket`, and is removed locally after upload.
The bucket expires the files after three days. A completed cache can be reused
for 48 hours from the start of extraction. Cache identity includes the teacher,
prepared dataset, sample mode, tap layers, sequence limit, and extraction
runtime. You can go directly to draft fitting when a reusable cache exists.
Preflight reports the teacher GPU count as `prefill_gpus` and the fitting GPU
count as `gpus`.

Teacher prefill requests generate one token to return each activation file.
The cache progress log reports completed conversations and prompt tokens per
second, plus the mean time spent uploading an activation file.

The Marin hub issues temporary CoreWeave storage credentials to these jobs.

```bash
uv run iris --cluster=marin job run --no-wait \
  --job-name mochi-dspark-prefill --target-cluster cw-us-east-08a --region us-east-08a \
  --enable-extra-resources --replicas 2 --gpu GB200x4 \
  --cpu 48 --memory 768GB --disk 128GB --timeout 7200 \
  --sync-package marin-core --extra cpu -e TMPDIR /cache -e MARIN_PREFIX "$MARIN_PREFIX" \
  -- python -m experiments.post_training.drafting.dspark_sft --preset mochi-agentic --stage prefill
```

## Fit a Mochi draft from cached activations

After prefill completes, submit the fitting ArtifactStep on one GPU. Use
the same preset or recipe for both stages. Speculators reads
the activations as it batches examples. The RunAI loader caps each process's
CPU buffer at 8 GiB. The trainer stages only the teacher's embedding and final
gated head shards.

```bash
uv run iris --cluster=marin job run --no-wait \
  --job-name mochi-dspark-fit --target-cluster cw-us-east-08a --region us-east-08a \
  --enable-extra-resources --replicas 1 --gpu GB200x1 \
  --cpu 12 --memory 160GB --disk 128GB --timeout 7200 \
  --sync-package marin-core --extra cpu -e TMPDIR /cache -e MARIN_PREFIX "$MARIN_PREFIX" \
  -- python -m experiments.post_training.drafting.dspark_sft --preset mochi-agentic --stage train
```

Each preset is a complete recipe. For another mix, step budget, or draft, write
a JSON recipe and pass it with `--config`. Local scratch holds the activation
files in flight, the trainer environment, frozen weights, and the draft
checkpoint.

### Smoke run

| Preset | Dataset | Conversations used | Tokens per conversation | Anchors | Optimizer steps | Draft |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `mochi-agentic` | small agentic mix (`smoke_mix`) | 12 training, up to 4 validation | 2,048 | 128 | 3 | one layer, 4,096 FFN |

`mochi-agentic` is a quick end-to-end check of the pipeline. Its data is
prepared at 8,192 tokens like the full runs, but prefill and fitting cap each
conversation at 2,048 tokens and 128 anchors. It does not exercise full-length
sequences.

### Full runs

| Preset | Dataset | Conversations used | Tokens per conversation | Anchors | Optimizer steps | Draft |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `mochi-agentic-epoch` | small agentic mix (`smoke_mix`) | all | 8,192 | 1,024 | 4,000 | one layer, 4,096 FFN |
| `mochi-agentic-50m` | 50M-token agentic mix (`scaled_mix`) | all | 8,192 | 1,024 | 15,000 | one layer, 4,096 FFN |
| `mochi-agentic-50m-two-layer` | 50M-token agentic mix (`scaled_mix`) | all | 8,192 | 1,024 | 15,000 | two layers, 6,144 FFN |

These presets prefill and fit all conversations in the dataset. Their step
counts cap one packed epoch. With the default three feature taps plus the final
layer, teacher activations take 48 KiB per input token in temporary object
storage, about 12 KiB per extracted layer, so a recipe with more taps takes
proportionally more.

`mochi-agentic-50m-two-layer` reproduces the 766M Mochi variant with two
Qwen3 layers and a 6,144-wide FFN. It uses the same teacher, data, vocabulary,
and training budget as `mochi-agentic-50m` and publishes a separate checkpoint.
Both drafts share one prepared Arrow artifact and the same teacher activation
cache, because the cache does not depend on the draft shape.
Mochi's one-rack RL presets use the qualified two-layer export from the interleaved
50M mix. [Mochi RL launch defaults](../references/rl-launching.md)

## Scale the Mochi mix to about 50M input tokens

`mochi-agentic-50m` samples up to 2,560 tool-call, 1,536 instruction, and 384
AgentTrove conversations per selected shard. These quotas are in rows, so the
token share also depends on conversation length. The mix uses the same
prompt-group holdout and interleaves both splits. It trains the 521M draft
for one packed epoch capped at 15,000 steps. Prepare on a CPU in `us-central2`, where the
original Nemotron shards live. The CPU job writes the sampled mix and
prepared Arrow data to the training region.

```bash
uv run iris --cluster=marin job run --no-wait \
  --job-name mochi-dspark-50m-prepare --region us-central2 \
  --enable-extra-resources --cpu 2 --memory 12GB --disk 48GB --timeout 3600 \
  --sync-package marin-core --extra cpu --extra dedup -e MARIN_PREFIX "$MARIN_PREFIX" \
  -- python -m experiments.post_training.drafting.dspark_sft --preset mochi-agentic-50m --stage prepare
```

After preparation succeeds, use the prefill and fitting commands with
`--preset mochi-agentic-50m` or `--preset mochi-agentic-50m-two-layer`, fresh
job names, and `--timeout 14400`. The
50M mix and its holdout use about 2.4 TiB of temporary object storage for
teacher activations.

## Serve a Mochi draft

Serving Mochi drafts requires ShortConv state to survive rejected proposals.
The promoted wheel needs the upstream fix for that verification path.
[ShortConv verifier fix](https://github.com/marin-community/vllm/pull/140)

The Mochi fit stage publishes a SkyRL-ready checkpoint under `MARIN_PREFIX`
and prints a JSON object with its `source_uri` and `source_identity`. Add a `Draft`
to the preset's `optional_drafts` with that object as `model` and the verifier's initializer
step as `target`, then pass `--draft NAME`. Use the verifier that supplied
the teacher activations and its policy tokenizer. [RL launch options](rl-experiments.md)

## Submit the Snowball Iris job

Set `IRIS_TARGET_CLUSTER`, `IRIS_REGION`, `GPU_TYPE`, `GPU_COUNT` and
`DSPARK_DISK` for the worker. Request the GPU count printed by preflight on
one worker. Allow scratch space for the full teacher export, prepared Arrow
data and temporary build files, activations, and the training checkpoint.

```bash
uv run iris --cluster=marin job run --no-wait \
  --job-name offline-dspark --target-cluster "$IRIS_TARGET_CLUSTER" --region "$IRIS_REGION" \
  --enable-extra-resources --replicas 1 --gpu "${GPU_TYPE}x${GPU_COUNT}" \
  --cpu 32 --memory 256GB --disk "$DSPARK_DISK" --sync-package marin-core --extra cpu \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e TMPDIR /cache \
  -- python -m experiments.post_training.drafting.dspark_sft --config "$RECIPE_URI" --stage train
```

The worker runs the artifact graph and provisions the trainer from pinned
Speculators revision `77eaa2390cab54ff7e5315345137394ee44b7a98`. Marin's managed
vLLM environment provisions the promoted wheel and its CUDA toolchain.
The recipe partitions the worker's assigned GPUs between TP1 expert-parallel
teacher prefill and Speculators training. Teacher prefill uses FlashAttention
and Triton MoE, matching the Snowball rollout preset. The two processes
exchange hidden states over the worker's local filesystem.
The trainer uses Speculators' PyTorch implementation of the weighted CE/TV
loss to avoid a tracing error in the fused loss autotuner.

Preparation renders assistant masks with Levanter's SFT chat processor and
rejects sequences shared across splits after rendering. Runs with different
step budgets or GPU counts reuse the dataset. The worker checks split sizes
and counts the packed batches before staging the teacher weights.

## Serve the draft

The Iris job prints the versioned `hf/` directory in object storage. It contains the
Speculators config, serving weights and vocabulary offsets. The runner
records dependency identities, configuration, package versions, actual
steps and validation metrics in the parent artifact's `.artifact.json`.
Stage the draft for vLLM and use the same teacher and tokenizer.
Launch the promoted Marin wheel for Snowball with
`--attention-backend FLASH_ATTN --moe-backend triton` and pass this JSON to
`--speculative-config`.

```json
{
  "method": "dspark",
  "model": "/absolute/path/to/published/hf",
  "num_speculative_tokens": 8,
  "draft_sample_method": "probabilistic",
  "rejection_sample_method": "standard"
}
```
