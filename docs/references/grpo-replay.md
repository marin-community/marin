# GRPO offline learning

`levanter.grpo` implements the regular PPO surrogate used by the pinned
MarinSkyRL GRPO recipe. The model and pipeline APIs consume in-memory
`GrpoExample` batches.

The companion [offline runner](https://github.com/marin-community/marin/pull/9048)
provides `marin.rl.grpo_capture` and `marin.rl.train_grpo` for an ordered list of
completed captures. It is optional for online or pipeline execution. The capture
and offline-learner sections below describe that companion; rollout generation
and online policy publication belong to the caller.

## Objective and captures

Compute group advantages and objective weights over the complete admitted batch
before dividing it into execution microbatches. Advantages use group sample
standard deviation. Policy weights preserve the original objective partitions'
masked token means; KL weights preserve their sequence means. A partition is
an original oracle execution microbatch on one data-parallel rank. Partition
means receive equal weight; within each KL partition, sequences receive equal
weight. Empty responses count as sequences but contribute zero KL. Old-policy scores,
reference scores, advantages, and weights are detached. `KlGradient` explicitly
selects detached or differentiated reference KL; the pinned oracle uses detached
KL, with gradients through current-policy scores disabled. Reference scores are
always detached; `KlGradient.DIFFERENTIABLE` enables only the current-policy
contribution. `accumulation_steps` cancels Levanter's averaging over execution microbatches.

`marin.rl.grpo_capture.CapturedRollout` stores complete token sequences,
attention masks, response-aligned masks and rewards, group IDs, original
objective-partition IDs, old-policy scores, and optional reference scores. Its
NPZ format embeds a JSON manifest and loads with pickle disabled.
`write_captured_rollout` and `read_captured_rollout` validate the array shapes
and masks.

The supported surrogate takes the minimum of the unclipped ratio advantage and
the clipped-ratio advantage, with independently configured lower/upper clip
widths. Reference KL uses the clipped k3 estimator. Singleton reward groups
retain their reward; groups with equal rewards produce zero centered advantages.
Normalization adds epsilon `1e-6` to the sample standard deviation.

## Offline learner

Run `uv run python -m marin.rl.train_grpo --config_path CONFIG.yaml` with an
`OfflineGrpoConfig`. Required fields are `captures` (ordered NPZ paths),
`initial_model`, `tokenizer`, and `hf_save_path`. Set
`trainer.num_train_steps` to the number of captures and `trainer.train_batch_size`
to each capture's trajectory count. Each complete batch must divide evenly by
`trainer.microbatch_size` when configured. The model configuration defaults to
Qwen3 and can be selected through Levanter's registered model configs.

Each capture receives one update. Before that update, captured raw old-policy
scores are replaced by current-learner scores; captured tokens, rewards, groups,
partitions, and reference scores remain fixed. This does not apply an
off-policy correction. Scoring and training use the same trajectory count and
padded sequence width within each capture. Every capture must match the
configured full batch count; a different sequence width can trigger
recompilation. It disables dropout and masks padding as a separate attention
segment. Every update saves through the existing Levanter checkpointer. To
interrupt deliberately, set `stop_after` to an absolute step; resume with the
same checkpointer path, run ID, ordered captures, and recipe, removing
`stop_after`. The saved contract hashes capture contents and rejects changed
inputs or recipes. At the final step the learner exports HF weights to
`hf_save_path`.
This uses the existing single-learner checkpoint lifecycle; stage-local pipeline
checkpoint integration is separate.

## Pipeline execution

`levanter.grpo_pipeline` provides model-independent stage execution. A model
implements `PipelineStage` for embeddings, blocks, final normalization, output
weights, trainable selection, and routing counters. Install the root `pipeline`
extra for JaxPP execution. The schedule is standard 1F1B; multihost execution
requires one process to own all devices of each stage. Expert and replica axes
must divide the device count evenly.

`packed_pipeline_batch` uses Levanter packing to place complete trajectories in
fixed-length rows. It preserves source position IDs, segment boundaries, and
precomputed objective weights; it rejects trajectories longer than the row.
Cross-segment targets and padding have zero objective weight. Choose row length
and microbatch dimensions explicitly; packing does not split trajectories.

The pipeline scorer applies `jax.lax.optimization_barrier` after casting
trainable weights inside each stage. This blocks the cast fusion that caused the
observed June scorer/training discrepancy; other models and shapes still require
validation. Frozen tensors retain their dtype. The training path keeps
FP32 master parameters and exposes FP32 or BF16 temporal gradient accumulation;
global gradient clipping precedes the stage-local optimizer updates.
By default, `score_pipeline_batch` rejects drops in each microbatch and
`prepare_pipeline_train` checks the accumulated drops before returning each
update. A rejected update consumes its input state. Restart from a checkpoint.
For capacity experiments, pass `routing_drop_policy=RoutingDropPolicy.REPORT`
to both functions to log dropped assignment counts, including padding, and continue.

`log_ratio_abs_max` measures the largest absolute difference between current and
old logprobs where `policy_weights > 0`. PPO clipping-pressure metrics count
ratios outside the configured clip interval with policy weights. `policy_kl`
is the reference-KL estimator and is zero when its coefficient is zero; that
zero alone does not demonstrate scorer agreement.

The complete June integration, including separate model/kernel fixes, measured
`log_ratio_abs_max == 0` before parameter changes in each of three packed 67B
updates on 32 H100s with PP4/EP8 and capacity 16. This compares recomputed
old-policy scores with training-forward scores where `policy_weights > 0`.
Those results validate the combined integration; they are not an isolated
validation of these learner modules.
See the [numerical investigation](https://marina.oa.dev/echo/wiki/363) for the
configuration, artifacts, and validation limits. The June entrypoint and online
rollout lifecycle are separate integration work.
