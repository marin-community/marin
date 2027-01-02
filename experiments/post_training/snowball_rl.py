# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Snowball model, layouts and RL experiment presets."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from types import MappingProxyType

from marin.execution.lazy import ArtifactStep
from marin.rl.skyrl import (
    ArtifactHfModel,
    MegatronGeometry,
    SkyRLGenerationPlan,
    SkyRLRetentionPolicy,
    SkyRLRolePlan,
)
from marin.training.training import LevanterCheckpoint
from skyrlrecipe import ContextBudget, RecipePatch, sections
from skyrlrecipe.declared import EvaluationProfile
from skyrlrecipe.sampling import EvalSamplingParams

from experiments.post_training import rl
from experiments.post_training.rl_agentic_recipe import (
    IMAGE_SANDBOX_DEPLOYMENT,
    NO_AGENTIC_TASKS,
    NO_IMAGE_SANDBOX,
    ROLLOUT_DEFAULT_LIMITS,
    agentic_limits,
    agentic_preset,
    shell_tool_preset,
)
from experiments.post_training.rl_compose import BATCH_SETTINGS
from experiments.post_training.rl_presets import (
    CHECKPOINT_EVALUATION,
    RL_TRAINING_BASE,
    STOP_TOKEN_IDS,
    UPDATE_SECONDS_METRIC,
    Draft,
    Evaluation,
    Generation,
    Layout,
    Metric,
    ModelPresets,
    Preset,
    Recipe,
    Training,
    WindowStatistic,
    curriculum_preset,
)
from experiments.post_training.task_curation.selection import (
    FULL_VALIDATION_FILENAME,
    TRAIN_FILENAME,
    VALIDATION_FILENAME,
)
from experiments.post_training.task_sets import task_set_ref

SEED = 20261020
MODEL_ID = "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21"
MODEL_REVISION = "fe666478454e79fe6027a0bab0388d9abd68f51a"
MODEL_URI = "s3://marin-us-east-02a/models/open-athena--Grug-67B-A2B-Datakit-SFT-262K-2026.09.21"
EVAL_REPLY_TOKENS = 8192
_RENO_CLUSTER = "cw-rno2a"
_INTERACTIVE_PRIORITY = "interactive"
_DEFAULT_TASKS = task_set_ref("snowball-100k")
_DEFAULT_EVAL_LITE = task_set_ref("eval-lite", "eval_lite")

_DSPARK = sections.DraftModel(
    source_uri="hf://atutej/dspark_grug-67b-a2b-datakit-sft-dr-doom_datakit-sft-mix_targetgen-warm80k-20261020",
    source_identity="d22f4f21ce5cc0968dfd8e2c0d06aaf4adacbbf2",
)

_DEFAULT_MODEL = ArtifactHfModel(
    ArtifactStep.adopt(
        f"models/snowball-datakit-sft-{MODEL_REVISION}", "2026.09.21", MODEL_URI, kind=LevanterCheckpoint
    ),
    MODEL_ID,
    MODEL_REVISION,
    relative_path="",
)

_DEFAULT_PATCH = RL_TRAINING_BASE.merge(
    RecipePatch(
        context_budget=ContextBudget(request_window_tokens=24576, max_new_tokens_per_turn=8192, max_turns=1),
        trainer=sections.Trainer(
            flash_attn=False,
            use_sample_packing=False,
            epochs=50,
            eval_batch_size=256,
            eval_before_train=False,
            project_name="marin-snowball-rl",
            algorithm=sections.Algorithm(
                off_policy_correction="none",
                kl_estimator_type="k3_unbiased_gradient",
                eps_clip_low=0.2,
                eps_clip_high=0.2,
                use_entropy_loss=False,
            ),
            policy=sections.Policy(
                optimizer_config=sections.PolicyOptimizerConfig(
                    optimizer="AdamW",
                    lr=1e-6,
                    adam_betas=(0.9, 0.999),
                    weight_decay=0.0,
                    max_grad_norm=0.5,
                    scheduler="constant_with_warmup",
                    num_warmup_steps=0,
                ),
            ),
        ),
        generator=sections.Generator(
            max_num_seqs=1024,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            enforce_eager=False,
            apply_overlong_filtering=False,
            sampling_params=sections.SamplingParams(temperature=1.0, top_p=1.0, logprobs=0),
        ),
        trajectory_runner=sections.TrajectoryRunner(max_concurrent_tasks=1024),
    )
)


_MODE_KEYS = (
    "trainer.rollout_buffer.max_staleness_steps",
    "trainer.rollout_buffer.batch_policy",
    "trainer.algorithm.off_policy_correction",
)

_HELD_OUT_SAMPLING = EvaluationProfile(
    n_samples_per_prompt=1,
    sampling_params=EvalSamplingParams(
        temperature=0.0, top_p=1.0, logprobs=None, ignore_eos=False, max_generate_length=EVAL_REPLY_TOKENS
    ),
)

_THROUGHPUT_SAMPLING = EvaluationProfile(
    n_samples_per_prompt=4,
    sampling_params=EvalSamplingParams(temperature=1.0, top_p=1.0, logprobs=None, ignore_eos=True),
)

_SCREENING_SAMPLING = EvaluationProfile(
    n_samples_per_prompt=4,
    sampling_params=EvalSamplingParams(temperature=1.0, top_p=1.0, logprobs=None, ignore_eos=False),
)

EVALUATIONS = MappingProxyType(
    {
        evaluation.name: evaluation
        for evaluation in (
            Evaluation("eval_lite", Path(FULL_VALIDATION_FILENAME).stem, _HELD_OUT_SAMPLING, source="held_out"),
            Evaluation("eval_lite_100", Path(VALIDATION_FILENAME).stem, _HELD_OUT_SAMPLING, source="held_out"),
            Evaluation("speed_512x4", Path(TRAIN_FILENAME).stem, _THROUGHPUT_SAMPLING, sample=512),
            Evaluation("screen_256x4", Path(TRAIN_FILENAME).stem, _SCREENING_SAMPLING, source="tasks", sample=256),
        )
    }
)

_P40_PLAN = SkyRLRolePlan(
    colocate_all=False,
    policy_num_nodes=4,
    policy_num_gpus_per_node=8,
    num_inference_engines=1,
    inference_engine_tensor_parallel_size=1,
    inference_engine_pipeline_parallel_size=1,
    inference_engine_data_parallel_size=8,
    inference_engine_expert_parallel_size=8,
    train_batch_size=128,
    policy_mini_batch_size=128,
    micro_train_batch_size_per_gpu=1,
    n_samples_per_prompt=4,
)

P40 = Layout(
    name="p40",
    workload=Training(_P40_PLAN),
    megatron=MegatronGeometry(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=2,
        context_parallel_size=1,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
    ),
    cluster="cw-us-east-02a",
    host_memory="1800GB",
    gpu_variant="H100",
    host_cpu=32,
    host_disk="2TB",
    priority=_INTERACTIVE_PRIORITY,
    coordinator_timeout_hours=72,
    job_timeout_seconds=12 * 3600,
)

E8 = replace(
    P40,
    name="e8",
    workload=Generation(
        SkyRLGenerationPlan(
            gpus_per_node=8,
            num_inference_engines=1,
            inference_engine_tensor_parallel_size=1,
            inference_engine_pipeline_parallel_size=1,
            inference_engine_data_parallel_size=8,
            inference_engine_expert_parallel_size=8,
            n_samples_per_prompt=4,
        ),
    ),
)

_CPU_OPTIMIZER_OFFLOAD = RecipePatch(
    trainer=sections.Trainer(
        policy=sections.Policy(
            megatron_config=sections.PolicyMegatronConfig(
                optimizer_config_kwargs=sections.OptimizerConfigKwargs(
                    optimizer_cpu_offload=True, optimizer_offload_fraction=1.0
                )
            )
        )
    )
)

_ASYNC_P40 = Recipe(
    layout=P40,
    fixed_reply_tokens=None,
    config=_DEFAULT_PATCH.merge(
        RecipePatch(
            trainer=sections.Trainer(
                rollout_buffer=sections.RolloutBuffer(max_staleness_steps=2, batch_policy="full_batch"),
                algorithm=sections.Algorithm(off_policy_correction="tis"),
            )
        )
    ),
)

_REPORTING_P40 = replace(
    _ASYNC_P40,
    config=_ASYNC_P40.config.merge(RecipePatch(trainer=sections.Trainer(dump_grader_report=True))),
)

_GENERATING = Recipe(layout=E8, fixed_reply_tokens=None, config=_DEFAULT_PATCH, training_plan=_P40_PLAN)

# The nightly Iris principal can submit H100 workloads in Reno.
_RENO_SPEED_TRAINING = replace(
    _ASYNC_P40,
    layout=replace(
        P40,
        name="p16-r16",
        workload=Training(replace(_P40_PLAN, policy_num_nodes=2, num_inference_engines=2)),
        cluster=_RENO_CLUSTER,
    ),
    # At 128 concurrent groups the rollout engines filled future batches before the next policy sync.
    config=_ASYNC_P40.config.merge(_CPU_OPTIMIZER_OFFLOAD).merge(
        RecipePatch(trainer=sections.Trainer(rollout_buffer=sections.RolloutBuffer(max_in_flight=64)))
    ),
)
_RENO_GENERATING = replace(_GENERATING, layout=replace(E8, cluster=_RENO_CLUSTER))

_GAPS = ("aaii-coverage", NO_AGENTIC_TASKS, NO_IMAGE_SANDBOX)

_TASK_SET = EVALUATIONS["eval_lite_100"]

_BATCH_KEYS = frozenset(BATCH_SETTINGS)

_OWNED_KEYS = frozenset(_MODE_KEYS)

_SPEED_KEYS = frozenset(
    {"generator.sampling_params.logprobs", "trainer.training_metrics", "generator.apply_overlong_filtering"}
)

_SPEED_OBJECTIVES = (Metric(UPDATE_SECONDS_METRIC, False, WindowStatistic.PHASE_SUM_MEDIAN),)
_SPEED_GUARDS = (
    *_SPEED_OBJECTIVES,
    Metric("policy/mismatch/staleness0/kl_k3", False, WindowStatistic.SELECTED_TOKEN_WEIGHTED_MEAN),
)

_snowball = partial(
    Preset,
    tasks=_DEFAULT_TASKS,
    model=_DEFAULT_MODEL,
    default_draft=Draft("dspark-dr-doom", target=_DEFAULT_MODEL.step, model=_DSPARK),
    seed=SEED,
    sample_namespace="datasets/snowball-rl",
    wandb_entity="marin-community",
    retention=SkyRLRetentionPolicy(resume_checkpoint_count=2),
    owned_keys=_OWNED_KEYS,
    gaps=_GAPS,
)

_LEARNING_MEDIUM = _snowball(
    held_out_tasks=_DEFAULT_EVAL_LITE,
    checkpoints="none",
    name="learning-medium",
    recipe=replace(
        _REPORTING_P40,
        layout=replace(P40, cluster=_RENO_CLUSTER),
        config=_REPORTING_P40.config.merge(
            RecipePatch(
                trainer=sections.Trainer(
                    deception_probe=sections.DeceptionProbe(
                        enabled=True,
                        unsupported_layout_policy="raise",
                    ),
                    policy=sections.Policy(
                        megatron_config=sections.PolicyMegatronConfig(output_projection_chunk_size=1024)
                    ),
                )
            )
        ),
    ),
    owned_keys=_OWNED_KEYS,
    updates=25,
    measured=range(21, 26),
    accepts_init=True,
    data_settings=frozenset({"shuffle", "sampling"}),
    evaluations=(replace(EVALUATIONS["eval_lite"], at_start=True),),
    guards=(Metric("eval_lite/family_mean", True),),
    objectives=(
        Metric("eval_lite/family_mean", True),
        Metric(
            "eval_lite/family_mean/gain_per_gpu_hour",
            True,
            WindowStatistic.GAIN_PER_GPU_HOUR,
            source="eval_lite/family_mean/gain",
        ),
    ),
    budget="asynchronous runtime unmeasured",
)


# KV all-gather supports packed sliding windows with Grug's five KV heads.
_TRAIN_LONG_MEGATRON_KWARGS = {"cp_comm_type": "all_gather"}

_PACKED_TRAIN_LONG_RECIPE = replace(
    _REPORTING_P40,
    layout=replace(P40, megatron=replace(P40.megatron, context_parallel_size=2)),
    config=_REPORTING_P40.config.merge(
        RecipePatch(
            trainer=sections.Trainer(
                use_sample_packing=True,
                policy=sections.Policy(
                    megatron_config=sections.PolicyMegatronConfig(transformer_config_kwargs=_TRAIN_LONG_MEGATRON_KWARGS)
                ),
                ref=sections.Ref(
                    megatron_config=sections.RefMegatronConfig(transformer_config_kwargs=_TRAIN_LONG_MEGATRON_KWARGS)
                ),
            ),
        ),
    ),
)

_TRAIN_LONG = _snowball(
    tasks=_DEFAULT_TASKS,
    held_out_tasks=_DEFAULT_EVAL_LITE,
    retention=SkyRLRetentionPolicy(resume_checkpoint_count=5),
    checkpoints="best",
    export="best",
    name="train-long",
    recipe=_REPORTING_P40,
    owned_keys=_OWNED_KEYS,
    updates=100,
    measured=range(1, 101),
    budget="about 6 h; about 230 H100-h",
    tasks_input="optional",
    accepts_init=True,
    checkpoint_every=10,
    data_settings=frozenset({"shuffle", "sampling"}),
    evaluations=(replace(_TASK_SET, every=10, at_start=True),),
)

_AGENTIC_PLAN = replace(
    _P40_PLAN,
    policy_num_nodes=10,
    num_inference_engines=22,
    train_batch_size=64,
    policy_mini_batch_size=64,
    n_samples_per_prompt=8,
    entrypoint="taskcompendium",
)
_AGENTIC_LAYOUT = replace(
    P40,
    name="h100x256",
    workload=Training(_AGENTIC_PLAN),
    megatron=replace(P40.megatron, context_parallel_size=5),
    cluster=_RENO_CLUSTER,
    priority="production",
    # Each job has a 12-hour allocation and resumes from its committed checkpoint.
    job_timeout_seconds=12 * 3600,
)
_AGENTIC_PATCH = RecipePatch(
    context_budget=ContextBudget(request_window_tokens=102_400, max_new_tokens_per_turn=16_384, max_turns=128),
    trainer=sections.Trainer(
        use_sample_packing=True,
        rollout_buffer=sections.RolloutBuffer(max_in_flight=32),
        policy=sections.Policy(
            megatron_config=sections.PolicyMegatronConfig(
                transformer_config_kwargs={"cp_comm_type": "a2a", "moe_router_fusion": False},
                moe_router_replay=True,
            )
        ),
        ref=sections.Ref(megatron_config=sections.RefMegatronConfig(transformer_config_kwargs={"cp_comm_type": "a2a"})),
    ),
    generator=sections.Generator(
        max_num_seqs=64,
        chat_template_kwargs={"enable_thinking": True},
        sampling_params=sections.SamplingParams(
            temperature=0.7, stop_token_ids=STOP_TOKEN_IDS, skip_special_tokens=False
        ),
    ),
)

_LONG_AGENTIC_UPDATES = 10_000


def _train_long_agentic_preset(*, name: str, layout: Layout, cadence: int, limits: RecipePatch) -> Preset:
    return agentic_preset(
        replace(
            _TRAIN_LONG.with_updates(_LONG_AGENTIC_UPDATES),
            recipe=replace(_TRAIN_LONG.recipe, layout=layout),
            data_settings=frozenset({"shuffle"}),
            evaluations=(replace(_TASK_SET, every=cadence),),
            checkpoint_every=cadence,
            gaps=tuple(gap for gap in _TRAIN_LONG.gaps if gap != NO_AGENTIC_TASKS),
        ),
        name=name,
        limits=limits,
    )


_TRAIN_LONG_AGENTIC = _train_long_agentic_preset(
    name="train-long-agentic",
    layout=_AGENTIC_LAYOUT,
    cadence=2,
    # The sandbox covers one 90-minute trial; admission covers the trial and one retry.
    limits=agentic_limits(
        trial_timeout=5400,
        agent_timeout=1800,
        stall_timeout=10_800,
    ).merge(_AGENTIC_PATCH),
)

# 112 H100: ten trainer nodes and four DP8/EP8 engines.
_ABLATION_PLAN = replace(_AGENTIC_PLAN, num_inference_engines=4)
_ABLATION_LAYOUT = replace(
    _AGENTIC_LAYOUT,
    name="h100x112",
    workload=Training(_ABLATION_PLAN),
    host_cpu=120,
    priority=_INTERACTIVE_PRIORITY,
)
_ABLATION_ROLLOUT_WORKERS = sections.RolloutWorkers(
    num_workers=16,
    executor_threads=384,
    progress_timeout_seconds=43_200,
    cpus_per_worker=7,
    start_interval_seconds=0,
)
_ABLATION_PATCH = RecipePatch(
    trainer=sections.Trainer(
        rollout_buffer=sections.RolloutBuffer(max_in_flight=1024),
        policy=sections.Policy(
            megatron_config=sections.PolicyMegatronConfig(optimizer_checkpoint_sharding_type="dp_reshardable")
        ),
    ),
    generator=sections.Generator(gpu_memory_utilization=0.90),
    trajectory_runner=sections.TrajectoryRunner(
        max_concurrent_tasks=2048,
        rollout_workers=_ABLATION_ROLLOUT_WORKERS,
    ),
)
_ABLATION_CADENCE = 3

_RL_ABLATIONS_SNOWBALL_DEFAULT = replace(
    _train_long_agentic_preset(
        name="rl-ablations-snowball-default",
        layout=_ABLATION_LAYOUT,
        cadence=_ABLATION_CADENCE,
        limits=ROLLOUT_DEFAULT_LIMITS.merge(_AGENTIC_PATCH).merge(_ABLATION_PATCH),
    ),
    budget="112 H100; 170.4 s per update at 64 groups, about 5.2 GPU-hours per update",
)
_TRAIN_MEDIUM_AGENTIC = replace(
    _TRAIN_LONG_AGENTIC.with_updates(10),
    name="train-medium-agentic",
    recipe=replace(
        _TRAIN_LONG_AGENTIC.recipe,
        layout=replace(
            _AGENTIC_LAYOUT,
            name="h100x88",
            workload=Training(replace(_AGENTIC_PLAN, num_inference_engines=1)),
            priority=_INTERACTIVE_PRIORITY,
        ),
    ),
)

_TRAIN_MEDIUM_TOOLS = shell_tool_preset(
    replace(
        _TRAIN_LONG.with_updates(10),
        recipe=replace(
            _TRAIN_LONG.recipe,
            # Full-window trajectories need GPU memory for the policy update.
            config=_TRAIN_LONG.recipe.config.merge(_CPU_OPTIMIZER_OFFLOAD),
        ),
        data_settings=frozenset({"shuffle"}),
        checkpoints="none",
        checkpoint_every=None,
        export="none",
        budget="40 H100s plus Daytona sandboxes; wall time and cost are unmeasured",
    ),
    name="train-medium-tools",
)

_PRESETS = (
    _snowball(
        held_out_tasks=_DEFAULT_EVAL_LITE,
        name="speed-short",
        checkpoints="none",
        recipe=replace(
            _RENO_GENERATING,
            fixed_reply_tokens=4096,
            config=_RENO_GENERATING.config.merge(RecipePatch(generator=sections.Generator(gpu_memory_utilization=0.80))),
        ),
        updates=0,
        measured=range(1),
        owned_keys=_OWNED_KEYS | _SPEED_KEYS | _BATCH_KEYS,
        evaluations=(EVALUATIONS["speed_512x4"], EVALUATIONS["eval_lite"]),
        guards=(Metric("generate/tokens_per_second_per_gpu", True), Metric("eval_lite/family_mean", True)),
        objectives=(Metric("generate/tokens_per_second_per_gpu", True),),
        budget="14-17 min; 2 H100-h",
    ),
    _snowball(
        held_out_tasks=_DEFAULT_EVAL_LITE,
        name="data-short",
        checkpoints="none",
        recipe=_RENO_GENERATING,
        updates=0,
        measured=range(1),
        tasks_input="required",
        accepts_settings=False,
        owned_keys=_OWNED_KEYS | _BATCH_KEYS,
        evaluations=(EVALUATIONS["screen_256x4"],),
        guards=(Metric("screen_256x4/mixed_fraction", True),),
        objectives=(Metric("screen_256x4/mixed_fraction", True),),
        budget="10-15 min; 2 H100-h",
    ),
    _snowball(
        evaluations=(),
        name="speed-medium",
        checkpoints="none",
        recipe=replace(
            _RENO_SPEED_TRAINING,
            fixed_reply_tokens=4096,
            config=_RENO_SPEED_TRAINING.config.merge(
                RecipePatch(
                    trainer=sections.Trainer(algorithm=sections.Algorithm(rloo_n_filter_zero_reward_groups=False))
                )
            ),
        ),
        updates=10,
        measured=range(2, 11),
        owned_keys=_OWNED_KEYS | _SPEED_KEYS | _BATCH_KEYS,
        guards=_SPEED_GUARDS,
        objectives=_SPEED_OBJECTIVES,
        gaps=(*_GAPS, "mismatch-is-agreement"),
        budget="24 min; about 13 H100-h",
    ),
    _snowball(
        evaluations=(),
        name="speed-long",
        checkpoints="none",
        recipe=_RENO_SPEED_TRAINING,
        updates=20,
        measured=range(3, 21),
        owned_keys=_OWNED_KEYS | _SPEED_KEYS | _BATCH_KEYS,
        guards=_SPEED_GUARDS,
        objectives=_SPEED_OBJECTIVES,
        budget="32 min; about 17 H100-h",
    ),
    _LEARNING_MEDIUM,
    replace(
        _LEARNING_MEDIUM,
        name="data-medium",
        guards=(),
        tasks_input="required",
        accepts_settings=False,
        accepts_init=False,
        data_settings=frozenset(),
    ),
    replace(_TRAIN_LONG, recipe=_PACKED_TRAIN_LONG_RECIPE),
    replace(
        _TRAIN_LONG,
        name="train-long-rno2a",
        recipe=replace(
            _PACKED_TRAIN_LONG_RECIPE,
            layout=replace(_PACKED_TRAIN_LONG_RECIPE.layout, name="p40-rno2a", cluster=_RENO_CLUSTER),
        ),
    ),
    _TRAIN_MEDIUM_AGENTIC,
    _TRAIN_LONG_AGENTIC,
    _RL_ABLATIONS_SNOWBALL_DEFAULT,
    # 36 * 64 * 8 prompt groups match the RL reference in issue #11337 (comment 7056588184).
    curriculum_preset(
        _TRAIN_LONG_AGENTIC.with_updates(36),
        name="train-long-agentic-curriculum",
        holdout=200,
        every=3,
        window=3,
    ),
    _TRAIN_MEDIUM_TOOLS,
    replace(
        _TRAIN_LONG,
        name="train-long-checkpoint-eval",
        # Eleven agentic checkpoint evaluations of about 47 minutes each run inside the training job.
        recipe=replace(
            _TRAIN_LONG.recipe,
            config=_TRAIN_LONG.recipe.config.merge(IMAGE_SANDBOX_DEPLOYMENT),
            layout=replace(_TRAIN_LONG.recipe.layout, job_timeout_seconds=24 * 3600),
        ),
        budget="about 14 h; about 570 H100-h plus Daytona sandboxes",
        checkpoint_evaluation=CHECKPOINT_EVALUATION,
        gaps=(*_TRAIN_LONG.gaps, "agentic-eval-on-daytona"),
    ),
    _snowball(
        tasks=_DEFAULT_TASKS,
        held_out_tasks=_DEFAULT_EVAL_LITE,
        name="eval-short",
        checkpoints="none",
        recipe=_GENERATING,
        updates=0,
        measured=range(1),
        accepts_init=True,
        owned_keys=_OWNED_KEYS | _SPEED_KEYS | _BATCH_KEYS,
        evaluations=(EVALUATIONS["eval_lite"],),
        budget="8 min; 1.1 H100-h",
    ),
)

SNOWBALL = ModelPresets(
    model="snowball",
    presets=_PRESETS,
    namespace="snowball-rl",
)


def main() -> int:
    def sft_presets():
        # Load the SFT training dependencies only for --sft.
        from experiments.post_training.snowball_sft import SNOWBALL_SFT  # noqa: PLC0415

        return SNOWBALL_SFT

    return rl.main(SNOWBALL, sft_presets=sft_presets)


if __name__ == "__main__":
    raise SystemExit(main())
