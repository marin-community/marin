# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run reinforcement learning from the production Mochi SFT export."""

import os
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from marin.execution.lazy import ArtifactStep
from marin.inference.generation_config import MARIN_GENERATION_CONFIG_DEFAULTS
from marin.rl.skyrl import ArtifactHfModel, MegatronGeometry, SkyRLRetentionPolicy, SkyRLRolePlan
from rigging.task_errors import AGENT_TIMEOUT_ERROR
from skyrlrecipe import ContextBudget, RecipePatch, RLEntrypoint, sections
from skyrlrecipe.declared import EvaluationProfile
from skyrlrecipe.locality import RoleTopologyMode
from skyrlrecipe.sampling import EvalSamplingParams

from experiments.post_training import rl
from experiments.post_training.mochi_assets import (
    MOCHI_ENGINES_PER_RACK,
    MOCHI_STEP_400407_EXPORT,
    MOCHI_TOKENIZER_REVISION,
    MOCHI_TOKENIZER_URI,
)
from experiments.post_training.rl_agentic_recipe import ROLLOUT_DEFAULT_LIMITS, agentic_limits, agentic_preset
from experiments.post_training.rl_presets import (
    RL_TRAINING_BASE,
    STOP_TOKEN_IDS,
    UPDATE_SECONDS_METRIC,
    BatchMix,
    Draft,
    Evaluation,
    Layout,
    Metric,
    ModelPresets,
    Preset,
    Recipe,
    Training,
    WindowStatistic,
    curriculum_preset,
)
from experiments.post_training.task_curation.selection import VALIDATION_FILENAME
from experiments.post_training.task_sets import task_set_ref
from vendor.skyrl.marinskyrl.model_files import MODEL_MANIFEST_FILENAME

_MODEL = ArtifactHfModel(
    ArtifactStep.adopt(
        "models/mochi-sft/hero-sft-fullab-step393k-v2/step-400407",
        "2026.11.24",
        MOCHI_STEP_400407_EXPORT,
    ),
    tokenizer_uri=MOCHI_TOKENIZER_URI,
    tokenizer_revision=MOCHI_TOKENIZER_REVISION,
    relative_path="",
)

_DSPARK = sections.DraftModel(
    source_uri="s3://marin-us-east-08a/marin/checkpoints/dspark/mochi/ablation-interleaved-two-layer/2026.11.25-skyrl",
    source_identity="sha256:e163ef4fb50cbdfd578f1d26a27adf35b7c22e5a597a8da63b4591a2190aa468",
)
_DSPARK_DRAFT = Draft("dspark-two-layer", target=_MODEL.step, model=_DSPARK)

_ONE_RACK_PLAN = SkyRLRolePlan(
    colocate_all=False,
    policy_num_nodes=12,
    policy_num_gpus_per_node=4,
    num_inference_engines=1,
    inference_engine_tensor_parallel_size=1,
    inference_engine_pipeline_parallel_size=1,
    inference_engine_data_parallel_size=12,
    inference_engine_expert_parallel_size=12,
    train_batch_size=32,
    policy_mini_batch_size=32,
    micro_train_batch_size_per_gpu=1,
    n_samples_per_prompt=8,
    entrypoint="taskcompendium",
)
ONE_RACK = Layout(
    name="mochi-one-rack",
    workload=Training(_ONE_RACK_PLAN),
    megatron=MegatronGeometry(1, 12, 4, 4, 1),
    cluster="cw-us-east-08a",
    host_memory="900GB",
    gpu_variant="GB200",
    host_cpu=120,
    host_disk="2TB",
    priority="production",
    coordinator_timeout_hours=96,
    job_timeout_seconds=48 * 3600,
    role_topology=RoleTopologyMode.NVLINK_DOMAIN,
)
_BIG_MOCHI_DEFAULT_RACKS = 3
_BIG_MOCHI_GPUS_PER_ENGINE = 16
_BIG_MOCHI_JOB_HOURS = 120
_BIG_MOCHI_COORDINATOR_HOURS = _BIG_MOCHI_JOB_HOURS + 24


_BIG_MOCHI_BATCH_BY_RACKS = {3: 32, 10: 128}


def _big_mochi_layout(racks: int, train_batch_size: int = _ONE_RACK_PLAN.train_batch_size) -> Layout:
    return replace(
        ONE_RACK,
        name=f"big-mochi-{racks}-rack",
        megatron=replace(ONE_RACK.megatron, pipeline_model_parallel_size=16),
        workload=Training(
            replace(
                _ONE_RACK_PLAN,
                policy_num_nodes=16,
                num_inference_engines=MOCHI_ENGINES_PER_RACK * (racks - 1),
                inference_engine_data_parallel_size=_BIG_MOCHI_GPUS_PER_ENGINE,
                inference_engine_expert_parallel_size=_BIG_MOCHI_GPUS_PER_ENGINE,
                train_batch_size=train_batch_size,
                policy_mini_batch_size=train_batch_size,
            ),
        ),
    )


THREE_RACK = replace(_big_mochi_layout(_BIG_MOCHI_DEFAULT_RACKS), name="mochi-three-rack")


# FULL_AND_PIECEWISE replays one full graph for capturable uniform decode batches and runs prefill and mixed
# batches piecewise. The pinned vLLM wheel keeps CUDA graphs for ShortConv models only when
# vllm::grug_moe_short_conv is in splitting_ops; otherwise it runs them without graphs.
_SPLITTING_OPS = ("vllm::unified_attention_with_output", "vllm::unified_kv_cache_update", "vllm::grug_moe_short_conv")
_ONE_TURN = RL_TRAINING_BASE.merge(
    RecipePatch(
        context_budget=ContextBudget(request_window_tokens=65_536, max_new_tokens_per_turn=16_384, max_turns=1),
        trainer=sections.Trainer(
            flash_attn=True,
            use_sample_packing=True,
            epochs=10_000,
            eval_batch_size=120,
            project_name="marin-mochi-rl",
            algorithm=sections.Algorithm(
                off_policy_correction="tis",
            ),
            policy=sections.Policy(
                optimizer_config=sections.PolicyOptimizerConfig(
                    optimizer="MuonH",
                    lr=1e-5,
                    weight_decay=0.0,
                    max_grad_norm=0.0,
                    adam_betas=(0.9, 0.95),
                    optimizer_kwargs={
                        "adam_lr": 2.307692307692308e-6,
                        "momentum": 0.95,
                        "nesterov": True,
                        "backend_steps": 5,
                        "epsilon": 1e-8,
                        "muon_epsilon": 1e-8,
                        "offload_momentum": True,
                        "expert_normalization": "all_experts",
                    },
                ),
                megatron_config=sections.PolicyMegatronConfig(
                    optimizer_checkpoint_sharding_type="dp_reshardable", moe_router_replay=True
                ),
            ),
            rollout_buffer=sections.RolloutBuffer(max_staleness_steps=3, batch_policy="full_batch"),
        ),
        generator=sections.Generator(
            model_dtype="bfloat16",
            gpu_memory_utilization=0.775,
            max_num_seqs=16,
            chat_template_kwargs={"enable_thinking": True},
            sampling_params=sections.SamplingParams(
                temperature=0.7, top_p=1.0, logprobs=0, stop_token_ids=STOP_TOKEN_IDS, skip_special_tokens=False
            ),
            engine_init_kwargs={
                "model_loader_extra_config": {"distributed": False, "concurrency": 4, "memory_limit": 8 * 1024**3},
                "compilation_config": {
                    "mode": 3,
                    "cudagraph_mode": "FULL_AND_PIECEWISE",
                    "splitting_ops": _SPLITTING_OPS,
                },
            },
        ),
        trajectory_runner=sections.TrajectoryRunner(
            rollout_workers=sections.RolloutWorkers(num_workers=32, cpus_per_worker=2, start_interval_seconds=0)
        ),
        extra_env={
            "OT_AGENT_RAY_OBJECT_STORE_CAP_GIB": "32",
        },
    )
)

_TRANSFORMER_KWARGS = {"bias_activation_fusion": True, "grug_checkpoint_cpu_offload": True}
_THREE_RACK_PATCH = RecipePatch(
    context_budget=ContextBudget(request_window_tokens=262_144, max_new_tokens_per_turn=16_384, max_turns=1),
    trainer=sections.Trainer(
        policy=sections.Policy(
            megatron_config=sections.PolicyMegatronConfig(transformer_config_kwargs=_TRANSFORMER_KWARGS)
        ),
        ref=sections.Ref(megatron_config=sections.RefMegatronConfig(transformer_config_kwargs=_TRANSFORMER_KWARGS)),
    ),
    generator=sections.Generator(
        vllm_attention_backend="FLASHINFER",
        max_num_seqs=128,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        expert_block_sync=sections.ExpertBlockSync(verify=True, timeout_seconds=1800),
        engine_init_kwargs={
            "compilation_config": {
                "inductor_compile_config": {
                    "enable_auto_functionalized_v2": False,
                    "combo_kernels": True,
                    "benchmark_combo_kernel": True,
                },
            }
        },
    ),
    extra_env={"NCCL_NET": "IB", "NCCL_IB_DISABLE": "0", "NCCL_SOCKET_FAMILY": "AF_INET"},
)

_EVALUATION = Evaluation(
    name="eval_lite_100",
    file=Path(VALIDATION_FILENAME).stem,
    source="held_out",
    profile=EvaluationProfile(
        # The model's exported generation config, which the evaluation team's mini uses.
        sampling_params=EvalSamplingParams(
            temperature=MARIN_GENERATION_CONFIG_DEFAULTS["temperature"],
            top_p=MARIN_GENERATION_CONFIG_DEFAULTS["top_p"],
            stop_token_ids=STOP_TOKEN_IDS,
            skip_special_tokens=False,
        ),
        n_samples_per_prompt=1,
    ),
    every=2,
)

# Expert-block synchronization needs GPU memory outside the vLLM allocation.
_MOCHI_OUTPUT_PROJECTION_CHUNK_SIZE = 1024
_MOCHI_GPU_MEMORY_UTILIZATION = 0.80
_MOCHI_TASK_MACHINE_MEMORY_MB = 4096

# Four hours covers the trial; eight hours covers the trial and one retry.
_AGENTIC_LIMITS = agentic_limits(
    trial_timeout=14_400,
    agent_timeout=10_800,
    stall_timeout=28_800,
    memory_mb=_MOCHI_TASK_MACHINE_MEMORY_MB,
)


_BIG_MOCHI_UPDATES = 1_000
_LEVANTER_UPDATES = 200
_BIG_MOCHI_CHECKPOINT_EVERY = 5
_BIG_MOCHI_CORE = Preset(
    name="big-mochi",
    recipe=Recipe(layout=THREE_RACK, fixed_reply_tokens=None, config=_ONE_TURN.merge(_THREE_RACK_PATCH)),
    updates=_BIG_MOCHI_UPDATES,
    measured=range(1, _BIG_MOCHI_UPDATES + 1),
    tasks_input="optional",
    accepts_settings=True,
    accepts_init=True,
    checkpoints="latest",
    checkpoint_every=_BIG_MOCHI_CHECKPOINT_EVERY,
    data_settings=frozenset({"shuffle"}),
    tasks=task_set_ref("big-mochi"),
    model=_MODEL,
    held_out_tasks=task_set_ref("eval-lite", "eval_lite"),
    evaluations=(),
    seed=20261020,
    sample_namespace="datasets/mochi-rl",
    wandb_entity="marin-community",
    retention=SkyRLRetentionPolicy(
        resume_checkpoint_count=2, temporary_storage_ttl_days=7, checkpoints_in_run_output=True
    ),
    export="latest",
)
_TRAIN_LONG_3RACK = replace(
    _BIG_MOCHI_CORE.with_updates(120),
    name="train-long-3rack",
    recipe=replace(
        _BIG_MOCHI_CORE.recipe,
        config=_BIG_MOCHI_CORE.recipe.config.merge(
            RecipePatch(trainer=sections.Trainer(rollout_buffer=sections.RolloutBuffer(max_in_flight=128)))
        ),
    ),
    tasks=task_set_ref("snowball-100k"),
    evaluations=(_EVALUATION,),
    checkpoints="none",
    checkpoint_every=None,
    retention=replace(_BIG_MOCHI_CORE.retention, temporary_storage_ttl_days=3, checkpoints_in_run_output=False),
    temporary_output=True,
    export="none",
    optional_drafts=(_DSPARK_DRAFT,),
)
_TRAIN_LONG = replace(
    _TRAIN_LONG_3RACK,
    name="train-long",
    recipe=replace(_TRAIN_LONG_3RACK.recipe, layout=ONE_RACK, config=_ONE_TURN),
    default_draft=_DSPARK_DRAFT,
    optional_drafts=(),
)
_TRAIN_MEDIUM = replace(
    _TRAIN_LONG.with_updates(2),
    name="train-medium",
    evaluations=(),
)

_UPDATE_SECONDS = Metric(UPDATE_SECONDS_METRIC, False, WindowStatistic.PHASE_SUM_MEDIAN)
_SPEED_MEDIUM = replace(
    _TRAIN_MEDIUM.with_updates(10),
    name="speed-medium",
    measured=range(2, 11),
    tasks_input="forbidden",
    temporary_output=False,
    guards=(_UPDATE_SECONDS,),
    objectives=(_UPDATE_SECONDS,),
)
_LEARNING_SCORE = Metric(f"{_EVALUATION.name}/family_mean", True)
_LEARNING_MEDIUM = replace(
    _TRAIN_LONG.with_updates(10),
    name="learning-medium",
    evaluations=(replace(_EVALUATION, every=None, at_start=True),),
    temporary_output=False,
    guards=(_LEARNING_SCORE,),
    objectives=(_LEARNING_SCORE,),
)

# Agentic updates and their checkpoint cohorts take about an hour, so 30 updates fit the 48-hour job.
_AGENTIC_UPDATES = 30
_TRAIN_LONG_AGENTIC = agentic_preset(_TRAIN_LONG, name="train-long-agentic", limits=_AGENTIC_LIMITS).with_updates(
    _AGENTIC_UPDATES
)

_CALIBFORGE_FAMILY = "calibforge"
_SWE_REBENCH_FAMILY = "swe_rebench"
# Families whose rows may download dependencies during setup before the actor goes offline.
_ONLINE_SETUP_FAMILIES = (_CALIBFORGE_FAMILY, _SWE_REBENCH_FAMILY)
# Prompt groups per update for each Big Mochi selection family; they sum to train_batch_size.
_BIG_MOCHI_GROUPS = {
    _CALIBFORGE_FAMILY: 4,
    "if_calendar": 4,
    "ifeval": 4,
    "polaris": 8,
    "reasoning_gym": 3,
    "stem_mcqa_rima": 3,
    _SWE_REBENCH_FAMILY: 4,
    "taskforge": 2,
}
_BIG_MOCHI_BATCH_MIX = BatchMix(
    {family: Fraction(groups, sum(_BIG_MOCHI_GROUPS.values())) for family, groups in _BIG_MOCHI_GROUPS.items()}
)


@dataclass(frozen=True)
class _CalibforgeSession:
    total_turn_timeout: int
    attempt_timeout: int


_BIG_MOCHI_CALIBFORGE = _CalibforgeSession(total_turn_timeout=45 * 60, attempt_timeout=60 * 60)


def _mochi_environment(turn_limit: int, calibforge_session: _CalibforgeSession | None) -> sections.Environment:
    task_spec: dict[str, object] = {}
    if calibforge_session is not None:
        task_spec["by_dataset"] = {
            "smartie-calibforge-rebuilt": {
                "max_turns": turn_limit,
                "total_turn_timeout": calibforge_session.total_turn_timeout,
                "attempt_timeout": calibforge_session.attempt_timeout,
            },
        }
    task_spec.update(
        {
            "task_machine": {"network": "deny"},
            "online_setup_families": list(_ONLINE_SETUP_FAMILIES),
            "by_family": {
                _SWE_REBENCH_FAMILY: {"session": {"max_turns": turn_limit}},
                "taskforge": {"session": {"max_turns": turn_limit}},
            },
        }
    )
    return sections.Environment(task_sessions={"task_spec": task_spec})


def _levanter_base(layout: Layout) -> Preset:
    entrypoint = RLEntrypoint.LEVANTER_TRAIN
    assert isinstance(layout.workload, Training)
    plan = replace(
        layout.workload.plan,
        inference_engine_expert_parallel_size=_BIG_MOCHI_GPUS_PER_ENGINE,
        inference_engine_data_parallel_size=_BIG_MOCHI_GPUS_PER_ENGINE,
        entrypoint=entrypoint.value,
    )
    layout = replace(layout, workload=Training(plan, policy_strict_spread_pg=True), priority="batch")
    config = _TRAIN_LONG_3RACK.recipe.config.merge(
        RecipePatch(
            trainer=sections.Trainer(
                strategy=entrypoint.strategy,
                training_metrics=True,
                model_load_retry=sections.ModelLoadRetry(max_retries=0),
                distributed=sections.Distributed(
                    placement_group_timeout_seconds=900, worker_collective_timeout_seconds=1800
                ),
                batch_builder="driver",
            ),
            generator=sections.Generator(
                r3_transport="by_value",
                model_loading="stream",
                inference_stats_interval=1,
                engine_init_kwargs={"enable_return_routed_experts": True},
            ),
        )
    )
    return replace(
        _TRAIN_LONG_3RACK,
        recipe=replace(_TRAIN_LONG_3RACK.recipe, layout=layout, config=config),
        model=replace(_MODEL, step=replace(_MODEL.step, read_only=True)),
        accepts_init=False,
        evaluations=(replace(_EVALUATION, at_start=True, every=10),),
    )


def _levanter_preset(name: str, layout: Layout) -> Preset:
    layout = replace(
        layout,
        job_timeout_seconds=_BIG_MOCHI_JOB_HOURS * 3600,
        coordinator_timeout_hours=_BIG_MOCHI_COORDINATOR_HOURS,
    )
    base = _levanter_base(layout).with_updates(_LEVANTER_UPDATES)
    mixed = agentic_preset(base, name=name, limits=_AGENTIC_LIMITS)
    config = mixed.recipe.config
    assert config.context_budget is not None
    config = config.merge(
        RecipePatch(
            environment=_mochi_environment(config.context_budget.max_turns, _BIG_MOCHI_CALIBFORGE),
            trainer=sections.Trainer(overlap_eval_with_rollouts=True),
            generator=sections.Generator(
                gpu_memory_utilization=_MOCHI_GPU_MEMORY_UTILIZATION,
                error_handling=sections.ErrorHandling(mask_exceptions=(AGENT_TIMEOUT_ERROR,)),
            ),
        )
    )
    return replace(
        mixed,
        tasks=task_set_ref("big-mochi"),
        tasks_input="optional",
        batch_mix=_BIG_MOCHI_BATCH_MIX,
        recipe=replace(mixed.recipe, config=config),
        checkpoints=_BIG_MOCHI_CORE.checkpoints,
        checkpoint_every=_BIG_MOCHI_CORE.checkpoint_every,
        retention=_BIG_MOCHI_CORE.retention,
        temporary_output=False,
        checkpoint_evaluation=(),
    )


def _ten_rack_levanter() -> Preset:
    layout = _big_mochi_layout(10, _BIG_MOCHI_BATCH_BY_RACKS[10])
    preset = _levanter_preset("train-long-levanter-10rack", layout)
    config = preset.recipe.config
    assert config.context_budget is not None
    config = config.merge(
        RecipePatch(
            context_budget=config.context_budget.replace(max_new_tokens_per_turn=49_152),
            # Keeping all 32 workers and their live multi-turn histories on the driver exhausted its host RAM.
            trajectory_runner=sections.TrajectoryRunner(
                max_concurrent_training_machine_tasks=512,
                rollout_workers=sections.RolloutWorkers(placement="spread"),
            ),
            extra_env={"OT_AGENT_RAY_OBJECT_STORE_CAP_GIB": "96"},
            trainer=sections.Trainer(
                rollout_buffer=sections.RolloutBuffer(
                    batch_policy="rolling",
                    refill="completion",
                    max_staleness_steps=16,
                    dispatch_batches=8,
                    max_in_flight=256,
                )
            ),
            generator=sections.Generator(sampling_params=sections.SamplingParams(logprobs=8)),
        )
    )
    # Reserve one prompt group for closure without changing the quotas for machine-backed tasks.
    shares = dict(_BIG_MOCHI_BATCH_MIX.shares)
    shares["structural"] = Fraction(1, _BIG_MOCHI_BATCH_BY_RACKS[10])
    shares["polaris"] -= shares["structural"]
    return replace(
        preset,
        tasks=task_set_ref("big-mochi-structural"),
        batch_mix=BatchMix(shares),
        recipe=replace(preset.recipe, config=config),
    )


def _mochi_agentic_preset(
    core: Preset,
    *,
    name: str,
    limits: RecipePatch,
    calibforge_session: _CalibforgeSession | None = None,
) -> Preset:
    base = agentic_preset(core, name=name, limits=limits)
    turn_limit = base.recipe.config.context_budget.max_turns
    config = base.recipe.config.merge(
        RecipePatch(
            environment=_mochi_environment(turn_limit, calibforge_session),
            trainer=sections.Trainer(
                policy=sections.Policy(
                    megatron_config=sections.PolicyMegatronConfig(
                        output_projection_chunk_size=_MOCHI_OUTPUT_PROJECTION_CHUNK_SIZE
                    )
                )
            ),
            generator=sections.Generator(
                gpu_memory_utilization=_MOCHI_GPU_MEMORY_UTILIZATION,
                error_handling=sections.ErrorHandling(mask_exceptions=(AGENT_TIMEOUT_ERROR,)),
            ),
        )
    )
    recipes = {
        racks: replace(
            base.recipe,
            config=config,
            layout=replace(
                _big_mochi_layout(racks, batch_size),
                job_timeout_seconds=_BIG_MOCHI_JOB_HOURS * 3600,
                coordinator_timeout_hours=_BIG_MOCHI_COORDINATOR_HOURS,
            ),
        )
        for racks, batch_size in _BIG_MOCHI_BATCH_BY_RACKS.items()
    }
    return replace(
        base,
        tasks_input="optional",
        batch_mix=_BIG_MOCHI_BATCH_MIX,
        recipe=recipes[_BIG_MOCHI_DEFAULT_RACKS],
        rack_recipes=recipes,
    )


_BIG_MOCHI = _mochi_agentic_preset(
    _BIG_MOCHI_CORE,
    name=_BIG_MOCHI_CORE.name,
    limits=_AGENTIC_LIMITS,
    calibforge_session=_BIG_MOCHI_CALIBFORGE,
)

_RL_ABLATIONS_MOCHI_DEFAULT_NAME = "rl-ablations-mochi-default"
_RL_ABLATIONS_MOCHI_DEFAULT = _mochi_agentic_preset(
    _BIG_MOCHI_CORE,
    name=_RL_ABLATIONS_MOCHI_DEFAULT_NAME,
    limits=ROLLOUT_DEFAULT_LIMITS.merge(
        RecipePatch(
            environment=sections.Environment(
                task_sessions={"task_spec": {"task_machine": {"memory_mb": _MOCHI_TASK_MACHINE_MEMORY_MB}}}
            )
        )
    ),
)

MOCHI = ModelPresets(
    model="mochi",
    presets=(
        _BIG_MOCHI,
        _RL_ABLATIONS_MOCHI_DEFAULT,
        _SPEED_MEDIUM,
        _LEARNING_MEDIUM,
        _TRAIN_MEDIUM,
        _TRAIN_LONG,
        _TRAIN_LONG_3RACK,
        _levanter_preset("train-long-levanter", ONE_RACK),
        _levanter_preset("train-long-levanter-3rack", THREE_RACK),
        _ten_rack_levanter(),
        agentic_preset(_TRAIN_MEDIUM, name="train-medium-agentic", limits=_AGENTIC_LIMITS),
        _TRAIN_LONG_AGENTIC,
        agentic_preset(_TRAIN_LONG_3RACK, name="train-long-agentic-3rack", limits=_AGENTIC_LIMITS).with_updates(
            _AGENTIC_UPDATES
        ),
        # 72 * 32 * 8 prompt groups match the RL reference in issue #11337 (comment 7056588184).
        curriculum_preset(
            _TRAIN_LONG_AGENTIC.with_updates(72),
            name="train-long-agentic-curriculum",
            holdout=200,
            every=3,
            window=3,
        ),
    ),
    namespace="mochi-rl",
    default_export_marker=MODEL_MANIFEST_FILENAME,
)


def main() -> int:
    def sft_presets():
        # Load the SFT training dependencies only for --sft.
        from experiments.post_training.mochi_sft import MOCHI_SFT_PRESETS  # noqa: PLC0415

        return MOCHI_SFT_PRESETS

    forward_env = ("MARIN_TEMP_PREFIX",) if os.environ.get("MARIN_TEMP_PREFIX") else ()
    return rl.main(MOCHI, sft_presets=sft_presets, forward_env=forward_env)


if __name__ == "__main__":
    raise SystemExit(main())
