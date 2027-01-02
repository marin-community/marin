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
from rigging.task_errors import AGENT_TIMEOUT_ERROR, TRIAL_TIMEOUT_ERROR
from skyrlrecipe import ContextBudget, RecipePatch, sections
from skyrlrecipe.declared import EvaluationProfile
from skyrlrecipe.locality import RoleTopologyMode
from skyrlrecipe.sampling import EvalSamplingParams

from experiments.post_training import rl
from experiments.post_training.mochi_assets import (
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
from vendor.skyrl.marinskyrl.runtime_options import H3_ORTH_VLLM_WORKER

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
                num_inference_engines=4 * (racks - 1),
                inference_engine_data_parallel_size=16,
                inference_engine_expert_parallel_size=16,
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


def _mochi_agentic_preset(
    core: Preset,
    *,
    name: str,
    limits: RecipePatch,
    calibforge_session: _CalibforgeSession | None = None,
) -> Preset:
    base = agentic_preset(core, name=name, limits=limits)
    turn_limit = base.recipe.config.context_budget.max_turns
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
    config = base.recipe.config.merge(
        RecipePatch(
            environment=sections.Environment(task_sessions={"task_spec": task_spec}),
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
    calibforge_session=_CalibforgeSession(total_turn_timeout=45 * 60, attempt_timeout=60 * 60),
)

_SFT2_R13_NAME = "mochi-sft2-rl-r13"
_SFT2_R13_BASE = _mochi_agentic_preset(_BIG_MOCHI_CORE, name=_SFT2_R13_NAME, limits=_AGENTIC_LIMITS)
_SFT2_R13_RACKS = 4
_SFT2_R13_POLICY_NODES = 32
_SFT2_POLICY_URI = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/checkpoints/armD-pushpull-L46"
_SFT2_SYSTEMVERILOG_DATASETS = (
    "AI-Institute-BSC/SystemVerilog-RL-12k",
    *(
        f"s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.mode.graded.all.v{version}.parquet"
        for version in (14, 18, 19, 21, 24)
    ),
)
_SFT2_LEAN_DATASETS = ("GoedelLM:RL_dataset_V2/lean4_revision",)
_SFT2_155_DATASETS = (*_SFT2_SYSTEMVERILOG_DATASETS, *_SFT2_LEAN_DATASETS)
_SFT2_R13_GROUPS = {
    _CALIBFORGE_FAMILY: 10,
    "lean": 10,
    "polaris": 14,
    "reasoning_gym": 10,
    _SWE_REBENCH_FAMILY: 10,
    "systemverilog": 10,
}
_SFT2_R13_BATCH_SIZE = sum(_SFT2_R13_GROUPS.values())
_SFT2_R13_DISPATCH_BATCHES = 4
_SFT2_R13_IN_FLIGHT_GROUPS = 2 * _SFT2_R13_BATCH_SIZE
_SFT2_R13_TRIAL_TIMEOUT = 30 * 60
_SFT2_R13_DAYTONA_TTL_MINUTES = 60
_SFT2_R13_TURN_TIMEOUTS = {
    "model_turn_timeout": None,
    "tool_turn_timeout": None,
    "total_turn_timeout": None,
    "command_timeout": None,
    "verifier_timeout": None,
}
_SFT2_155_SESSION = {
    "max_turns": None,
    "max_total_tokens": None,
    "cleanup_timeout": 60,
}
_SFT2_155_TASK_MACHINE = {
    "cpus": 4,
    "memory_mb": 8192,
    "storage_mb": 10240,
    "gpus": 0,
    "network": "allow",
    "startup_timeout": None,
    "cleanup_timeout": 60,
}
_SFT2_155_SETTINGS = sections.Environment(
    task_sessions={
        "retry": {"exclude_exceptions": [TRIAL_TIMEOUT_ERROR]},
        "daytona": {"ttl_minutes": _SFT2_R13_DAYTONA_TTL_MINUTES},
        "session": _SFT2_R13_TURN_TIMEOUTS,
        "agent_harnesses": {
            "pi": {
                "version": "0.87.0",
                "thinking": "high",
                "thinking_format": "chat-template",
                "setup_timeout": None,
                "install": {
                    "node_url": "https://nodejs.org/dist/v22.24.0/node-v22.24.0-linux-x64.tar.xz",
                    "node_sha256": "d97f6cf3dcda8aac8401ffc168b0e6b6debb387a10816752e40e4bc88de33fa2",
                    "package": "@earendil-works/pi-coding-agent@0.87.0",
                    "version": "0.87.0",
                    "bundle": {
                        "uri": (
                            "s3://marin-us-east-08a/marin/users/benfeuer/sft2-rl-launch/2026.12.27.r9-155/pi/"
                            "a1c94411dba4daa95f9e9b81899457b89c773d77c41641c7612e66a371de88ce/marin-pi-bundle.tar.gz"
                        ),
                        "sha256": "a1c94411dba4daa95f9e9b81899457b89c773d77c41641c7612e66a371de88ce",
                    },
                },
            }
        },
        "deployment_by_dataset": {
            **{
                dataset: {
                    "order": ["daytona"],
                    "options": {"daytona": {"api_key_env": "DAYTONA_RL_API_KEY", "image_build": "snapshot"}},
                }
                for dataset in _SFT2_SYSTEMVERILOG_DATASETS
            },
            **{
                dataset: {
                    "order": ["daytona"],
                    "options": {"daytona": {"api_key_env": "DAYTONA_RL_API_KEY", "image_build": "snapshot"}},
                }
                for dataset in _SFT2_LEAN_DATASETS
            },
        },
        "task_spec": {
            "harness_by_dataset": {dataset: "pi" for dataset in _SFT2_155_DATASETS},
            "session": {**_SFT2_R13_TURN_TIMEOUTS, "attempt_timeout": _SFT2_R13_TRIAL_TIMEOUT},
            "task_machine": {"startup_timeout": None},
            "verifier_machine": {"startup_timeout": None},
            "task_machine_by_backend": {backend: {"startup_timeout": None} for backend in ("daytona", "local")},
            "by_dataset": {
                **{dataset: {"max_tokens": 32768} for dataset in _SFT2_155_DATASETS},
                "smartie-calibforge-rebuilt": {
                    "max_turns": _SFT2_R13_BASE.recipe.config.context_budget.max_turns,
                },
            },
            "by_family": {
                family: {
                    "session": _SFT2_155_SESSION,
                    "task_machine": _SFT2_155_TASK_MACHINE,
                    "verifier_machine": _SFT2_155_TASK_MACHINE,
                }
                for family in ("systemverilog", "lean")
            },
        },
    }
)
_SFT2_R13_LAYOUT = _SFT2_R13_BASE.recipe.layout
_SFT2_R13_TRAINING = _SFT2_R13_LAYOUT.workload
assert isinstance(_SFT2_R13_TRAINING, Training)
_SFT2_R13_RECIPE = replace(
    _SFT2_R13_BASE.recipe,
    layout=replace(
        _SFT2_R13_LAYOUT,
        name="mochi-sft2-rl-r13-4-rack",
        priority="batch",
        coordinator_timeout_hours=None,
        job_timeout_seconds=0,
        role_topology=None,
        workload=replace(
            _SFT2_R13_TRAINING,
            plan=replace(
                _SFT2_R13_TRAINING.plan,
                policy_num_nodes=_SFT2_R13_POLICY_NODES,
                train_batch_size=_SFT2_R13_BATCH_SIZE,
                policy_mini_batch_size=_SFT2_R13_BATCH_SIZE,
            ),
        ),
    ),
    config=_SFT2_R13_BASE.recipe.config.merge(
        RecipePatch(
            environment=_SFT2_155_SETTINGS,
            trajectory_runner=sections.TrajectoryRunner(
                command_timeout=None,
                rollout_workers=sections.RolloutWorkers(placement="spread", progress_timeout_seconds=None),
            ),
            trainer=sections.Trainer(
                algorithm=sections.Algorithm(group_admission=sections.GroupAdmission(stall_timeout="disabled")),
                rollout_buffer=sections.RolloutBuffer(
                    batch_policy="rolling",
                    dispatch_batches=_SFT2_R13_DISPATCH_BATCHES,
                    max_in_flight=_SFT2_R13_IN_FLIGHT_GROUPS,
                ),
                policy=sections.Policy(
                    megatron_config=sections.PolicyMegatronConfig(
                        offload_master_weights_during_backward=True,
                        trim_pinned_host_cache_after_update=True,
                    )
                ),
            ),
            generator=sections.Generator(
                apply_overlong_filtering=False,
                error_handling=sections.ErrorHandling(zero_exceptions=(TRIAL_TIMEOUT_ERROR,)),
                trajectory_reward_shaping=sections.TrajectoryRewardShaping(
                    enabled=True,
                    reasoning_span=sections.ReasoningSpan(penalty=0.0, target="marker"),
                    closure_compiler=sections.ClosureCompiler(
                        enabled=True,
                        markup_weight=0.25,
                        json_weight=0.25,
                        schema_weight=0.15,
                        stray_weight=0.10,
                        max_penalty=1.0,
                    ),
                ),
            ),
        )
    ),
)
_SFT2_R13 = replace(
    _SFT2_R13_BASE.with_updates(50),
    name=_SFT2_R13_NAME,
    model=replace(
        _MODEL,
        step=ArtifactStep.adopt(
            "models/mochi-sft2/step-404731-arm-d",
            "2026.12.29",
            _SFT2_POLICY_URI,
            read_only=True,
        ),
    ),
    default_export_marker="model.safetensors.index.json",
    tasks=task_set_ref(_SFT2_R13_NAME),
    tasks_input="forbidden",
    recipe=_SFT2_R13_RECIPE,
    rack_recipes={_SFT2_R13_RACKS: _SFT2_R13_RECIPE},
    batch_mix=BatchMix({family: Fraction(groups, _SFT2_R13_BATCH_SIZE) for family, groups in _SFT2_R13_GROUPS.items()}),
    checkpoint_every=1,
)


_SFT2_R14_NAME = "mochi-sft2-rl-r14"
_SFT2_H3_ORTH_POLICY_URI = (
    "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/exports/mochi-sft2-step404731-armH3-orth/hf"
)
_SFT2_R14_RECIPE = replace(
    _SFT2_R13_RECIPE,
    config=_SFT2_R13_RECIPE.config.merge(
        RecipePatch(
            trainer=sections.Trainer(
                policy=sections.Policy(
                    megatron_config=sections.PolicyMegatronConfig(transformer_config_kwargs={"grug_h3_orth": True})
                ),
                ref=sections.Ref(
                    megatron_config=sections.RefMegatronConfig(transformer_config_kwargs={"grug_h3_orth": True})
                ),
            ),
            generator=sections.Generator(
                engine_init_kwargs={
                    "worker_cls": H3_ORTH_VLLM_WORKER,
                },
            ),
        ),
    ),
)
_SFT2_R14 = replace(
    _SFT2_R13,
    name=_SFT2_R14_NAME,
    model=replace(
        _MODEL,
        step=ArtifactStep.adopt(
            "models/mochi-sft2/step-404731-arm-h3-orth",
            "2026.12.29",
            _SFT2_H3_ORTH_POLICY_URI,
            read_only=True,
        ),
    ),
    recipe=_SFT2_R14_RECIPE,
    rack_recipes={_SFT2_R13_RACKS: _SFT2_R14_RECIPE},
)


_SFT2_R15_NAME = "mochi-sft2-rl-r15"
_SFT2_R15_RECIPE = replace(
    _SFT2_R14_RECIPE,
    config=_SFT2_R14_RECIPE.config.merge(
        RecipePatch(
            generator=sections.Generator(
                error_handling=sections.ErrorHandling(mask_exceptions=(TRIAL_TIMEOUT_ERROR,), zero_exceptions=()),
                trajectory_reward_shaping=sections.TrajectoryRewardShaping(cap_length_stopped_rewards=True),
            )
        )
    ),
)
_SFT2_R15 = replace(
    _SFT2_R14,
    name=_SFT2_R15_NAME,
    recipe=_SFT2_R15_RECIPE,
    rack_recipes={_SFT2_R13_RACKS: _SFT2_R15_RECIPE},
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
        _SFT2_R13,
        _SFT2_R14,
        _SFT2_R15,
        _RL_ABLATIONS_MOCHI_DEFAULT,
        _SPEED_MEDIUM,
        _LEARNING_MEDIUM,
        _TRAIN_MEDIUM,
        _TRAIN_LONG,
        _TRAIN_LONG_3RACK,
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
