# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Dr. Doom online FTPO launch presets for Snowball-architecture checkpoints.

Parameterizes initial weights by ``--checkpoint-path`` so the same launch runs on
Packed Snowball (12-17), Arm A (long-context replay swap), or Arm B (10/05 EOT).
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from marin.execution.lazy import ArtifactStep
from marin.execution.lazy import run as run_artifacts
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

from experiments.models import ModelConfig, download_model
from experiments.post_training import rl
from experiments.post_training.rl_presets import (
    RL_TRAINING_BASE,
    STOP_TOKEN_IDS,
    BatchMix,
    Evaluation,
    Generation,
    Layout,
    ModelPresets,
    Preset,
    Recipe,
    Training,
)
from experiments.post_training.snowball_rl import MODEL_ID, MODEL_REVISION, SEED
from experiments.post_training.task_curation.selection import VALIDATION_FILENAME
from experiments.post_training.task_sets import task_set_ref

DEFAULT_CHECKPOINT_PATH = (
    "s3://marin-rno2a/marin/checkpoints/snowball/packed-snowball-262k-16node/2026.12.17.2/hf/step-654"
)
ARM_A_CHECKPOINT_PATH = "hf://open-athena/Marin-Snowball-67B-A2B-v0.2-SFT@d8bb05e65575df3270af16e842b883a6ec445ed7"
RENO_CLUSTER = "cw-rno2a"
MAX_PROMPT_TOKENS = 2048
MINIMUM_LOOP_OCCURRENCES = 8

_SMOKE_TASKS = task_set_ref("snowball-2k")
_ARM_A_MATH_TASKS = task_set_ref("arm-a-doom-math")
_ARM_A_MIXED_TASKS = task_set_ref("arm-a-doom-mixed")
_HELD_OUT = task_set_ref("eval-lite", "eval_lite")
_ARM_A_BATCH_MIX = BatchMix(
    {
        "math": Fraction(20, 64),
        "science": Fraction(16, 64),
        "instruction": Fraction(12, 64),
        "reasoning": Fraction(10, 64),
        "coding": Fraction(6, 64),
    }
)


_DEFAULT_CHECKPOINT_VERSION = "2026.12.19"


def adopt_snowball_checkpoint(
    checkpoint_path: str,
    *,
    name: str | None = None,
    version: str | None = None,
    default_version: str = _DEFAULT_CHECKPOINT_VERSION,
) -> ArtifactHfModel:
    """Wrap a Snowball-architecture checkpoint URI as an immutable RL model source.

    Accepts ``hf://<repo_id>@<revision>`` (materialized lazily via
    :func:`experiments.models.download_model`, where ``name`` and ``version`` must be
    omitted) or an object-store HF export URI (adopted with optional ``name`` and
    ``version``, defaulting to ``default_version``).
    """
    uri = checkpoint_path.rstrip("/")
    if uri.startswith("hf://"):
        if name is not None or version is not None:
            raise ValueError(
                "name and version are only supported for object-store checkpoint URIs; "
                "hf://<repo_id>@<revision> refs derive their artifact identity from the repo and revision"
            )
        repo_id, separator, revision = uri.removeprefix("hf://").partition("@")
        if not repo_id or not separator or not revision:
            raise ValueError(
                f"HuggingFace checkpoint path must have form 'hf://<repo_id>@<revision>', got: {checkpoint_path!r}"
            )
        return ArtifactHfModel(
            download_model(ModelConfig(hf_repo_id=repo_id, hf_revision=revision)),
            MODEL_ID,
            MODEL_REVISION,
            relative_path="",
        )
    digest = hashlib.sha256(uri.encode()).hexdigest()[:10]
    artifact_name = name or f"models/snowball-doom-init-{digest}"
    return ArtifactHfModel(
        ArtifactStep.adopt(artifact_name, version or default_version, uri, kind=LevanterCheckpoint),
        MODEL_ID,
        MODEL_REVISION,
        relative_path="",
    )


_DEFAULT_MODEL = adopt_snowball_checkpoint(
    DEFAULT_CHECKPOINT_PATH,
    name="models/packed-snowball-262k-16node-step654",
    version="2026.12.17.2",
)
_ARM_A_MODEL = adopt_snowball_checkpoint(ARM_A_CHECKPOINT_PATH)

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

_SMOKE_PLAN = SkyRLRolePlan(
    colocate_all=False,
    policy_num_nodes=4,
    policy_num_gpus_per_node=8,
    num_inference_engines=1,
    inference_engine_tensor_parallel_size=1,
    inference_engine_pipeline_parallel_size=1,
    inference_engine_data_parallel_size=8,
    inference_engine_expert_parallel_size=8,
    train_batch_size=32,
    policy_mini_batch_size=32,
    micro_train_batch_size_per_gpu=1,
    n_samples_per_prompt=1,
)

_FULL_PLAN = replace(
    _SMOKE_PLAN,
    train_batch_size=64,
    policy_mini_batch_size=64,
)

_MEGATRON_GEOMETRY = MegatronGeometry(
    tensor_model_parallel_size=1,
    pipeline_model_parallel_size=2,
    context_parallel_size=1,
    expert_model_parallel_size=16,
    expert_tensor_parallel_size=1,
)

_SMOKE_LAYOUT = Layout(
    name="doom-h100x40-batch",
    workload=Training(_SMOKE_PLAN),
    megatron=_MEGATRON_GEOMETRY,
    cluster=RENO_CLUSTER,
    host_memory="1800GB",
    gpu_variant="H100",
    host_cpu=32,
    host_disk="2TB",
    priority="batch",
    coordinator_timeout_hours=24,
    job_timeout_seconds=6 * 3600,
)

_FULL_LAYOUT = replace(
    _SMOKE_LAYOUT,
    name="doom-h100x40",
    workload=Training(_FULL_PLAN),
    priority="interactive",
    coordinator_timeout_hours=72,
    job_timeout_seconds=12 * 3600,
)

_EVAL_LAYOUT = replace(
    _SMOKE_LAYOUT,
    name="doom-eval-h100x8",
    workload=Generation(
        SkyRLGenerationPlan(
            gpus_per_node=8,
            num_inference_engines=1,
            inference_engine_tensor_parallel_size=1,
            inference_engine_pipeline_parallel_size=1,
            inference_engine_data_parallel_size=8,
            inference_engine_expert_parallel_size=8,
            n_samples_per_prompt=1,
        )
    ),
)


def _greedy_eval(
    name: str,
    budget: int,
    *,
    file: str = Path(VALIDATION_FILENAME).stem,
    source: str = "tasks",
    every: int | None = None,
    at_start: bool = False,
) -> Evaluation:
    return Evaluation(
        name=name,
        file=file,
        source=source,
        every=every,
        at_start=at_start,
        profile=EvaluationProfile(
            n_samples_per_prompt=1,
            sampling_params=EvalSamplingParams(
                temperature=0.0,
                top_p=1.0,
                top_k=-1,
                logprobs=None,
                ignore_eos=False,
                max_generate_length=budget,
                stop_token_ids=STOP_TOKEN_IDS,
                skip_special_tokens=False,
            ),
        ),
    )


def _ftpo_config(budget: int, lr: float, *, batch_size: int, cpu_offload: bool) -> RecipePatch:
    """Build Snowball #9691 FTPO configuration on current main."""
    patch = RL_TRAINING_BASE.merge(
        RecipePatch(
            config_groups=sections.ConfigGroups(algorithm_recipe="ftpo"),
            context_budget=ContextBudget(
                request_window_tokens=budget + MAX_PROMPT_TOKENS,
                max_new_tokens_per_turn=budget,
                max_turns=1,
            ),
            trainer=sections.Trainer(
                flash_attn=False,
                use_sample_packing=False,
                epochs=50,
                eval_batch_size=128,
                eval_before_train=False,
                project_name="snowball-doom-ftpo",
                update_epochs_per_batch=1,
                rollout_buffer=sections.RolloutBuffer(
                    max_staleness_steps=0,
                    batch_policy="full_batch",
                    max_in_flight=batch_size,
                ),
                algorithm=sections.Algorithm(
                    policy_loss_type="ftpo",
                    advantage_estimator="uniform",
                    group_advantage_min_size=None,
                    rloo_n_filter_zero_reward_groups=False,
                    advantage_batch_normalize=False,
                    loss_reduction="token_mean",
                    think_token_weight=1.0,
                    use_kl_loss=False,
                    use_kl_in_reward=False,
                    use_entropy_loss=False,
                    off_policy_correction="none",
                    dynamic_sampling=sections.DynamicSampling(type=None),
                    ftpo=sections.Ftpo(),
                ),
                policy=sections.Policy(
                    optimizer_config=sections.PolicyOptimizerConfig(
                        optimizer="AdamW",
                        lr=lr,
                        adam_betas=(0.9, 0.999),
                        weight_decay=0.0,
                        max_grad_norm=0.5,
                        scheduler="constant_with_warmup",
                        num_warmup_steps=0,
                    ),
                ),
            ),
            generator=sections.Generator(
                max_num_seqs=64,
                enable_prefix_caching=True,
                enable_chunked_prefill=True,
                enforce_eager=False,
                apply_overlong_filtering=False,
                sampling_params=sections.SamplingParams(
                    temperature=0.0,
                    top_p=1.0,
                    top_k=-1,
                    logprobs=32,
                    stop_token_ids=STOP_TOKEN_IDS,
                    skip_special_tokens=False,
                ),
                engine_init_kwargs={"logprobs_mode": "raw_logprobs"},
                trajectory_reward_shaping=sections.TrajectoryRewardShaping(
                    enabled=False,
                    loop=sections.Loop(
                        max_period_tokens=budget // MINIMUM_LOOP_OCCURRENCES,
                        tail_tokens=budget,
                        minimum_occurrences=MINIMUM_LOOP_OCCURRENCES,
                    ),
                ),
            ),
            trajectory_runner=sections.TrajectoryRunner(max_concurrent_tasks=batch_size),
            extra_env={"NCCL_BUFFSIZE": "1048576", "NCCL_MAX_CTAS": "4"},
        )
    )
    return patch.merge(_CPU_OPTIMIZER_OFFLOAD) if cpu_offload else patch


def _eval_config(budget: int) -> RecipePatch:
    return RL_TRAINING_BASE.merge(
        RecipePatch(
            context_budget=ContextBudget(
                request_window_tokens=budget + MAX_PROMPT_TOKENS,
                max_new_tokens_per_turn=budget,
                max_turns=1,
            ),
            trainer=sections.Trainer(
                flash_attn=False,
                use_sample_packing=False,
                logger=("console", "records"),
                project_name="snowball-doom-ftpo",
            ),
            generator=sections.Generator(
                max_num_seqs=64,
                enable_prefix_caching=True,
                enable_chunked_prefill=True,
                enforce_eager=False,
                sampling_params=sections.SamplingParams(
                    temperature=0.0,
                    top_p=1.0,
                    top_k=-1,
                    logprobs=0,
                    stop_token_ids=STOP_TOKEN_IDS,
                    skip_special_tokens=False,
                ),
            ),
            trajectory_runner=sections.TrajectoryRunner(max_concurrent_tasks=64),
        )
    )


_PRESETS = (
    Preset(
        name="doom-smoke",
        tasks=_SMOKE_TASKS,
        held_out_tasks=_HELD_OUT,
        model=_DEFAULT_MODEL,
        seed=SEED,
        sample_namespace="datasets/snowball-doom-ftpo",
        wandb_entity="marin-community",
        retention=SkyRLRetentionPolicy(resume_checkpoint_count=2),
        tasks_input="optional",
        accepts_init=True,
        checkpoints="latest",
        checkpoint_every=2,
        export="latest",
        temporary_output=True,
        updates=2,
        measured=range(1, 3),
        evaluations=(),
        recipe=Recipe(
            layout=_SMOKE_LAYOUT,
            fixed_reply_tokens=None,
            config=_ftpo_config(16384, 1e-6, batch_size=32, cpu_offload=False),
        ),
        budget="40 H100s (BATCH, cw-rno2a); 2 updates @ 16K + export",
    ),
    Preset(
        name="doom-math-16k",
        tasks=_ARM_A_MATH_TASKS,
        model=_ARM_A_MODEL,
        seed=SEED,
        sample_namespace="datasets/snowball-doom-ftpo",
        wandb_entity="marin-community",
        retention=SkyRLRetentionPolicy(resume_checkpoint_count=4),
        tasks_input="optional",
        accepts_init=True,
        checkpoints="latest",
        checkpoint_every=5,
        keep_every=5,
        export="latest",
        temporary_output=True,
        updates=15,
        measured=range(1, 16),
        evaluations=(_greedy_eval("math16k", 16384, file="validation", source="tasks", every=5, at_start=False),),
        recipe=Recipe(
            layout=_FULL_LAYOUT,
            fixed_reply_tokens=None,
            config=_ftpo_config(16384, 1e-6, batch_size=64, cpu_offload=False),
        ),
        budget="40 H100s (cw-rno2a); 15 math-only updates @ 16K, LR 1e-6",
    ),
    Preset(
        name="doom-mixed-16k",
        tasks=_ARM_A_MIXED_TASKS,
        batch_mix=_ARM_A_BATCH_MIX,
        model=_ARM_A_MODEL,
        seed=SEED,
        sample_namespace="datasets/snowball-doom-ftpo",
        wandb_entity="marin-community",
        retention=SkyRLRetentionPolicy(resume_checkpoint_count=4),
        tasks_input="optional",
        accepts_init=True,
        checkpoints="latest",
        checkpoint_every=5,
        keep_every=5,
        export="latest",
        temporary_output=True,
        updates=15,
        measured=range(1, 16),
        evaluations=(_greedy_eval("math16k", 16384, file="validation", source="tasks", every=5, at_start=False),),
        recipe=Recipe(
            layout=_FULL_LAYOUT,
            fixed_reply_tokens=None,
            config=_ftpo_config(16384, 1e-6, batch_size=64, cpu_offload=False),
        ),
        budget="40 H100s (cw-rno2a); 15 Arm-A mixed updates @ 16K, LR 1e-6",
    ),
    Preset(
        name="doom-long-32k",
        tasks=_ARM_A_MIXED_TASKS,
        batch_mix=_ARM_A_BATCH_MIX,
        model=_ARM_A_MODEL,
        seed=SEED,
        sample_namespace="datasets/snowball-doom-ftpo",
        wandb_entity="marin-community",
        retention=SkyRLRetentionPolicy(resume_checkpoint_count=4),
        tasks_input="optional",
        accepts_init=True,
        checkpoints="latest",
        checkpoint_every=1,
        keep_every=1,
        export="latest",
        temporary_output=True,
        updates=4,
        measured=range(1, 5),
        evaluations=(
            _greedy_eval("panel32k", 32768, file="panel32k", source="tasks", every=1, at_start=False),
            _greedy_eval("math16k", 16384, file="validation", source="tasks"),
        ),
        recipe=Recipe(
            layout=_FULL_LAYOUT,
            fixed_reply_tokens=None,
            config=_ftpo_config(32768, 2e-7, batch_size=64, cpu_offload=False),
        ),
        budget="40 H100s (cw-rno2a); 4 mixed updates @ 32K, LR 2e-7",
    ),
    Preset(
        name="doom-eval-32k",
        tasks=_ARM_A_MIXED_TASKS,
        model=_ARM_A_MODEL,
        seed=SEED,
        sample_namespace="datasets/snowball-doom-ftpo",
        wandb_entity="marin-community",
        retention=SkyRLRetentionPolicy(resume_checkpoint_count=1),
        tasks_input="optional",
        accepts_init=True,
        checkpoints="none",
        export="none",
        temporary_output=True,
        updates=0,
        measured=range(1),
        evaluations=(
            _greedy_eval("math16k", 16384, file="validation", source="tasks"),
            _greedy_eval("panel32k", 32768, file="panel32k", source="tasks"),
        ),
        recipe=Recipe(
            layout=_EVAL_LAYOUT,
            fixed_reply_tokens=None,
            config=_eval_config(32768),
            training_plan=_SMOKE_PLAN,
        ),
        budget="8 H100s (cw-rno2a); greedy math16k@16K + panel32k@32K loop audit",
    ),
)

SNOWBALL_DOOM = ModelPresets(
    model="snowball",
    presets=_PRESETS,
    namespace="snowdoom",
)


@dataclass(frozen=True)
class CheckpointCliArgs:
    checkpoint_path: str | None
    checkpoint_name: str | None
    checkpoint_version: str | None
    in_iris: bool
    remaining: list[str]


def extract_checkpoint_args(argv: list[str]) -> CheckpointCliArgs:
    """Strip --checkpoint-path / --checkpoint-name / --checkpoint-version / --in-iris before delegating."""
    checkpoint_path: str | None = None
    checkpoint_name: str | None = None
    checkpoint_version: str | None = None
    in_iris = False
    remaining: list[str] = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg == "--checkpoint-path" and index + 1 < len(argv):
            checkpoint_path = argv[index + 1]
            index += 2
        elif arg.startswith("--checkpoint-path="):
            checkpoint_path = arg.split("=", 1)[1]
            index += 1
        elif arg == "--checkpoint-name" and index + 1 < len(argv):
            checkpoint_name = argv[index + 1]
            index += 2
        elif arg.startswith("--checkpoint-name="):
            checkpoint_name = arg.split("=", 1)[1]
            index += 1
        elif arg == "--checkpoint-version" and index + 1 < len(argv):
            checkpoint_version = argv[index + 1]
            index += 2
        elif arg.startswith("--checkpoint-version="):
            checkpoint_version = arg.split("=", 1)[1]
            index += 1
        elif arg == "--in-iris":
            in_iris = True
            index += 1
        else:
            remaining.append(arg)
            index += 1
    return CheckpointCliArgs(
        checkpoint_path=checkpoint_path,
        checkpoint_name=checkpoint_name,
        checkpoint_version=checkpoint_version,
        in_iris=in_iris,
        remaining=remaining,
    )


_ALLOWED_PRIORITIES = frozenset({"interactive", "batch"})


def _run_in_iris(preset_name: str, init: ArtifactHfModel | None, *, priority: str | None = None) -> int:
    """Build and execute one preset graph directly inside an already-running Iris root job."""
    preset = SNOWBALL_DOOM.by_name[preset_name]
    if priority is not None:
        if priority.lower() not in _ALLOWED_PRIORITIES:
            raise ValueError(
                f"Priority {priority!r} is disallowed for #134 jobs; use one of {sorted(_ALLOWED_PRIORITIES)}"
            )
        preset = replace(
            preset, recipe=replace(preset.recipe, layout=replace(preset.recipe.layout, priority=priority.lower()))
        )
    built = rl.build_experiment(preset, table=SNOWBALL_DOOM, init=init, validate_plan=True)
    run_artifacts(*built.runs)
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    parsed = extract_checkpoint_args(raw)
    init = (
        adopt_snowball_checkpoint(
            parsed.checkpoint_path,
            name=parsed.checkpoint_name,
            version=parsed.checkpoint_version,
        )
        if parsed.checkpoint_path is not None
        else None
    )
    if parsed.in_iris:
        preset_name = "doom-smoke"
        priority: str | None = None
        for idx, token in enumerate(parsed.remaining):
            if token == "--preset" and idx + 1 < len(parsed.remaining):
                preset_name = parsed.remaining[idx + 1]
            elif token.startswith("--preset="):
                preset_name = token.split("=", 1)[1]
            elif token == "--priority" and idx + 1 < len(parsed.remaining):
                priority = parsed.remaining[idx + 1]
            elif token.startswith("--priority="):
                priority = token.split("=", 1)[1]
        return _run_in_iris(preset_name, init, priority=priority)
    sys.argv = [sys.argv[0], *parsed.remaining]
    return rl.main(SNOWBALL_DOOM, init=init)


if __name__ == "__main__":
    raise SystemExit(main())
