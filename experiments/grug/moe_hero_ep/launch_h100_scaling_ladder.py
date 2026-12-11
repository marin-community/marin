# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""H100 scaling ladder for the Grug MoE EP hero recipe.

The rungs keep the existing hero model, data, optimizer, and 791-token-per-active-parameter
scaling rules while mapping the expert and replica axes onto Hopper nodes. Every rung uses a global
sequence batch of 1024.

    size   H100 GPUs  EP per task  global batch  steps  tokens
    d512       8           8           1024        3930    16B
    d768      16           8           1024       11420    48B
    d1024     32           8           1024       30552   128B
    d1536     64           8           1024       90767   381B

Use ``--batch-size`` for one-off batch comparisons. The step count and compute-scaled optimizer are
recomputed from the override unless ``--num-steps`` is also set.

``--lce-phase`` continues a finished 4K rung through Mochi's long-context phases, scaled to the rung's
schedule: phase 1 trains at 16K (qk_mult 1.48) for 29.3% of the schedule, phase 2 at 65K (qk_mult 1.66)
for 4.7%, and phase 3 at 262K for 0.83%, the shares Mochi spent at each length. Tokens per step stay at the
4K batch's. The optimizer and data stages keep the rung's schedule; the steps past it run under a
``ScheduleExtension`` that moves the learning rate from the schedule's floor to 1% of peak, as Mochi's 262K
extension did. Phases 1 and 2 decay over their combined steps and so end at 1% of peak. Phase 3 extends
that decay through its own steps, so its rate starts at about 1.1% of peak and ends at 1%. Each phase
initializes from the previous stage's final checkpoint: phase 1 from the 4K run's, later phases from the
previous phase's.
The rungs train on simulated epochs, which levanter cannot combine with ``prior_context_phases``, so
phases 1 and 2 read their step's position in the re-chunked data without skipping the shuffle windows
earlier phases left unread. Phase 3 reads Mochi's long-context mix (cooldown weights, documents over 65K
upweighted 4x) and uses Mochi's 262K attention: qk_mult 1.66 with log scaling of global-layer queries from
65,536 visible keys. Every phase clips the global gradient norm at 1.0, as Mochi did from late in its 16K
phase onward.
"""

import dataclasses
from datetime import timedelta

import click
import jmp
from fray.cluster import ResourceConfig
from levanter.callbacks.profiler import ProfilerConfig
from levanter.callbacks.progress_watchdog import ProgressWatchdogConfig
from levanter.callbacks.watch import WatchConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from levanter.utils.mesh import MeshConfig
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from marin.experiment.namespacing import user_namespaced_name
from marin.training.training import checkpoint_resume_paths, temporary_checkpoint_base_path
from rigging.filesystem.storage_path import prefix_join

from experiments.datasets.paloma import paloma_datasets
from experiments.datasets.uncheatable import uncheatable_datasets
from experiments.grug.checkpointing import RESTORE_BARRIER_TIMEOUT
from experiments.grug.moe_hero_ep.harrier_length_stats import harrier_length_statistics
from experiments.grug.moe_hero_ep.harrier_long_context_mix import (
    LONG_CONTEXT_TAG,
    LONG_CONTEXT_THRESHOLD,
    harrier_long_context_data_config,
)
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import (
    HARRIER_MIX_2026_08_18_STORE,
    HARRIER_MIX_2026_08_18_TAG,
    SIMULATED_EPOCHING_MAX_FLOPS,
    harrier_mix_2026_08_18_data_config,
)
from experiments.grug.moe_hero_ep.hero_recipe import (
    DEFAULT_WANDB_PROJECT,
    HERO_MAX_GRAD_NORM,
    HERO_MIXED_PRECISION,
    HERO_TENSORSTORE_CACHE_BYTES,
    HeroThroughputResult,
    validate_model_split,
)
from experiments.grug.moe_hero_ep.heuristic import MoeHeuristic
from experiments.grug.moe_hero_ep.launch_scaling_ladder import TOKENS_PER_ACTIVE_PARAM
from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.grug.moe_hero_ep.optimizer import ScheduleExtension
from experiments.grug.moe_hero_ep.small_scale_abl_launch import (
    _EP_CAPACITY_FACTOR,
    SEQ_LEN,
    SMALL_SHAPES,
    SmallShape,
    _active_params,
    _small_model,
)
from experiments.grug.moe_hero_ep.train import (
    HERO_TERMINATION_GRACE_SECONDS,
    GrugEvalConfig,
    GrugRunConfig,
    GrugTrainerConfig,
    MasterParamMode,
    WatchMode,
    _compute_flops,
    grug_trainer_mesh_config,
    run_grug,
)
from experiments.marin_tokenizer import marin_tokenizer

H100_LADDER_SIZES = ("d512", "d768", "d1024", "d1536")
# The Paloma validation caches these rungs evaluated on. Reno's region bucket has only failed stubs of them and
# no raw Paloma, so pin the built caches (about 450 MB) rather than tokenizing under the run prefix.
PALOMA_CACHE_PREFIX = "s3://marin-us-east-02a/marin"
GLOBAL_BATCH_SIZE = 1024
QB_HIST_BINS = 10_000
WATCH_INTERVAL = 10
RESUME_SAVE_INTERVAL = timedelta(hours=1)
STEP_TIMEOUT = timedelta(minutes=15)
PROCESS_STALL_TIMEOUT = timedelta(hours=1)
STARTUP_TIMEOUT = timedelta(seconds=2 * RESTORE_BARRIER_TIMEOUT)
MAX_RETRIES_FAILURE = 3
MAX_TASK_FAILURES = 3


@dataclasses.dataclass(frozen=True)
class LogScaling:
    """Mochi's 262K query log scaling; see ``GrugModelConfig.log_scaling_n_floor``."""

    n_floor: int
    alpha: float
    power: float


@dataclasses.dataclass(frozen=True)
class LCEPhase:
    seq_len: int
    qk_mult: float
    schedule_share: float
    """Fraction of the rung's schedule spent at ``seq_len``."""
    log_scaling: LogScaling | None


# Mochi's 390,251-step schedule trained at 4K to step 257,553, at 16K to 372,000 and at 65K to the end. Its
# 262K extension then trained 3,240 steps past the schedule.
MOCHI_SCHEDULE_STEPS = 390_251
MOCHI_262K_EXTENSION_STEPS = 3_240
LCE_PHASES = (
    LCEPhase(
        seq_len=16_384,
        qk_mult=1.48,
        schedule_share=(372_000 - 257_553) / MOCHI_SCHEDULE_STEPS,
        log_scaling=None,
    ),
    LCEPhase(
        seq_len=65_536,
        qk_mult=1.66,
        schedule_share=(MOCHI_SCHEDULE_STEPS - 372_000) / MOCHI_SCHEDULE_STEPS,
        log_scaling=None,
    ),
    LCEPhase(
        seq_len=262_144,
        qk_mult=1.66,
        schedule_share=MOCHI_262K_EXTENSION_STEPS / MOCHI_SCHEDULE_STEPS,
        log_scaling=LogScaling(n_floor=65_536, alpha=0.1, power=2.0),
    ),
)
# Phases 1 and 2 share one learning rate decay; phase 3 extends it through its own steps.
LCE_SHARED_DECAY_PHASES = 2
# Mochi's 262K extension moved its learning rate from the schedule's floor to 1% of peak.
LCE_FINAL_LR_RATIO = 0.01


@dataclasses.dataclass(frozen=True)
class LCEContinuation:
    """Where an LCE phase sits past a rung's 4K schedule."""

    phase: LCEPhase
    start_step: int
    stop_step: int
    schedule_extension: ScheduleExtension


def final_checkpoint_path(run_root: str, step: int) -> str:
    """The permanent checkpoint a ladder run saves at its final ``step``."""
    return prefix_join(run_root, f"checkpoints/step-{step}")


def adopted_run(run_id: str, run_root: str) -> ArtifactStep[HeroThroughputResult]:
    """A finished run at ``run_root`` (``.../<name>/<version>``) that ``run_id`` starts from."""
    run_root = run_root.rstrip("/")
    version = run_root.rsplit("/", 1)[-1]
    return ArtifactStep.adopt(f"grug/{run_id}-init", version, run_root, kind=HeroThroughputResult, read_only=True)


def lce_continuation(schedule_steps: int, phase_number: int) -> LCEContinuation:
    """The ``phase_number``-th (1-based) LCE phase of a rung whose 4K schedule ran ``schedule_steps`` steps."""
    if not 1 <= phase_number <= len(LCE_PHASES):
        raise ValueError(f"phase_number must be in 1..{len(LCE_PHASES)}, got {phase_number}")
    phase_steps = [max(1, round(phase.schedule_share * schedule_steps)) for phase in LCE_PHASES]
    decay_steps = sum(phase_steps[: max(phase_number, LCE_SHARED_DECAY_PHASES)])
    return LCEContinuation(
        phase=LCE_PHASES[phase_number - 1],
        start_step=schedule_steps + sum(phase_steps[: phase_number - 1]),
        stop_step=schedule_steps + sum(phase_steps[:phase_number]),
        schedule_extension=ScheduleExtension(steps=decay_steps, final_lr_ratio=LCE_FINAL_LR_RATIO),
    )


@dataclasses.dataclass(frozen=True)
class H100LadderRung:
    shape: SmallShape
    gpus_per_task: int
    task_count: int

    @property
    def global_device_count(self) -> int:
        return self.gpus_per_task * self.task_count


def _h100_ladder_rung(size: str) -> H100LadderRung:
    if size == "d512":
        return H100LadderRung(SmallShape(512, 6, 4, 1, 1), gpus_per_task=8, task_count=1)
    if size == "d768":
        return H100LadderRung(SmallShape(768, 8, 6, 1, 1), gpus_per_task=8, task_count=2)
    if size == "d1024":
        return H100LadderRung(SMALL_SHAPES["d1024"], gpus_per_task=8, task_count=4)
    if size == "d1536":
        return H100LadderRung(SMALL_SHAPES["d1536"], gpus_per_task=8, task_count=8)
    raise ValueError(f"size must be one of {list(H100_LADDER_SIZES)}, got {size!r}")


def _h100_ladder_model(rung: H100LadderRung):
    return _small_model(
        rung.shape,
        _EP_CAPACITY_FACTOR,
        attention_implementation="gpu_fa4_cute",
        moe_implementation="fixed_pooled_wave_all_to_all",
        expert_chunks=1,
        seq_len=SEQ_LEN,
        num_experts=384,
        num_experts_per_token=8,
        intermediate_dim=None,
        latent_dim=None,
        pooled_transport_capacity_factor=_EP_CAPACITY_FACTOR,
        num_expert_waves=3,
        qb_use_histogram=True,
        qb_hist_bins=QB_HIST_BINS,
    )


@dataclasses.dataclass(frozen=True)
class LadderLayout:
    rung: H100LadderRung
    expert_axis_size: int
    batch_shards: int
    """Shards of the batch: every GPU outside the context axis."""


def ladder_layout(size: str, *, nodes: int | None, context_axis_size: int) -> LadderLayout:
    """``size`` on ``nodes`` 8-GPU nodes (default: the rung's own count), each sequence split over
    ``context_axis_size`` GPUs of a node and the rest of the node on the expert axis."""
    rung = _h100_ladder_rung(size)
    if nodes is not None:
        rung = dataclasses.replace(rung, task_count=nodes)
    if context_axis_size <= 0 or rung.gpus_per_task % context_axis_size:
        raise ValueError(f"context_axis_size must divide {rung.gpus_per_task} GPUs per node, got {context_axis_size}")
    return LadderLayout(
        rung=rung,
        expert_axis_size=rung.gpus_per_task // context_axis_size,
        batch_shards=rung.global_device_count // context_axis_size,
    )


def schedule_steps(model: GrugModelConfig, batch_size: int = GLOBAL_BATCH_SIZE) -> int:
    """Steps of a rung's 4K schedule: ``TOKENS_PER_ACTIVE_PARAM`` tokens per active parameter."""
    return max(1, round(TOKENS_PER_ACTIVE_PARAM * _active_params(model) / (batch_size * SEQ_LEN)))


def lce_model(model: GrugModelConfig, phase: LCEPhase) -> GrugModelConfig:
    """``model`` at ``phase``'s context length and attention scaling."""
    model = dataclasses.replace(model, max_seq_len=phase.seq_len, qk_mult=phase.qk_mult)
    if phase.log_scaling is None:
        return model
    return dataclasses.replace(
        model,
        log_scaling_n_floor=phase.log_scaling.n_floor,
        log_scaling_alpha=phase.log_scaling.alpha,
        log_scaling_power=phase.log_scaling.power,
    )


def build_h100_ladder_run(
    *,
    run_id: str,
    size: str,
    num_steps: int | None = None,
    batch_size: int = GLOBAL_BATCH_SIZE,
    checkpoint_every: int | None = None,
    wandb_project: str = DEFAULT_WANDB_PROJECT,
    version: str | None = None,
    lce_phase: int | None = None,
    initialize_from: ArtifactStep[HeroThroughputResult] | None = None,
    seed: int = 0,
    mixture_switch_fraction: float | None = None,
    nodes: int | None = None,
    context_axis_size: int = 1,
) -> ArtifactStep[HeroThroughputResult]:
    """Build one H100 scaling-ladder rung.

    The default step budget trains for ``TOKENS_PER_ACTIVE_PARAM`` tokens per active parameter.
    Narrow-rung evaluation runs every 5% of training. Permanent checkpoints default to the final
    step, with one rolling hourly checkpoint on region-local temporary storage for recovery.
    ``seed`` sets the trainer seed (initialization and, with ``data_seed`` unset, data order).
    ``mixture_switch_fraction`` moves the Harrier-to-September mixture switch; ``None`` keeps the hero's.
    ``nodes`` overrides the rung's 8-GPU node count (its replica axis); the global batch is unchanged.
    ``context_axis_size`` splits each sequence over that many GPUs of a node, leaving the rest of the node
    to the expert axis, so each batch shard holds that many times more sequences.

    ``lce_phase`` (1 to 3) instead continues the rung past its 4K schedule through that long-context
    phase (see ``lce_continuation``), starting from the final checkpoint of ``initialize_from``, the
    previous stage's run. It evaluates four times per phase at the phase's context length.
    """
    if (lce_phase is None) != (initialize_from is None):
        raise ValueError("lce_phase and initialize_from must be set together")
    if not run_id.strip():
        raise ValueError("run_id must not be empty")
    if not wandb_project.strip():
        raise ValueError("wandb_project must not be empty")
    if checkpoint_every is not None and checkpoint_every <= 0:
        raise ValueError(f"checkpoint_every must be positive, got {checkpoint_every}")

    layout = ladder_layout(size, nodes=nodes, context_axis_size=context_axis_size)
    rung, expert_axis_size, batch_shards = layout.rung, layout.expert_axis_size, layout.batch_shards
    model = _h100_ladder_model(rung)
    if batch_size <= 0 or batch_size % batch_shards != 0:
        raise ValueError(f"batch_size must be positive and divisible by {batch_shards} batch shards, got {batch_size}")

    global_tokens_per_step = batch_size * SEQ_LEN
    if num_steps is None:
        num_steps = schedule_steps(model, batch_size)
    elif num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")

    # The 4K schedule's FLOPs decide simulated epoching, so a continuation reads the same data stages.
    flops_per_example, _ = _compute_flops(model_config=model)
    run_flops = flops_per_example * batch_size * num_steps
    steps_per_eval = max(1, round(num_steps / 20))
    keep_permanent = None if checkpoint_every is None else [{"every": checkpoint_every}]
    # The optimizer is sized from the 4K schedule in every phase, so a continuation keeps its hyperparameters.
    optimizer = dataclasses.replace(
        MoeHeuristic().build_optimizer_config(
            num_train_steps=num_steps,
            batch_size=batch_size,
            hidden_dim=model.hidden_dim,
            seq_len=SEQ_LEN,
        ),
        use_syrk=True,
    )
    train_batch_size = batch_size
    stop_step = num_steps
    max_grad_norm = None
    length_statistics = None
    long_context_start_step = None
    initialize_from_step = None
    if lce_phase is not None:
        continuation = lce_continuation(num_steps, lce_phase)
        initialize_from_step = continuation.start_step
        phase = continuation.phase
        model = lce_model(model, phase)
        if phase.seq_len > LONG_CONTEXT_THRESHOLD:
            length_statistics = harrier_length_statistics()
            long_context_start_step = continuation.start_step
        train_batch_size = global_tokens_per_step // phase.seq_len
        if train_batch_size % batch_shards:
            raise ValueError(f"{phase.seq_len}-token batch {train_batch_size} must divide {batch_shards} batch shards")
        optimizer = dataclasses.replace(optimizer, schedule_extension=continuation.schedule_extension)
        stop_step = continuation.stop_step
        max_grad_norm = HERO_MAX_GRAD_NORM
        steps_per_eval = max(1, round((stop_step - continuation.start_step) / 4))
    validate_model_split(model, context_axis_size=context_axis_size, expert_axis_size=expert_axis_size)
    grug_trainer = GrugTrainerConfig(
        data_seed=None,
        log_every=1,
        ema_beta=None,
        z_loss_weight=1e-4,
        offload_opt_state=True,
        master_param_mode=MasterParamMode.FP32_PINNED_HOST,
        watch_mode=WatchMode.INLINE,
        save_checkpoints=True,
        expert_axis_size=expert_axis_size,
        context_axis_size=context_axis_size,
        replica_axis_size=rung.task_count,
        max_grad_norm=max_grad_norm,
        sharding_dump_path=None,
    )
    train_resources = ResourceConfig.with_gpu(
        "H100",
        count=rung.gpus_per_task,
        cpu=32,
        ram="600g",
        disk="900g",
        replicas=rung.task_count,
    )
    name = f"grug/{run_id}"
    version = resolve_version(name, version)
    validation = [
        *paloma_datasets(tokenizer=marin_tokenizer, pin_prefix=PALOMA_CACHE_PREFIX).values(),
        *uncheatable_datasets(tokenizer=marin_tokenizer).values(),
    ]
    switch = {} if mixture_switch_fraction is None else {"mixture_switch_fraction": mixture_switch_fraction}

    def build_config(ctx: StepContext) -> GrugRunConfig:
        permanent_checkpoint_path = prefix_join(ctx.output_path, "checkpoints")
        temporary_checkpoint_path = temporary_checkpoint_base_path(ctx.output_path)
        load_checkpoint_path = checkpoint_resume_paths(ctx.output_path)
        if initialize_from is not None:
            load_checkpoint_path.append(final_checkpoint_path(ctx.artifact_path(initialize_from), initialize_from_step))
        trainer = TrainerConfig(
            id=run_id,
            seed=seed,
            train_batch_size=train_batch_size,
            num_train_steps=num_steps,
            profiler=ProfilerConfig(enabled=False),
            mp=jmp.get_policy(HERO_MIXED_PRECISION),
            tracker=WandbConfig(
                save_code=False,
                entity="marin-community",
                project=wandb_project,
                tags=[
                    "grug",
                    "moe",
                    "hero",
                    "ep",
                    "scaling-ladder",
                    "h100",
                    f"shape-{size}",
                    f"h100-nodes-{rung.task_count}",
                    f"ep{expert_axis_size}",
                    f"cp{context_axis_size}",
                    f"ctx-{model.max_seq_len}",
                    HARRIER_MIX_2026_08_18_TAG,
                    *([LONG_CONTEXT_TAG] if length_statistics is not None else []),
                ],
                group="moe-hero-ep-h100-scaling-ladder",
                name=run_id,
                replicate_path=ctx.output_path,
            ),
            watch=WatchConfig(interval=WATCH_INTERVAL),
            progress_watchdog=ProgressWatchdogConfig(
                step_timeout=STEP_TIMEOUT,
                process_timeout=PROCESS_STALL_TIMEOUT,
                startup_timeout=STARTUP_TIMEOUT,
            ),
            # Context shards hold no separate batch rows, so the batch count excludes them.
            mesh=grug_trainer_mesh_config(context_axis_size) if context_axis_size > 1 else MeshConfig(),
            use_explicit_mesh_axes=True,
            require_accelerator=True,
            allow_nondivisible_batch_size=False,
            load_checkpoint_path=load_checkpoint_path,
            # A continuation must start from a checkpoint: its own resume checkpoint or the one it initializes from.
            load_checkpoint=True if initialize_from is not None else None,
            checkpointer=CheckpointerConfig(
                base_path=permanent_checkpoint_path,
                temporary_base_path=temporary_checkpoint_path,
                save_interval=RESUME_SAVE_INTERVAL,
                keep=keep_permanent,
                append_run_id_to_base_path=False,
                delete_old_temp_checkpoints=True,
                keep_last_temporary_checkpoints=1,
            ),
        )
        return GrugRunConfig(
            model=model,
            termination_grace_seconds=None if ctx.is_fingerprint else HERO_TERMINATION_GRACE_SECONDS,
            data=(
                harrier_long_context_data_config(
                    ctx=ctx,
                    start_step=long_context_start_step,
                    max_seq_len=model.max_seq_len,
                    validation=validation,
                    stats_path=ctx.artifact_path(length_statistics),
                )
                if length_statistics is not None
                else harrier_mix_2026_08_18_data_config(
                    ctx=ctx,
                    total_steps=num_steps,
                    batch_size=train_batch_size,
                    max_seq_len=model.max_seq_len,
                    enable_simulated_epoching=run_flops <= SIMULATED_EPOCHING_MAX_FLOPS,
                    validation=validation,
                    **switch,
                )
            ),
            resources=ctx.runtime_arg("train_resources"),
            tensorstore_cache_bytes=HERO_TENSORSTORE_CACHE_BYTES,
            optimizer=optimizer,
            trainer=dataclasses.replace(grug_trainer, trainer=trainer),
            eval=GrugEvalConfig(
                steps_per_eval=steps_per_eval,
                eval_batch_size=batch_shards,
                eval_ema=False,
                compute_bpb=True,
                dropless_eval=True,
                dropless_eval_moe_implementation="sonic",
            ),
            stop_after_steps=stop_step,
            processes_per_task=rung.gpus_per_task,
            max_retries_failure=MAX_RETRIES_FAILURE,
            max_task_failures=MAX_TASK_FAILURES,
        )

    return ArtifactStep(
        name=user_namespaced_name(name, version),
        version=version,
        artifact_type=HeroThroughputResult,
        run=run_grug,
        build_config=build_config,
        deps=(
            HARRIER_MIX_2026_08_18_STORE,
            *validation,
            *((length_statistics,) if length_statistics is not None else ()),
            *((initialize_from,) if initialize_from is not None else ()),
        ),
        runtime_args={"train_resources": train_resources},
    )


@click.command()
@click.option("--run-id", required=True, help="Run identifier for artifact and W&B names.")
@click.option("--size", required=True, type=click.Choice(H100_LADDER_SIZES), help="H100 ladder rung width.")
@click.option(
    "--num-steps",
    type=click.IntRange(min=1),
    default=None,
    help="Training steps. Default trains 791 tokens per active parameter at the rung's batch.",
)
@click.option(
    "--batch-size",
    type=click.IntRange(min=1),
    default=GLOBAL_BATCH_SIZE,
    show_default=True,
    help="Global sequence batch.",
)
@click.option(
    "--checkpoint-every",
    type=click.IntRange(min=1),
    default=None,
    help="Keep a permanent checkpoint every N steps. Default keeps only the final checkpoint.",
)
@click.option(
    "--wandb-project",
    envvar="WANDB_PROJECT",
    default=DEFAULT_WANDB_PROJECT,
    show_default=True,
    help="W&B project for the run.",
)
@click.option(
    "--lce-phase",
    type=click.IntRange(min=1, max=len(LCE_PHASES)),
    default=None,
    help="Continue the finished 4K rung through this long-context phase: 1 is 16K, 2 is 65K, 3 is 262K.",
)
@click.option(
    "--initialize-from-run",
    default=None,
    help="Output root of the run an LCE phase starts from: the rung's 4K run, or the previous phase's run.",
)
@click.option("--seed", type=int, default=0, show_default=True, help="Trainer seed.")
@click.option(
    "--nodes",
    type=click.IntRange(min=1),
    default=None,
    help="8-GPU nodes (replica axis). Default: the rung's own count. The global batch is unchanged.",
)
@click.option(
    "--context-axis-size",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="GPUs per node each sequence is split over; the rest of the node is the expert axis.",
)
@click.option(
    "--mixture-switch-fraction",
    type=click.FloatRange(min=0.0, max=1.0, min_open=True, max_open=True),
    default=None,
    help="Fraction of training at which Harrier switches to the main mixture. Default: the hero's 108000/390251.",
)
@build_options
def main(
    run_id: str,
    size: str,
    num_steps: int | None,
    batch_size: int,
    checkpoint_every: int | None,
    wandb_project: str,
    lce_phase: int | None,
    initialize_from_run: str | None,
    seed: int,
    mixture_switch_fraction: float | None,
    nodes: int | None,
    context_axis_size: int,
) -> ArtifactStep[HeroThroughputResult]:
    return build_h100_ladder_run(
        run_id=run_id,
        size=size,
        num_steps=num_steps,
        batch_size=batch_size,
        checkpoint_every=checkpoint_every,
        wandb_project=wandb_project,
        lce_phase=lce_phase,
        initialize_from=None if initialize_from_run is None else adopted_run(run_id, initialize_from_run),
        seed=seed,
        mixture_switch_fraction=mixture_switch_fraction,
        nodes=nodes,
        context_axis_size=context_axis_size,
    )


if __name__ == "__main__":
    main()
