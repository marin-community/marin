# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Small scaling ladder for the Grug MoE EP hero recipe.

The rungs keep the existing hero model, data, optimizer, and 791-token-per-active-parameter
scaling rules. Every rung uses a global sequence batch of 1024 and splits its experts over groups of
``LADDER_EXPERT_GROUP_GPUS`` GPUs, replicated across groups: one 8-GPU H100 node, or two 4-GPU GB200 nodes
of one NVLink domain for d2048.

    size   GPUs         EP   global batch  steps    tokens
    d512     8 H100      8       1024        3930     16B
    d768    16 H100      8       1024       11420     48B
    d1024   32 H100      8       1024       30552    128B
    d1536   64 H100      8       1024       90767    381B
    d2048   64 GB200     8       1024      220788    926B

Use ``--batch-size`` for one-off batch comparisons. The step count and compute-scaled optimizer are
recomputed from the override unless ``--num-steps`` is also set.

Later stages of a rung (``launch_small_ladder_lce.py``, ``launch_small_ladder_sft.py``) keep this schedule's
optimizer and data stages.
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
from experiments.grug.moe_hero_ep.harrier_long_context_mix import LONG_CONTEXT_TAG, harrier_long_context_data_config
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import (
    HARRIER_MIX_2026_08_18_STORE,
    HARRIER_MIX_2026_08_18_TAG,
    SIMULATED_EPOCHING_MAX_FLOPS,
    harrier_mix_2026_08_18_data_config,
)
from experiments.grug.moe_hero_ep.hero_recipe import (
    DEFAULT_WANDB_PROJECT,
    HERO_GPUS_PER_NODE,
    HERO_MIXED_PRECISION,
    HERO_NODE_CPU,
    HERO_NODE_DISK,
    HERO_NODE_RAM,
    HERO_TENSORSTORE_CACHE_BYTES,
    HeroThroughputResult,
    validate_model_split,
)
from experiments.grug.moe_hero_ep.heuristic import MoeHeuristic
from experiments.grug.moe_hero_ep.launch_scaling_ladder import TOKENS_PER_ACTIVE_PARAM
from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig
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

LADDER_SIZES = ("d512", "d768", "d1024", "d1536", "d2048")
GLOBAL_BATCH_SIZE = 1024
# GPUs that split one replica's experts and sequences, the same on every rung, so each rung's pooled-wave
# sender cells, which shrink with the expert axis, match.
LADDER_EXPERT_GROUP_GPUS = 8
QB_HIST_BINS = 10_000
WATCH_INTERVAL = 10
RESUME_SAVE_INTERVAL = timedelta(hours=1)
# d2048 fills spare GB200 capacity at batch priority, where any higher band preempts it.
PREEMPTIBLE_RESUME_SAVE_INTERVAL = timedelta(minutes=20)
STEP_TIMEOUT = timedelta(minutes=15)
PROCESS_STALL_TIMEOUT = timedelta(hours=1)
STARTUP_TIMEOUT = timedelta(seconds=2 * RESTORE_BARRIER_TIMEOUT)
MAX_RETRIES_FAILURE = 3
MAX_TASK_FAILURES = 3


def final_checkpoint_path(run_root: str, step: int) -> str:
    """The permanent checkpoint a ladder run saves at its final ``step``."""
    return prefix_join(run_root, f"checkpoints/step-{step}")


@dataclasses.dataclass(frozen=True)
class LadderNode:
    """The machine one task of a rung runs on."""

    variant: str
    gpus: int
    cpu: int
    ram: str
    disk: str


H100_NODE = LadderNode("H100", gpus=8, cpu=32, ram="600g", disk="900g")
GB200_NODE = LadderNode("GB200", gpus=HERO_GPUS_PER_NODE, cpu=HERO_NODE_CPU, ram=HERO_NODE_RAM, disk=HERO_NODE_DISK)


@dataclasses.dataclass(frozen=True)
class LadderRung:
    shape: SmallShape
    node: LadderNode
    task_count: int
    resume_save_interval: timedelta

    @property
    def gpus_per_task(self) -> int:
        return self.node.gpus

    @property
    def global_device_count(self) -> int:
        return self.gpus_per_task * self.task_count


def _ladder_rung(size: str) -> LadderRung:
    if size == "d512":
        return LadderRung(
            SmallShape(512, 6, 4, 1, 1), H100_NODE, task_count=1, resume_save_interval=RESUME_SAVE_INTERVAL
        )
    if size == "d768":
        return LadderRung(
            SmallShape(768, 8, 6, 1, 1), H100_NODE, task_count=2, resume_save_interval=RESUME_SAVE_INTERVAL
        )
    if size == "d1024":
        return LadderRung(SMALL_SHAPES["d1024"], H100_NODE, task_count=4, resume_save_interval=RESUME_SAVE_INTERVAL)
    if size == "d1536":
        return LadderRung(SMALL_SHAPES["d1536"], H100_NODE, task_count=8, resume_save_interval=RESUME_SAVE_INTERVAL)
    if size == "d2048":
        return LadderRung(
            SMALL_SHAPES["d2048"], GB200_NODE, task_count=16, resume_save_interval=PREEMPTIBLE_RESUME_SAVE_INTERVAL
        )
    raise ValueError(f"size must be one of {list(LADDER_SIZES)}, got {size!r}")


def ladder_resources(rung: LadderRung) -> ResourceConfig:
    """One task per node of ``rung``."""
    node = rung.node
    return ResourceConfig.with_gpu(
        node.variant, count=node.gpus, cpu=node.cpu, ram=node.ram, disk=node.disk, replicas=rung.task_count
    )


def _ladder_model(rung: LadderRung):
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
    rung: LadderRung
    expert_axis_size: int
    replica_axis_size: int
    batch_shards: int
    """Shards of the batch: every GPU outside the context axis."""


def ladder_layout(size: str, *, nodes: int | None, context_axis_size: int) -> LadderLayout:
    """``size`` on ``nodes`` nodes (default: the rung's own count), in replicas of ``LADDER_EXPERT_GROUP_GPUS``
    GPUs, each sequence split over ``context_axis_size`` GPUs of a replica and the rest on the expert axis."""
    rung = _ladder_rung(size)
    if nodes is not None:
        rung = dataclasses.replace(rung, task_count=nodes)
    if context_axis_size <= 0 or LADDER_EXPERT_GROUP_GPUS % context_axis_size:
        raise ValueError(
            f"context_axis_size must divide the {LADDER_EXPERT_GROUP_GPUS} GPUs of a replica, got {context_axis_size}"
        )
    if rung.global_device_count % LADDER_EXPERT_GROUP_GPUS:
        raise ValueError(
            f"{rung.task_count} nodes of {rung.gpus_per_task} GPUs do not form whole replicas of "
            f"{LADDER_EXPERT_GROUP_GPUS} GPUs"
        )
    return LadderLayout(
        rung=rung,
        expert_axis_size=LADDER_EXPERT_GROUP_GPUS // context_axis_size,
        replica_axis_size=rung.global_device_count // LADDER_EXPERT_GROUP_GPUS,
        batch_shards=rung.global_device_count // context_axis_size,
    )


@dataclasses.dataclass(frozen=True)
class LadderSchedule:
    """A rung's 4K schedule. It sizes the optimizer and the data stages of every stage of the rung."""

    model: GrugModelConfig
    """The rung's model at 4K context."""
    batch_size: int
    steps: int
    optimizer: GrugMoeMuonHConfig
    simulated_epoching: bool

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * SEQ_LEN


def ladder_schedule(
    rung: LadderRung, *, batch_size: int = GLOBAL_BATCH_SIZE, num_steps: int | None = None
) -> LadderSchedule:
    """``rung``'s 4K schedule: ``TOKENS_PER_ACTIVE_PARAM`` tokens per active parameter unless ``num_steps`` is set."""
    model = _ladder_model(rung)
    if num_steps is None:
        # The token budget grows with the model, and the step count is that budget at this batch.
        training_tokens = TOKENS_PER_ACTIVE_PARAM * _active_params(model)
        tokens_per_step = batch_size * SEQ_LEN
        num_steps = max(1, round(training_tokens / tokens_per_step))
    elif num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    flops_per_example, _ = _compute_flops(model_config=model)
    optimizer = dataclasses.replace(
        MoeHeuristic().build_optimizer_config(
            num_train_steps=num_steps,
            batch_size=batch_size,
            hidden_dim=model.hidden_dim,
            seq_len=SEQ_LEN,
        ),
        use_syrk=True,
    )
    return LadderSchedule(
        model=model,
        batch_size=batch_size,
        steps=num_steps,
        optimizer=optimizer,
        simulated_epoching=flops_per_example * batch_size * num_steps <= SIMULATED_EPOCHING_MAX_FLOPS,
    )


@dataclasses.dataclass(frozen=True)
class InitialCheckpoint:
    """The final checkpoint of an earlier stage's run."""

    run: ArtifactStep[HeroThroughputResult]
    step: int


@dataclasses.dataclass(frozen=True)
class LadderStage:
    """What one training stage of a rung runs on top of the rung's 4K schedule."""

    model: GrugModelConfig
    optimizer: GrugMoeMuonHConfig
    train_batch_size: int
    stop_step: int
    steps_per_eval: int
    max_grad_norm: float | None
    initialize_from: InitialCheckpoint | None
    long_context_start_step: int | None
    """Set to read the Harrier long-context mix from this step instead of the rung's data stages."""


def build_ladder_stage_run(
    *,
    run_id: str,
    size: str,
    layout: LadderLayout,
    context_axis_size: int,
    schedule: LadderSchedule,
    stage: LadderStage,
    seed: int,
    mixture_switch_fraction: float | None,
    checkpoint_every: int | None,
    wandb_project: str,
    version: str | None,
) -> ArtifactStep[HeroThroughputResult]:
    """Build the training run of one ``stage`` of the rung ``size``.

    Permanent checkpoints default to the final step, with one rolling checkpoint every
    ``rung.resume_save_interval`` on region-local temporary storage for recovery. ``seed`` sets the trainer
    seed (initialization and data order).
    ``mixture_switch_fraction`` moves the Harrier-to-September mixture switch; ``None`` keeps the hero's.
    """
    if not run_id.strip():
        raise ValueError("run_id must not be empty")
    if not wandb_project.strip():
        raise ValueError("wandb_project must not be empty")
    if checkpoint_every is not None and checkpoint_every <= 0:
        raise ValueError(f"checkpoint_every must be positive, got {checkpoint_every}")
    rung, expert_axis_size, batch_shards = layout.rung, layout.expert_axis_size, layout.batch_shards
    model = stage.model
    if stage.train_batch_size <= 0 or stage.train_batch_size % batch_shards:
        raise ValueError(
            f"batch {stage.train_batch_size} at {model.max_seq_len} tokens must be positive and divisible by "
            f"{batch_shards} batch shards"
        )
    validate_model_split(model, context_axis_size=context_axis_size, expert_axis_size=expert_axis_size)
    keep_permanent = None if checkpoint_every is None else [{"every": checkpoint_every}]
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
        replica_axis_size=layout.replica_axis_size,
        max_grad_norm=stage.max_grad_norm,
        sharding_dump_path=None,
    )
    train_resources = ladder_resources(rung)
    name = f"grug/{run_id}"
    version = resolve_version(name, version)
    validation = [
        *paloma_datasets(tokenizer=marin_tokenizer).values(),
        *uncheatable_datasets(tokenizer=marin_tokenizer).values(),
    ]
    switch = {} if mixture_switch_fraction is None else {"mixture_switch_fraction": mixture_switch_fraction}
    initial = stage.initialize_from
    length_statistics = harrier_length_statistics() if stage.long_context_start_step is not None else None

    def build_config(ctx: StepContext) -> GrugRunConfig:
        permanent_checkpoint_path = prefix_join(ctx.output_path, "checkpoints")
        temporary_checkpoint_path = temporary_checkpoint_base_path(ctx.output_path)
        load_checkpoint_path = checkpoint_resume_paths(ctx.output_path)
        if initial is not None:
            load_checkpoint_path.append(final_checkpoint_path(ctx.artifact_path(initial.run), initial.step))
        trainer = TrainerConfig(
            id=run_id,
            seed=seed,
            train_batch_size=stage.train_batch_size,
            num_train_steps=schedule.steps,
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
                    rung.node.variant.lower(),
                    f"shape-{size}",
                    f"{rung.node.variant.lower()}-nodes-{rung.task_count}",
                    f"ep{expert_axis_size}",
                    f"cp{context_axis_size}",
                    f"ctx-{model.max_seq_len}",
                    HARRIER_MIX_2026_08_18_TAG,
                    *([LONG_CONTEXT_TAG] if length_statistics is not None else []),
                ],
                # The W&B group of the ladder's earlier H100 runs, kept so every rung's runs group together.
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
            # A later stage must start from a checkpoint: its own resume checkpoint or the one it initializes from.
            load_checkpoint=True if initial is not None else None,
            checkpointer=CheckpointerConfig(
                base_path=permanent_checkpoint_path,
                temporary_base_path=temporary_checkpoint_path,
                save_interval=rung.resume_save_interval,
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
                    start_step=stage.long_context_start_step,
                    max_seq_len=model.max_seq_len,
                    validation=validation,
                    stats_path=ctx.artifact_path(length_statistics),
                )
                if length_statistics is not None
                else harrier_mix_2026_08_18_data_config(
                    ctx=ctx,
                    total_steps=schedule.steps,
                    batch_size=stage.train_batch_size,
                    max_seq_len=model.max_seq_len,
                    enable_simulated_epoching=schedule.simulated_epoching,
                    validation=validation,
                    **switch,
                )
            ),
            resources=ctx.runtime_arg("train_resources"),
            tensorstore_cache_bytes=HERO_TENSORSTORE_CACHE_BYTES,
            optimizer=stage.optimizer,
            trainer=dataclasses.replace(grug_trainer, trainer=trainer),
            eval=GrugEvalConfig(
                steps_per_eval=stage.steps_per_eval,
                eval_batch_size=batch_shards,
                eval_ema=False,
                compute_bpb=True,
                dropless_eval=True,
                dropless_eval_moe_implementation="sonic",
            ),
            stop_after_steps=stage.stop_step,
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
            *((initial.run,) if initial is not None else ()),
        ),
        runtime_args={"train_resources": train_resources},
    )


def build_small_ladder_run(
    *,
    run_id: str,
    size: str,
    num_steps: int | None = None,
    batch_size: int = GLOBAL_BATCH_SIZE,
    checkpoint_every: int | None = None,
    wandb_project: str = DEFAULT_WANDB_PROJECT,
    version: str | None = None,
    seed: int = 0,
    mixture_switch_fraction: float | None = None,
) -> ArtifactStep[HeroThroughputResult]:
    """Build one scaling-ladder rung's 4K pretraining run.

    The default step budget trains for ``TOKENS_PER_ACTIVE_PARAM`` tokens per active parameter.
    Narrow-rung evaluation runs every 5% of training. The rung trains on its own node count with every GPU
    of a replica on the expert axis. See ``build_ladder_stage_run`` for the other options.
    """
    context_axis_size = 1
    layout = ladder_layout(size, nodes=None, context_axis_size=context_axis_size)
    schedule = ladder_schedule(layout.rung, batch_size=batch_size, num_steps=num_steps)
    stage = LadderStage(
        model=schedule.model,
        optimizer=schedule.optimizer,
        train_batch_size=batch_size,
        stop_step=schedule.steps,
        steps_per_eval=max(1, round(schedule.steps / 20)),
        max_grad_norm=None,
        initialize_from=None,
        long_context_start_step=None,
    )
    return build_ladder_stage_run(
        run_id=run_id,
        size=size,
        layout=layout,
        context_axis_size=context_axis_size,
        schedule=schedule,
        stage=stage,
        seed=seed,
        mixture_switch_fraction=mixture_switch_fraction,
        checkpoint_every=checkpoint_every,
        wandb_project=wandb_project,
        version=version,
    )


@click.command()
@click.option("--run-id", required=True, help="Run identifier for artifact and W&B names.")
@click.option("--size", required=True, type=click.Choice(LADDER_SIZES), help="Ladder rung width.")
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
@build_options
def main(
    run_id: str,
    size: str,
    num_steps: int | None,
    batch_size: int,
    checkpoint_every: int | None,
    wandb_project: str,
) -> ArtifactStep[HeroThroughputResult]:
    return build_small_ladder_run(
        run_id=run_id,
        size=size,
        num_steps=num_steps,
        batch_size=batch_size,
        checkpoint_every=checkpoint_every,
        wandb_project=wandb_project,
    )


if __name__ == "__main__":
    main()
