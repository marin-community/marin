# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SFT an H100 ladder rung after its 262K LCE phase, scaled down from Mochi's production SFT.

Mochi's SFT (``hero-sft-fullab-step393k-v2``) trained one epoch of the 2026.09.29 SFT stores with 20.35%
long-context replay: 318.8B tokens, 1.77% of its 18.0T pretraining tokens. A rung trains the same share
of its own pretraining tokens (4K schedule plus all three LCE phases), so it sees a uniform sample of the SFT
stores rather than a full epoch. Everything else follows Mochi's run:

- learning rate 1% of the rung's peak Muon rate for both Muon and Adam, constant, then a linear decay to
  0.1x over the final tenth, no warmup, no weight decay;
- global gradient-norm clip 1.0, frozen router bias, routed capacity factor 1.5;
- the seven chat special-token LM-head columns reseeded from their anchors, at sqrt(32)x learning rate;
- replay from the first stage of the Harrier long-context mix;
- the SFT tokenizer.

The rung trains at 262K context with the LCE batch: 16 sequences, 4M tokens per step, the tokens per step
of one Mochi rack.

``LadderSftVariant`` names the departures a learning-rate sweep makes from that recipe; ``sft_lr_sweep.py``
fans them out over rungs.
"""

import dataclasses
import logging
from pathlib import Path

import click
import jmp
from fray.cluster import ResourceConfig
from levanter.callbacks.profiler import ProfilerConfig
from levanter.callbacks.progress_watchdog import ProgressWatchdogConfig
from levanter.callbacks.watch import WatchConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.mixture import StopStrategy
from levanter.data.text.datasets import ConcatDatasetComponent, LmDataConfig
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from levanter.utils.mesh import MeshConfig
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from marin.experiment.namespacing import user_namespaced_name
from marin.training.training import checkpoint_resume_paths, temporary_checkpoint_base_path
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.moe_hero_ep.harrier_length_stats import harrier_length_statistics
from experiments.grug.moe_hero_ep.harrier_long_context_mix import harrier_long_context_data_config
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import HARRIER_MIX_2026_08_18_STORE
from experiments.grug.moe_hero_ep.hero_recipe import (
    HERO_MASTER_PARAM_MODE,
    HERO_MAX_GRAD_NORM,
    HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE,
    HERO_TENSORSTORE_CACHE_BYTES,
    HeroThroughputResult,
    validate_model_split,
)
from experiments.grug.moe_hero_ep.heuristic import MoeHeuristic
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import (
    GLOBAL_BATCH_SIZE,
    H100_LADDER_SIZES,
    LCE_PHASES,
    MAX_RETRIES_FAILURE,
    MAX_TASK_FAILURES,
    PROCESS_STALL_TIMEOUT,
    RESUME_SAVE_INTERVAL,
    STARTUP_TIMEOUT,
    STEP_TIMEOUT,
    WATCH_INTERVAL,
    _h100_ladder_model,
    adopted_run,
    final_checkpoint_path,
    ladder_layout,
    lce_continuation,
    lce_model,
    schedule_steps,
)
from experiments.grug.moe_hero_ep.launch_hero_sft import (
    REPLAY_COMPONENT_PREFIX,
    SFT_CAPACITY_FACTOR,
    SFT_DECAY_FRACTION,
    SFT_MIN_LR_RATIO,
    SFT_POOLED_COMPONENT,
    SFT_STORES_MANIFEST,
    SFT_TOKENIZER,
    SFT_WANDB_PROJECT,
    _store_component,
    load_sft_stores,
    special_token_init,
)
from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.grug.moe_hero_ep.small_scale_abl_launch import SEQ_LEN
from experiments.grug.moe_hero_ep.train import (
    GrugRunConfig,
    GrugTrainerConfig,
    RouterBiasMode,
    TrainingDataMode,
    WatchMode,
    grug_trainer_mesh_config,
    run_grug,
)

logger = logging.getLogger(__name__)

# Mochi's SFT: 968,596 packed 262K-token sequences over 0.7965 of each block, against 18,005,144,633,344 tokens
# of pretraining through its 65K phase (step 390250). Its 262K extension adds under 1%.
SFT_REPLAY_FRACTION = 0.2035
MOCHI_SFT_TOKENS = 968_596 * 262_144 / (1 - SFT_REPLAY_FRACTION)
MOCHI_PRETRAINING_TOKENS = 18_005_144_633_344
SFT_TOKEN_SHARE = MOCHI_SFT_TOKENS / MOCHI_PRETRAINING_TOKENS
# Mochi's SFT rate, 3.2905e-5 for Muon and Adam, was 1% of its peak Muon rate.
SFT_LR_RATIO = 0.01
SFT_SEQ_LEN = LCE_PHASES[-1].seq_len


@dataclasses.dataclass(frozen=True)
class LadderSftVariant:
    """Where a rung's SFT departs from Mochi's recipe. The defaults are Mochi's."""

    lr_multiplier: float = 1.0
    """Muon learning rate as a multiple of the Mochi rule, ``SFT_LR_RATIO`` of the rung's peak Muon rate."""
    adam_muon_ratio: float = 1.0
    """Adam learning rate over the Muon learning rate."""
    budget_fraction: float = 1.0
    """Share of the rung's Mochi-scaled SFT updates to train."""
    replay_fraction: float = SFT_REPLAY_FRACTION
    """Share of each mixture block drawn from long-context replay."""
    data_seed: int | None = None
    """Seed for the data order and mixture draws; ``None`` keeps the trainer seed's order."""
    stores_manifest: Path = SFT_STORES_MANIFEST
    """Manifest of the packed SFT stores to pool: the SFT data mix."""

    def __post_init__(self) -> None:
        if self.lr_multiplier <= 0 or self.adam_muon_ratio <= 0:
            raise ValueError(f"learning-rate factors must be positive: {self}")
        if not 0 < self.budget_fraction <= 1:
            raise ValueError(f"budget_fraction must be in (0, 1], got {self.budget_fraction}")
        if not 0 <= self.replay_fraction < 1:
            raise ValueError(f"replay_fraction must be in [0, 1), got {self.replay_fraction}")

    @property
    def tag(self) -> str:
        """Run-name suffix naming every non-default field, empty for Mochi's recipe."""
        default = LadderSftVariant()
        parts = []
        if self.lr_multiplier != default.lr_multiplier:
            parts.append(f"lr{self.lr_multiplier:g}x")
        if self.adam_muon_ratio != default.adam_muon_ratio:
            parts.append(f"adam{self.adam_muon_ratio:g}")
        if self.budget_fraction != default.budget_fraction:
            parts.append(f"budget{self.budget_fraction:g}")
        if self.replay_fraction != default.replay_fraction:
            parts.append(f"replay{self.replay_fraction:g}")
        if self.stores_manifest != default.stores_manifest:
            parts.append(self.stores_manifest.stem.replace("_", "-"))
        if self.data_seed is not None:
            parts.append(f"seed{self.data_seed}")
        return "-".join(parts)


@dataclasses.dataclass(frozen=True)
class LadderSftPlan:
    start_step: int
    steps: int
    batch_size: int

    @property
    def decay_steps(self) -> int:
        return max(2, round(self.steps * SFT_DECAY_FRACTION))


def ladder_sft_plan(rung_schedule_steps: int, *, budget_fraction: float = 1.0) -> LadderSftPlan:
    """The SFT that follows a rung's 262K phase: Mochi's SFT share of the rung's pretraining tokens.

    ``budget_fraction`` trains that share of the updates; the decay still covers the final tenth of them.
    """
    tokens_per_step = GLOBAL_BATCH_SIZE * SEQ_LEN
    lce_end = lce_continuation(rung_schedule_steps, len(LCE_PHASES)).stop_step
    steps = max(1, round(budget_fraction * SFT_TOKEN_SHARE * lce_end))
    return LadderSftPlan(lce_end, steps, tokens_per_step // SFT_SEQ_LEN)


def ladder_sft_model(base_model: GrugModelConfig) -> GrugModelConfig:
    """A rung's model as its SFT trains it: the 262K context at Mochi's SFT capacity factor."""
    return dataclasses.replace(
        lce_model(base_model, LCE_PHASES[-1]),
        capacity_factor=SFT_CAPACITY_FACTOR,
        pooled_transport_capacity_factor=SFT_CAPACITY_FACTOR,
    )


def build_h100_ladder_sft_run(
    *,
    run_id: str,
    size: str,
    initialize_from: ArtifactStep[HeroThroughputResult],
    variant: LadderSftVariant = LadderSftVariant(),
    version: str | None = None,
    nodes: int | None = None,
    context_axis_size: int = 1,
) -> ArtifactStep[HeroThroughputResult]:
    """SFT ``size`` from the final checkpoint of ``initialize_from``, its 262K phase's run.

    ``variant`` changes the learning rates, budget, replay share, data order or SFT stores from Mochi's
    recipe. ``nodes`` overrides the rung's 8-GPU node count; the global batch is unchanged.
    ``context_axis_size`` splits each sequence over that many GPUs of a node, leaving the rest of the node
    to the expert axis.
    """
    layout = ladder_layout(size, nodes=nodes, context_axis_size=context_axis_size)
    rung, expert_axis_size, batch_shards = layout.rung, layout.expert_axis_size, layout.batch_shards
    base_model = _h100_ladder_model(rung)
    rung_schedule_steps = schedule_steps(base_model)
    plan = ladder_sft_plan(rung_schedule_steps, budget_fraction=variant.budget_fraction)
    if plan.batch_size % batch_shards:
        raise ValueError(f"batch {plan.batch_size} must divide {batch_shards} batch shards")
    model = ladder_sft_model(base_model)
    validate_model_split(model, context_axis_size=context_axis_size, expert_axis_size=expert_axis_size)
    pretrain_optimizer = MoeHeuristic().build_optimizer_config(
        num_train_steps=rung_schedule_steps,
        batch_size=GLOBAL_BATCH_SIZE,
        hidden_dim=model.hidden_dim,
        seq_len=SEQ_LEN,
    )
    sft_lr = variant.lr_multiplier * SFT_LR_RATIO * pretrain_optimizer.learning_rate
    adam_lr = variant.adam_muon_ratio * sft_lr
    optimizer = dataclasses.replace(
        pretrain_optimizer,
        use_syrk=True,
        learning_rate=sft_lr,
        adam_lr=adam_lr,
        warmup=0,
        decay=plan.decay_steps,
        min_lr_ratio=SFT_MIN_LR_RATIO,
        weight_decay=0.0,
        gate_router_weight_decay=0.0,
        schedule_extension=None,
    )
    num_train_steps = plan.start_step + plan.steps
    stores = load_sft_stores(variant.stores_manifest)
    grug_trainer = GrugTrainerConfig(
        data_seed=variant.data_seed,
        log_every=1,
        ema_beta=None,
        z_loss_weight=1e-4,
        offload_opt_state=True,
        master_param_mode=HERO_MASTER_PARAM_MODE,
        watch_mode=WatchMode.INLINE,
        training_data_mode=TrainingDataMode.MIXTURE,
        save_checkpoints=True,
        expert_axis_size=expert_axis_size,
        context_axis_size=context_axis_size,
        replica_axis_size=rung.task_count,
        max_grad_norm=HERO_MAX_GRAD_NORM,
        router_bias_mode=RouterBiasMode.FROZEN,
        special_tokens=special_token_init(plan.start_step),
        sharding_dump_path=None,
    )
    train_resources = ResourceConfig.with_gpu(
        "H100", count=rung.gpus_per_task, cpu=32, ram="600g", disk="900g", replicas=rung.task_count
    )
    name = f"grug/{run_id}"
    version = resolve_version(name, version)
    length_statistics = harrier_length_statistics()
    logger.info(
        "Ladder SFT %s: %d updates of %d x %d tokens from step %d, Muon lr %.3g, Adam lr %.3g, "
        "decay over the last %d, replay %.4f, stores %s",
        run_id,
        plan.steps,
        plan.batch_size,
        SFT_SEQ_LEN,
        plan.start_step,
        sft_lr,
        adam_lr,
        plan.decay_steps,
        variant.replay_fraction,
        variant.stores_manifest.name,
    )

    def build_config(ctx: StepContext) -> GrugRunConfig:
        permanent_checkpoint_path = prefix_join(ctx.output_path, "checkpoints")
        trainer = TrainerConfig(
            id=run_id,
            seed=0,
            train_batch_size=plan.batch_size,
            num_train_steps=num_train_steps,
            profiler=ProfilerConfig(enabled=False),
            mp=jmp.get_policy(HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE[HERO_MASTER_PARAM_MODE]),
            tracker=WandbConfig(
                save_code=False,
                entity="marin-community",
                project=SFT_WANDB_PROJECT,
                tags=["grug", "moe", "sft", "scaling-ladder", "h100", f"shape-{size}", variant.stores_manifest.stem],
                group="h100-ladder-sft",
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
            load_checkpoint_path=[
                *checkpoint_resume_paths(ctx.output_path),
                final_checkpoint_path(ctx.artifact_path(initialize_from), plan.start_step),
            ],
            load_checkpoint=True,
            checkpointer=CheckpointerConfig(
                base_path=permanent_checkpoint_path,
                temporary_base_path=temporary_checkpoint_base_path(ctx.output_path),
                save_interval=RESUME_SAVE_INTERVAL,
                keep=None,
                append_run_id_to_base_path=False,
                delete_old_temp_checkpoints=True,
                keep_last_temporary_checkpoints=1,
            ),
        )
        replay = harrier_long_context_data_config(
            ctx=ctx,
            start_step=0,
            max_seq_len=model.max_seq_len,
            validation=[],
            stats_path=ctx.artifact_path(length_statistics),
        )
        replay_stage = replay.train_weights[0][1] if isinstance(replay.train_weights, list) else replay.train_weights
        assert replay_stage is not None
        replay_total = sum(weight for weight in replay_stage.values() if weight > 0)
        components = {
            SFT_POOLED_COMPONENT: ConcatDatasetComponent(
                children={n: _store_component(s) for n, s in sorted(stores.items())}
            )
        }
        weights = {SFT_POOLED_COMPONENT: 1.0 - variant.replay_fraction}
        for name_, weight in replay_stage.items():
            if weight <= 0:
                continue
            components[REPLAY_COMPONENT_PREFIX + name_] = replay.components[name_]
            weights[REPLAY_COMPONENT_PREFIX + name_] = variant.replay_fraction * weight / replay_total
        data = LmDataConfig(
            tokenizer=SFT_TOKENIZER,
            cache_dir=None,
            components=components,
            train_weights=weights,
            auto_build_caches=False,
            shuffle=True,
            block_cross_document_attention=True,
            stop_strategy=StopStrategy.RESTART_STRATEGY,
            mixture_start_step=plan.start_step,
        )
        return GrugRunConfig(
            model=model,
            data=data,
            resources=ctx.runtime_arg("train_resources"),
            tensorstore_cache_bytes=HERO_TENSORSTORE_CACHE_BYTES,
            optimizer=optimizer,
            trainer=dataclasses.replace(grug_trainer, trainer=trainer),
            eval=None,
            stop_after_steps=num_train_steps,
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
        deps=(HARRIER_MIX_2026_08_18_STORE, length_statistics, initialize_from),
        runtime_args={"train_resources": train_resources},
    )


@click.command()
@click.option("--run-id", required=True, help="Run identifier for artifact and W&B names.")
@click.option("--size", required=True, type=click.Choice(H100_LADDER_SIZES), help="H100 ladder rung width.")
@click.option("--initialize-from-run", required=True, help="Output root of the rung's 262K phase run.")
@click.option("--nodes", type=click.IntRange(min=1), default=None, help="8-GPU nodes. Default: the rung's own count.")
@click.option(
    "--context-axis-size",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="GPUs per node each sequence is split over; the rest of the node is the expert axis.",
)
@build_options
def main(
    run_id: str, size: str, initialize_from_run: str, nodes: int | None, context_axis_size: int
) -> ArtifactStep[HeroThroughputResult]:
    return build_h100_ladder_sft_run(
        run_id=run_id,
        size=size,
        initialize_from=adopted_run(run_id, initialize_from_run),
        nodes=nodes,
        context_axis_size=context_axis_size,
    )


if __name__ == "__main__":
    main()
