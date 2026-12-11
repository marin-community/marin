# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SFT an H100 ladder rung after its 65K LCE phase, scaled down from Mochi's production SFT.

Mochi's SFT (``hero-sft-fullab-step393k-v2``) trained one epoch of the 2026.09.29 SFT stores with 20.35%
long-context replay: 318.8B tokens, 1.77% of its 18.0T pretraining tokens. A rung trains the same share
of its own pretraining tokens (4K schedule plus both LCE phases), so it sees a uniform sample of the SFT
stores rather than a full epoch. Everything else follows Mochi's run:

- learning rate 1% of the rung's peak Muon rate for both Muon and Adam, constant, then a linear decay to
  0.1x over the final tenth, no warmup, no weight decay;
- global gradient-norm clip 1.0, frozen router bias, routed capacity factor 1.625;
- the seven chat special-token LM-head columns reseeded from their anchors, at sqrt(32)x learning rate;
- replay from the first stage of the Harrier long-context mix;
- the SFT tokenizer.

The rung trains at its 65K context with the LCE batch (64 sequences, 4M tokens per step). The stores
were packed at 262K, so documents longer than 65K keep only their first 65,536 tokens.
"""

import dataclasses
import logging

import click
import jmp
from fray.cluster import ResourceConfig
from levanter.callbacks.profiler import ProfilerConfig
from levanter.callbacks.progress_watchdog import ProgressWatchdogConfig
from levanter.callbacks.watch import WatchConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.mixture import StopStrategy
from levanter.data.text.datasets import ConcatDatasetComponent, DatasetComponent, LmDataConfig, UrlDatasetSourceConfig
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.data.text.number_corruption import NumberCorruptionConfig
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
    _h100_ladder_rung,
    lce_continuation,
)
from experiments.grug.moe_hero_ep.launch_hero_sft import (
    REPLAY_COMPONENT_PREFIX,
    SFT_CAPACITY_FACTOR,
    SFT_DECAY_FRACTION,
    SFT_MIN_LR_RATIO,
    SFT_POOLED_COMPONENT,
    SFT_TOKENIZER,
    SFT_WANDB_PROJECT,
    _store_component,
    checkpoint_step,
    load_sft_stores,
    special_token_init,
)
from experiments.grug.moe_hero_ep.launch_scaling_ladder import TOKENS_PER_ACTIVE_PARAM
from experiments.grug.moe_hero_ep.small_scale_abl_launch import SEQ_LEN, _active_params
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
# of pretraining through its 65K phase (step 390250).
MOCHI_SFT_TOKENS = 968_596 * 262_144 / (1 - 0.2035)
MOCHI_PRETRAINING_TOKENS = 18_005_144_633_344
SFT_TOKEN_SHARE = MOCHI_SFT_TOKENS / MOCHI_PRETRAINING_TOKENS
SFT_REPLAY_FRACTION = 0.2035
# Mochi's SFT rate, 3.2905e-5 for Muon and Adam, was 1% of its peak Muon rate.
SFT_LR_RATIO = 0.01
SFT_SEQ_LEN = LCE_PHASES[-1].seq_len
LEAK_COMPONENT = "contamination/leak"


@dataclasses.dataclass(frozen=True)
class SftContamination:
    """A controlled corruption of the ladder SFT, for testing what evals detect.

    ``number_corruption`` replaces each number in the SFT stores (not the replay) with probability p.
    ``leak_url`` adds a text component of test documents, weighted so the run reads its ``leak_tokens``
    tokens about once; the file's repeated copies set how often each document is seen.
    """

    number_corruption: float | None = None
    leak_url: str | None = None
    leak_tokens: int | None = None

    def __post_init__(self):
        if (self.leak_url is None) != (self.leak_tokens is None):
            raise ValueError("leak_url and leak_tokens go together")
        if self.number_corruption is None and self.leak_url is None:
            raise ValueError("a contamination needs number_corruption or a leak")


@dataclasses.dataclass(frozen=True)
class LadderSftPlan:
    schedule_steps: int
    """The rung's 4K schedule length."""
    start_step: int
    steps: int
    batch_size: int

    @property
    def decay_steps(self) -> int:
        return max(2, round(self.steps * SFT_DECAY_FRACTION))


def ladder_sft_plan(schedule_steps: int, start_step: int) -> LadderSftPlan:
    """The SFT that follows a rung's 65K phase: Mochi's SFT share of the rung's pretraining tokens."""
    tokens_per_step = GLOBAL_BATCH_SIZE * SEQ_LEN
    lce_end = lce_continuation(schedule_steps, len(LCE_PHASES)).stop_step
    if start_step != lce_end:
        raise ValueError(f"SFT starts from the 65K phase's final step {lce_end}, got {start_step}")
    pretraining_tokens = lce_end * tokens_per_step
    steps = max(1, round(SFT_TOKEN_SHARE * pretraining_tokens / tokens_per_step))
    return LadderSftPlan(schedule_steps, start_step, steps, tokens_per_step // SFT_SEQ_LEN)


def build_h100_ladder_sft_run(
    *,
    run_id: str,
    size: str,
    initialize_from: str,
    version: str | None = None,
    nodes: int | None = None,
    context_axis_size: int = 1,
    contamination: SftContamination | None = None,
    steps: int | None = None,
    data_seed: int | None = None,
    lr_multiplier: float = 1.0,
    adam_muon_ratio: float = 1.0,
    replay_fraction: float = SFT_REPLAY_FRACTION,
    wandb_project: str = SFT_WANDB_PROJECT,
) -> ArtifactStep[HeroThroughputResult]:
    """SFT ``size`` from ``initialize_from``, its 65K phase's final checkpoint.

    ``nodes`` overrides the rung's 8-GPU node count; the global batch is unchanged. ``context_axis_size``
    splits each sequence over that many GPUs of a node, leaving the rest of the node to the expert axis.
    """
    rung = _h100_ladder_rung(size)
    if nodes is not None:
        rung = dataclasses.replace(rung, task_count=nodes)
    if context_axis_size <= 0 or rung.gpus_per_task % context_axis_size:
        raise ValueError(f"context_axis_size must divide {rung.gpus_per_task} GPUs per node, got {context_axis_size}")
    expert_axis_size = rung.gpus_per_task // context_axis_size
    batch_shards = rung.global_device_count // context_axis_size
    base_model = _h100_ladder_model(rung)
    schedule_steps = max(1, round(TOKENS_PER_ACTIVE_PARAM * _active_params(base_model) / (GLOBAL_BATCH_SIZE * SEQ_LEN)))
    plan = ladder_sft_plan(schedule_steps, checkpoint_step(initialize_from))
    if steps is not None:
        # A shortened SFT keeps the recipe and schedule shape (marin#12857 data ablations).
        plan = dataclasses.replace(plan, steps=steps)
    if plan.batch_size % batch_shards:
        raise ValueError(f"batch {plan.batch_size} must divide {batch_shards} batch shards")
    phase = LCE_PHASES[-1]
    model = dataclasses.replace(
        base_model,
        max_seq_len=phase.seq_len,
        qk_mult=phase.qk_mult,
        capacity_factor=SFT_CAPACITY_FACTOR,
        pooled_transport_capacity_factor=SFT_CAPACITY_FACTOR,
    )
    validate_model_split(model, context_axis_size=context_axis_size, expert_axis_size=expert_axis_size)
    pretrain_optimizer = MoeHeuristic().build_optimizer_config(
        num_train_steps=schedule_steps,
        batch_size=GLOBAL_BATCH_SIZE,
        hidden_dim=model.hidden_dim,
        seq_len=SEQ_LEN,
    )
    if not 0 <= replay_fraction < 1:
        raise ValueError(f"replay_fraction must be in [0, 1), got {replay_fraction}")
    if lr_multiplier <= 0:
        raise ValueError(f"lr_multiplier must be positive, got {lr_multiplier}")
    if adam_muon_ratio <= 0:
        raise ValueError(f"adam_muon_ratio must be positive, got {adam_muon_ratio}")
    # LR sweeps scale Mochi's recipe rate (1% of the rung's peak Muon rate). Mochi set Adam equal to Muon
    # (adam_muon_ratio=1); pretraining ran Adam at Muon / (13/3).
    sft_lr = lr_multiplier * SFT_LR_RATIO * pretrain_optimizer.learning_rate
    optimizer = dataclasses.replace(
        pretrain_optimizer,
        use_syrk=True,
        learning_rate=sft_lr,
        adam_lr=adam_muon_ratio * sft_lr,
        warmup=0,
        decay=plan.decay_steps,
        min_lr_ratio=SFT_MIN_LR_RATIO,
        weight_decay=0.0,
        gate_router_weight_decay=0.0,
        schedule_extension=None,
    )
    num_train_steps = plan.start_step + plan.steps
    stores = load_sft_stores()
    grug_trainer = GrugTrainerConfig(
        data_seed=data_seed,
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
        "Ladder SFT %s: %d updates of %d x %d tokens from step %d, lr %.3g, decay over the last %d",
        run_id,
        plan.steps,
        plan.batch_size,
        SFT_SEQ_LEN,
        plan.start_step,
        sft_lr,
        plan.decay_steps,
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
                project=wandb_project,
                tags=["grug", "moe", "sft", "scaling-ladder", "h100", f"shape-{size}", "full-ab-2026.09.29"],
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
            load_checkpoint_path=[*checkpoint_resume_paths(ctx.output_path), initialize_from],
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
        weights = {SFT_POOLED_COMPONENT: 1.0 - replay_fraction}
        for name_, weight in replay_stage.items():
            if weight <= 0:
                continue
            components[REPLAY_COMPONENT_PREFIX + name_] = replay.components[name_]
            weights[REPLAY_COMPONENT_PREFIX + name_] = replay_fraction * weight / replay_total
        number_corruption = None
        leak = contamination is not None and contamination.leak_url is not None
        if contamination is not None and contamination.number_corruption is not None:
            number_corruption = NumberCorruptionConfig(
                probability=contamination.number_corruption, components=(SFT_POOLED_COMPONENT,)
            )
        if leak:
            assert contamination.leak_url is not None and contamination.leak_tokens is not None
            leak_weight = contamination.leak_tokens / (plan.steps * plan.batch_size * SFT_SEQ_LEN)
            weights = {name_: weight * (1 - leak_weight) for name_, weight in weights.items()}
            weights[LEAK_COMPONENT] = leak_weight
            components[LEAK_COMPONENT] = DatasetComponent(
                source=UrlDatasetSourceConfig(train_urls=[contamination.leak_url]),
                cache_dir=f"{contamination.leak_url.rsplit('/', 1)[0]}/cache/{run_id}",
                format=TextLmDatasetFormat(),
                pack=SFT_SEQ_LEN,
            )
            logger.info("Leak component weight %.5f (%d tokens)", leak_weight, contamination.leak_tokens)
        data = LmDataConfig(
            tokenizer=SFT_TOKENIZER,
            cache_dir=None,
            components=components,
            train_weights=weights,
            # Only the leak component has a source; every other component has a prebuilt cache.
            auto_build_caches=leak,
            number_corruption=number_corruption,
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
        deps=(HARRIER_MIX_2026_08_18_STORE, length_statistics),
        runtime_args={"train_resources": train_resources},
    )


@click.command()
@click.option("--run-id", required=True, help="Run identifier for artifact and W&B names.")
@click.option("--size", required=True, type=click.Choice(H100_LADDER_SIZES), help="H100 ladder rung width.")
@click.option("--initialize-from-checkpoint", "initialize_from", required=True, help="The 65K phase's final step.")
@click.option("--nodes", type=click.IntRange(min=1), default=None, help="8-GPU nodes. Default: the rung's own count.")
@click.option(
    "--context-axis-size",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="GPUs per node each sequence is split over; the rest of the node is the expert axis.",
)
@click.option(
    "--number-corruption",
    type=click.FloatRange(0.0, 1.0),
    default=None,
    help="Replace each number in the SFT stores with this probability (contamination experiments).",
)
@click.option("--leak-url", default=None, help="JSONL of test documents to train on (contamination experiments).")
@click.option("--leak-tokens", type=click.IntRange(min=1), default=None, help="Tokens in --leak-url, with EOS.")
@click.option("--steps", type=click.IntRange(min=1), default=None, help="Override the SFT's update count.")
@click.option("--data-seed", type=int, default=None, help="Seed for data order and draws.")
@click.option(
    "--lr-multiplier",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
    help="Scale the recipe Muon learning rate (1% of the rung's peak) for LR sweeps.",
)
@click.option(
    "--adam-muon-ratio",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
    help="Adam learning rate as a multiple of the Muon learning rate.",
)
@click.option(
    "--replay-fraction",
    type=click.FloatRange(min=0, max=1, max_open=True),
    default=SFT_REPLAY_FRACTION,
    show_default=True,
    help="Share of the mixture drawn from long-context replay.",
)
@click.option("--wandb-project", default=SFT_WANDB_PROJECT, show_default=True, help="W&B project for the run.")
@build_options
def main(
    run_id: str,
    size: str,
    initialize_from: str,
    nodes: int | None,
    context_axis_size: int,
    number_corruption: float | None,
    leak_url: str | None,
    leak_tokens: int | None,
    steps: int | None,
    data_seed: int | None,
    lr_multiplier: float,
    adam_muon_ratio: float,
    replay_fraction: float,
    wandb_project: str,
) -> ArtifactStep[HeroThroughputResult]:
    contamination = None
    if number_corruption is not None or leak_url is not None:
        contamination = SftContamination(number_corruption, leak_url, leak_tokens)
    return build_h100_ladder_sft_run(
        run_id=run_id,
        size=size,
        initialize_from=initialize_from,
        nodes=nodes,
        context_axis_size=context_axis_size,
        contamination=contamination,
        steps=steps,
        data_seed=data_seed,
        lr_multiplier=lr_multiplier,
        adam_muon_ratio=adam_muon_ratio,
        replay_fraction=replay_fraction,
        wandb_project=wandb_project,
    )


if __name__ == "__main__":
    main()
