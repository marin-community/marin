# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SFT an H100 ladder rung after its 262K LCE phase, on a Mochi SFT recipe scaled down to the rung.

The recipe is a ``MochiSFT``, such as the production ``MOCHI_SFT``. The rung keeps the recipe's replay share,
gradient clip, router bias mode and capacity factor, and scales the rest:

- Steps: the recipe's share of Mochi's pretraining tokens, applied to the rung's own pretraining tokens (4K
  schedule plus all three LCE phases). The rung therefore sees a uniform sample of the SFT stores rather than
  a full epoch.
- Mixture: the run is split into the fewest equal mixture blocks Levanter accepts (under 2^16 sequences each;
  one block for every rung but d2048). The recipe's replay share of a block's sequences is split over the
  Harrier long-context components by largest remainder, and the rest come from the pooled SFT stores.
- Learning rates: the recipe's Muon and Adam rates, each as a ratio of Mochi's peak Muon rate, applied to the
  rung's peak Muon rate. Constant, then a linear decay to 0.1x over the final tenth, with no warmup or weight
  decay.

As in Mochi's SFT, the seven chat special-token LM-head columns are reseeded from their anchors at sqrt(32)x
learning rate, replay comes from the first stage of the Harrier long-context mix, and the run uses the SFT
tokenizer. The rung trains at 262K context with the LCE batch: 16 sequences, 4M tokens per step, the tokens
per step of one Mochi rack.
"""

import dataclasses
import logging
from collections.abc import Mapping

import jmp
from fray.cluster import ResourceConfig
from levanter.callbacks.profiler import ProfilerConfig
from levanter.callbacks.progress_watchdog import ProgressWatchdogConfig
from levanter.callbacks.watch import WatchConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.mixture import StopStrategy
from levanter.data.text.datasets import ConcatDatasetComponent, DatasetComponentBase, LmDataConfig
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from levanter.utils.mesh import MeshConfig
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.namespacing import user_namespaced_name
from marin.training.training import checkpoint_resume_paths, temporary_checkpoint_base_path
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.moe_hero_ep.harrier_length_stats import harrier_length_statistics
from experiments.grug.moe_hero_ep.harrier_long_context_mix import harrier_long_context_data_config
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import HARRIER_MIX_2026_08_18_STORE
from experiments.grug.moe_hero_ep.hero_recipe import (
    HERO_MASTER_PARAM_MODE,
    HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE,
    HERO_SCHEDULE_STEPS,
    HERO_TENSORSTORE_CACHE_BYTES,
    HeroThroughputResult,
    hero_rack_batch_size,
    validate_model_split,
)
from experiments.grug.moe_hero_ep.heuristic import build_hero_configs
from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_262K, lce_continuation, lce_model
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import (
    PROCESS_STALL_TIMEOUT,
    RESUME_SAVE_INTERVAL,
    STARTUP_TIMEOUT,
    STEP_TIMEOUT,
    WATCH_INTERVAL,
    LadderSchedule,
    final_checkpoint_path,
    ladder_layout,
    ladder_schedule,
)
from experiments.grug.moe_hero_ep.launch_hero_sft import (
    REPLAY_COMPONENT_PREFIX,
    SFT_DECAY_FRACTION,
    SFT_MIN_LR_RATIO,
    SFT_POOLED_COMPONENT,
    SFT_TOKENIZER,
    SFT_WANDB_PROJECT,
    _store_component,
    load_sft_stores,
    plan_sft_mixture,
    special_token_init,
)
from experiments.grug.moe_hero_ep.launch_scaling_ladder import LADDER_RACKS
from experiments.grug.moe_hero_ep.sft_recipe import MochiSFT
from experiments.grug.moe_hero_ep.train import (
    GrugRunConfig,
    GrugTrainerConfig,
    TrainingDataMode,
    WatchMode,
    grug_trainer_mesh_config,
    run_grug,
)

logger = logging.getLogger(__name__)

# Mochi's pretraining tokens through its 65K phase (step 390250). Its 262K extension adds under 1%.
MOCHI_PRETRAINING_TOKENS = 18_005_144_633_344
SFT_SEQ_LEN = LCE_262K.seq_len


# Levanter packs a mixture block index and dataset id into 32 bits, so a block holds fewer than 2^16 sequences.
MAX_MIXTURE_BLOCK_SIZE = 2**16


@dataclasses.dataclass(frozen=True)
class LadderSftPlan:
    start_step: int
    steps: int
    batch_size: int
    replay_fraction: float
    muon_lr: float
    adam_lr: float

    @property
    def decay_steps(self) -> int:
        return max(2, round(self.steps * SFT_DECAY_FRACTION))

    @property
    def run_sequences(self) -> int:
        return self.steps * self.batch_size

    @property
    def block_sequences(self) -> int:
        """The largest mixture block that divides the run into equal blocks Levanter accepts."""
        blocks = next(
            k
            for k in range(1, self.run_sequences + 1)
            if self.run_sequences % k == 0 and self.run_sequences // k < MAX_MIXTURE_BLOCK_SIZE
        )
        return self.run_sequences // blocks


def ladder_sft_plan(schedule: LadderSchedule, recipe: MochiSFT) -> LadderSftPlan:
    """``recipe`` scaled to the rung whose 4K schedule is ``schedule``, starting after its 262K phase."""
    if recipe.prepared_data is not None or recipe.shadow_experts is not None:
        raise ValueError("The ladder SFT scales a store-epoch recipe without shadow experts")
    mochi_batch = hero_rack_batch_size(SFT_SEQ_LEN) * recipe.dp_racks
    mochi_plan = plan_sft_mixture(load_sft_stores(), batch_size=mochi_batch, replay_fraction=recipe.replay_fraction)
    token_share = mochi_plan.run_sequences * SFT_SEQ_LEN / MOCHI_PRETRAINING_TOKENS
    _, mochi_pretrain_optimizer = build_hero_configs(
        num_train_steps=HERO_SCHEDULE_STEPS,
        batch_size=hero_rack_batch_size(SFT_SEQ_LEN) * LADDER_RACKS["d6144"],
    )
    lr_scale = schedule.optimizer.learning_rate / mochi_pretrain_optimizer.learning_rate
    lce_end = lce_continuation(schedule.steps, LCE_262K).stop_step
    return LadderSftPlan(
        start_step=lce_end,
        steps=max(1, round(token_share * lce_end)),
        batch_size=schedule.tokens_per_step // SFT_SEQ_LEN,
        replay_fraction=mochi_plan.replay_fraction,
        muon_lr=recipe.muon_lr * lr_scale,
        adam_lr=recipe.adam_lr * lr_scale,
    )


def replay_sequence_counts(plan: LadderSftPlan, replay_weights: Mapping[str, float]) -> dict[str, int]:
    """Sequences each replay component contributes to one mixture block, for components that contribute any.

    A block's replay sequences are split in proportion to ``replay_weights`` by largest remainder. A short
    run has fewer replay sequences than replay components, so the smallest components get none.
    """
    replay_sequences = round(plan.replay_fraction * plan.block_sequences)
    total = sum(replay_weights.values())
    targets = {name: replay_sequences * weight / total for name, weight in replay_weights.items()}
    counts = {name: int(target) for name, target in targets.items()}
    remainder = replay_sequences - sum(counts.values())
    for name in sorted(targets, key=lambda name: (-(targets[name] % 1), name))[:remainder]:
        counts[name] += 1
    return {name: count for name, count in counts.items() if count > 0}


def build_h100_ladder_sft_run(
    *,
    run_id: str,
    size: str,
    recipe: MochiSFT,
    initialize_from: ArtifactStep[HeroThroughputResult],
    version: str | None = None,
    nodes: int | None = None,
    context_axis_size: int = 1,
) -> ArtifactStep[HeroThroughputResult]:
    """SFT ``size`` on ``recipe`` from the final checkpoint of ``initialize_from``, its 262K phase's run.

    ``nodes`` overrides the rung's 8-GPU node count; the global batch is unchanged. ``context_axis_size``
    splits each sequence over that many GPUs of a node, leaving the rest of the node to the expert axis.
    """
    layout = ladder_layout(size, nodes=nodes, context_axis_size=context_axis_size)
    rung, expert_axis_size, batch_shards = layout.rung, layout.expert_axis_size, layout.batch_shards
    schedule = ladder_schedule(rung)
    plan = ladder_sft_plan(schedule, recipe)
    if plan.batch_size % batch_shards:
        raise ValueError(f"batch {plan.batch_size} must divide {batch_shards} batch shards")
    model = dataclasses.replace(
        lce_model(schedule.model, LCE_262K),
        capacity_factor=recipe.capacity_factor,
        pooled_transport_capacity_factor=recipe.capacity_factor,
    )
    validate_model_split(model, context_axis_size=context_axis_size, expert_axis_size=expert_axis_size)
    optimizer = dataclasses.replace(
        schedule.optimizer,
        learning_rate=plan.muon_lr,
        adam_lr=plan.adam_lr,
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
        data_seed=None,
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
        replica_axis_size=layout.replica_axis_size,
        max_grad_norm=recipe.max_grad_norm,
        router_bias_mode=recipe.router_bias_mode,
        special_tokens=special_token_init(plan.start_step),
        sharding_dump_path=None,
    )
    train_resources = ResourceConfig.with_gpu(
        rung.variant, count=rung.gpus_per_task, cpu=32, ram="600g", disk="900g", replicas=rung.task_count
    )
    name = f"grug/{run_id}"
    version = resolve_version(name, version)
    length_statistics = harrier_length_statistics()
    sample = rung.harrier_sample
    logger.info(
        "Ladder SFT %s: %d updates of %d x %d tokens from step %d, Muon lr %.3g, Adam lr %.3g, decay over the last %d",
        run_id,
        plan.steps,
        plan.batch_size,
        SFT_SEQ_LEN,
        plan.start_step,
        plan.muon_lr,
        plan.adam_lr,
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
                project=SFT_WANDB_PROJECT,
                tags=[
                    "grug",
                    "moe",
                    "sft",
                    "scaling-ladder",
                    rung.variant.lower(),
                    f"shape-{size}",
                    "full-ab-2026.09.29",
                ],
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
            stats_path=ctx.artifact_path(length_statistics) if sample is None else sample.length_stats,
            store=None if sample is None else sample.store,
        )
        replay_stage = replay.train_weights[0][1] if isinstance(replay.train_weights, list) else replay.train_weights
        assert replay_stage is not None
        # The mixture truncates each component's share of a block to whole sequences and gives the leftover to
        # the largest component, the pooled SFT stores. Fractional weights over about 200 replay components
        # therefore lose replay: 7.71% instead of 11.06% at the default 2,048-sequence block. Integer counts per
        # block are drawn as given, and the run is a whole number of blocks.
        replay_counts = replay_sequence_counts(plan, {name_: w for name_, w in replay_stage.items() if w > 0})
        components: dict[str, DatasetComponentBase] = {
            SFT_POOLED_COMPONENT: ConcatDatasetComponent(
                children={n: _store_component(s) for n, s in sorted(stores.items())}
            )
        }
        counts = {SFT_POOLED_COMPONENT: plan.block_sequences - sum(replay_counts.values())}
        for name_, count in replay_counts.items():
            components[REPLAY_COMPONENT_PREFIX + name_] = replay.components[name_]
            counts[REPLAY_COMPONENT_PREFIX + name_] = count
        data = LmDataConfig(
            tokenizer=SFT_TOKENIZER,
            cache_dir=None,
            components=components,
            train_weights={name_: count / plan.block_sequences for name_, count in counts.items()},
            auto_build_caches=False,
            shuffle=True,
            block_cross_document_attention=True,
            mixture_block_size=plan.block_sequences,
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
            max_retries_failure=rung.max_failures,
            max_task_failures=rung.max_failures,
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
