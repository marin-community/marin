# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch full-model hero SFT on the Grug 67B 10.05 recipe."""

import dataclasses
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import click
from fray.cluster import ResourceConfig
from levanter.callbacks.profiler import ProfilerConfig
from levanter.callbacks.progress_watchdog import ProgressWatchdogConfig
from levanter.callbacks.watch import WatchConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.compat.hf_checkpoints import load_tokenizer
from levanter.data.mixture import StopStrategy
from levanter.data.text.datasets import (
    ConcatDatasetComponent,
    DatasetComponent,
    DatasetComponentBase,
    LmDataConfig,
)
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.grug.grug_moe import ShadowExperts
from levanter.tracker.wandb import WandbConfig
from marin.execution.artifact import Artifact
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from marin.experiment.namespacing import user_namespaced_name
from marin.processing.tokenize.final_turn_pack import FinalTurnCache
from marin.training.training import checkpoint_resume_paths, temporary_checkpoint_base_path
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.grug.moe_hero_ep.expert_placement import ExpertPlacement
from experiments.grug.moe_hero_ep.harrier_length_stats import harrier_length_statistics
from experiments.grug.moe_hero_ep.harrier_long_context_mix import harrier_long_context_data_config
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import HARRIER_MIX_2026_08_18_STORE, validation_components
from experiments.grug.moe_hero_ep.hero_recipe import (
    HERO_BALANCE_ATTENTION_ROWS,
    HERO_CONTEXT_AXIS_SIZE,
    HERO_EP_NODES,
    HERO_GPUS_PER_NODE,
    HERO_MODEL_CONFIG,
    HERO_NODE_CPU,
    HERO_NODE_DISK,
    HERO_NODE_RAM,
    HERO_PROCESSES_PER_TASK,
    HERO_RACK_GPUS,
    HERO_SCHEDULE_STEPS,
    HERO_TENSORSTORE_CACHE_BYTES,
    HERO_WATCH_INTERVAL,
    HeroThroughputResult,
    hero_expert_axis_size,
    hero_grug_trainer_config,
    hero_rack_batch_size,
    hero_trainer_config,
    validate_model_split,
    validated_batch_axis_size,
    validation_datasets,
    with_transport_remat_mode,
)
from experiments.grug.moe_hero_ep.heuristic import build_hero_configs
from experiments.grug.moe_hero_ep.launch_scaling_ladder import (
    HERO_PROCESS_STALL_TIMEOUT,
    HERO_RESUME_CHECKPOINT_PREFIX,
    HERO_STARTUP_TIMEOUT,
    HERO_STEP_TIMEOUT,
    LADDER_RACKS,
    RESUME_CHECKPOINT_TTL_DAYS,
    RESUME_SAVE_INTERVAL,
)
from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.grug.moe_hero_ep.train import (
    HERO_TERMINATION_GRACE_SECONDS,
    GrugEvalConfig,
    GrugRunConfig,
    RouterBiasMode,
    SpecialTokenInit,
    TrainingDataMode,
    WatchMode,
    run_grug,
)
from experiments.post_training.sft_mixes import SFT_MIX_TOKENIZER
from experiments.sft.launcher import PreparedData

logger = logging.getLogger(__name__)

SFT_WANDB_PROJECT = "marin_moe_sft"
# CoreWeave copies of gs://marin-us-central2/grug_sft/stores/full-ab-packed-2026.09.29.json, the 10.05 stores.
SFT_STORES_MANIFEST = Path(__file__).with_name("hero_sft_stores_2026_09_29.json")
# The 10.05 stores with the #12738 data fixes: built by `experiments/sft_new_mix/exp12738_mochi_sft_stores.py`.
SFT_STORES_MANIFEST_2026_12_08 = Path(__file__).with_name("hero_sft_stores_2026_12_08.json")
# The 12.08 stores with 38 of them decontaminated and `nemotron_sft_v3/science_v2/vendor` removed.
SFT_STORES_MANIFEST_2026_12_10 = Path(__file__).with_name("hero_sft_stores_2026_12_10.json")
# A slice of the Harrier cooldown cells without machine-generated text, and its document-length statistics. Both are
# published artifacts, so a read-only handle leaves their records alone.
HARRIER_REPLAY_FILTERED = ArtifactStep.adopt(
    "grug/moe-hero/harrier-replay-filtered",
    "2026.12.10",
    source="s3://marin-us-east-02a/marin/grug/moe-hero/harrier-replay-filtered/2026.12.10",
    read_only=True,
)
HARRIER_REPLAY_FILTERED_LENGTH_STATS = ArtifactStep.adopt(
    "grug/moe-hero/harrier-replay-filtered-length-stats",
    "2026.12.10",
    source="s3://marin-us-east-02a/marin/grug/moe-hero/harrier-replay-filtered-length-stats/2026.12.10",
    read_only=True,
)
# Pre-packed MRCR anti-recency caches: Pillar 2 (MRCR real traces) and Pillar 3 (ACC search) of the 30k slice, and
# the Pillar 1 de novo rows. Published caches, so read-only handles leave their records alone.
MRCR_30K_PILLAR2 = ArtifactStep.adopt(
    "sft/mrcr-anti-recency/30k/pillar2",
    "2026.12.08",
    source="s3://marin-us-east-02a/marin/sft/mrcr-anti-recency/30k/pillar2/2026.12.08",
    kind=FinalTurnCache,
    read_only=True,
)
MRCR_30K_PILLAR3 = ArtifactStep.adopt(
    "sft/mrcr-anti-recency/30k/pillar3",
    "2026.12.08",
    source="s3://marin-us-east-02a/marin/sft/mrcr-anti-recency/30k/pillar3/2026.12.08",
    kind=FinalTurnCache,
    read_only=True,
)
MRCR_PILLAR1_DENOVO = ArtifactStep.adopt(
    "sft/mrcr-anti-recency/pillar1-denovo",
    "2026.12.12",
    source="s3://marin-us-east-02a/marin/sft/mrcr-anti-recency/pillar1-denovo/2026.12.12",
    kind=FinalTurnCache,
    read_only=True,
)
SFT_TOKENIZER = SFT_MIX_TOKENIZER
# The 10.05 run's 64,000-sequence mixture blocks, rounded up to whole training steps.
SFT_TARGET_BLOCK_SIZE = 64_000
# ``MixtureDataset`` refuses blocks of 2^16 sequences or more.
MAX_MIXTURE_BLOCK_SIZE = 2**16
SFT_COMPONENT_PREFIX = "sft/source/"
SFT_POOLED_COMPONENT = "sft/pooled"
FINAL_TURN_COMPONENT_PREFIX = "sft/final_turn/"
REPLAY_COMPONENT_PREFIX = "replay/"
# 10.05: constant learning rate, then linear decay to 0.1x over the final tenth, with no warmup.
SFT_DECAY_FRACTION = 0.1
SFT_MIN_LR_RATIO = 0.1
SPECIAL_TOKEN_LR_MULTIPLIER = math.sqrt(32)
# Each EP group computes its six most-loaded experts outside the all-to-all, and the transport gives up
# capacity for the shadow buffer. Restored from the v2 run's step-399500, this cut drops from 0.88% (CF 1.625,
# unshadowed, the most that fits in HBM) to 0.053% for 4.3% step time and no extra peak memory.
SFT_SHADOW_EXPERTS = ShadowExperts(count=6, rows_per_token=1.5)
SFT_CAPACITY_FACTOR = 1.5
# Chat special tokens of the 09.18 tokenizer and the single ordinary token each LM-head column copies.
SPECIAL_TOKEN_ANCHORS = (
    (128006, " role"),
    (128007, " message"),
    (128002, " think"),
    (128003, " answer"),
    (128005, " tool"),
    (128011, " end"),
    (128009, "<|end_of_text|>"),
)
EXPECTED_ANCHOR_IDS = (3560, 1984, 1781, 4320, 5507, 842, 128001)


@dataclass(frozen=True)
class SftStore:
    cache_path: str
    tokenizer: str
    max_length: int
    packed_sequences: int


def load_sft_stores(manifest: Path = SFT_STORES_MANIFEST) -> dict[str, SftStore]:
    """Read the CoreWeave store manifest; every store must use the SFT tokenizer and the hero context."""
    raw = json.loads(manifest.read_text())
    stores = {name: SftStore(**record) for name, record in raw["stores"].items()}
    context = HERO_MODEL_CONFIG.max_seq_len
    for name, store in stores.items():
        if store.tokenizer != SFT_TOKENIZER:
            raise ValueError(f"{name} uses tokenizer {store.tokenizer}, expected {SFT_TOKENIZER}")
        if store.max_length != context:
            raise ValueError(f"{name} is packed at {store.max_length}, expected {context}")
        if store.packed_sequences <= 0:
            raise ValueError(f"{name} has no packed sequences")
    return stores


@dataclass(frozen=True)
class FinalTurnPasses:
    """A pre-packed final-turn cache that the SFT epoch reads ``passes`` times.

    ``packed_sequences`` is the cache's packed sequence count, checked against its record when the run starts. The
    block plan counts the draws with the SFT stores, so the cache leaves the replay share alone.
    """

    name: str
    cache: ArtifactStep[FinalTurnCache]
    passes: int
    packed_sequences: int

    @property
    def draws(self) -> int:
        return self.passes * self.packed_sequences


@dataclass(frozen=True)
class SftMixturePlan:
    """One epoch of the SFT stores, spread evenly across complete mixture blocks."""

    batch_size: int
    block_size: int
    num_blocks: int
    sft_sequences: int

    @property
    def run_sequences(self) -> int:
        return self.num_blocks * self.block_size

    @property
    def steps(self) -> int:
        return self.run_sequences // self.batch_size

    @property
    def replay_fraction(self) -> float:
        return 1.0 - self.sft_sequences / self.run_sequences


def _sft_decay_steps(updates: int) -> int:
    return max(2, round(updates * SFT_DECAY_FRACTION))


def _single_stage_weights(
    train_weights: dict[str, float] | list[tuple[int, dict[str, float]]] | None,
) -> dict[str, float] | None:
    """Collapse a staged schedule whose stages all carry the same weights.

    Stage steps are counted in the batch size the manifest was written for. Mochi trains at another
    batch size, so a boundary would land on a different sequence and off the mixture's block grid.
    Identical stages need no boundary; differing ones are refused.
    """
    if not isinstance(train_weights, list):
        return train_weights
    first = train_weights[0][1]
    if any(weights != first for _, weights in train_weights[1:]):
        raise ValueError(
            "Mochi SFT does not support prepared data whose train_weights stages differ: "
            "stage steps are counted in the manifest's batch size"
        )
    return first


def _prepared_data_config(ctx: StepContext, prepared_data: PreparedData, start_step: int) -> LmDataConfig:
    """Start the published mixture's clock at the restored step, as one weight stage."""
    if ctx.is_fingerprint:
        return LmDataConfig(
            tokenizer=prepared_data.tokenizer,
            cache_dir=prefix_join(ctx.artifact_path(prepared_data.step), prepared_data.file),
            auto_build_caches=False,
            mixture_start_step=start_step,
        )
    data = prepared_data.load(ctx)
    if data.mixture_start_step not in (None, start_step):
        raise ValueError("Prepared data mixture_start_step differs from the Mochi initializer")
    return dataclasses.replace(
        data, mixture_start_step=start_step, train_weights=_single_stage_weights(data.train_weights)
    )


def plan_sft_mixture(
    stores: Mapping[str, SftStore],
    *,
    batch_size: int,
    replay_fraction: float,
    target_block_size: int = SFT_TARGET_BLOCK_SIZE,
    final_turn: Sequence[FinalTurnPasses] = (),
) -> SftMixturePlan:
    """Choose the block count whose replay share is closest to ``replay_fraction``.

    ``target_block_size`` is rounded up to whole training steps. The draws of ``final_turn`` count as SFT sequences.
    """
    if not 0.0 < replay_fraction < 1.0:
        raise ValueError(f"replay_fraction must be in (0, 1), got {replay_fraction}")
    block_size = batch_size * math.ceil(target_block_size / batch_size)
    if block_size >= MAX_MIXTURE_BLOCK_SIZE:
        raise ValueError(f"mixture blocks of {block_size} sequences reach Levanter's limit of {MAX_MIXTURE_BLOCK_SIZE}")
    sft_sequences = sum(store.packed_sequences for store in stores.values()) + sum(item.draws for item in final_turn)
    num_blocks = max(1, round(sft_sequences / ((1.0 - replay_fraction) * block_size)))
    if sft_sequences >= num_blocks * block_size:
        raise ValueError("The SFT epoch leaves no room for replay; lower the replay fraction")
    return SftMixturePlan(
        batch_size=batch_size, block_size=block_size, num_blocks=num_blocks, sft_sequences=sft_sequences
    )


def _store_component(store: SftStore) -> DatasetComponent:
    # The stores hold only a train split; a flat cache gives evaluation no validation split to look for.
    return DatasetComponent(
        source=None,
        cache_dir=prefix_join(store.cache_path, "train"),
        format=TextLmDatasetFormat(),
        pack=store.max_length,
        flat_cache=True,
    )


def sft_components(
    stores: Mapping[str, SftStore], plan: SftMixturePlan
) -> tuple[dict[str, DatasetComponentBase], dict[str, int]]:
    """SFT components and the packed sequences each one contributes to the epoch.

    A store with fewer sequences than mixture blocks cannot appear in every block, so all such stores
    share one concatenated component.
    """
    components: dict[str, DatasetComponentBase] = {}
    counts: dict[str, int] = {}
    pooled: dict[str, DatasetComponent] = {}
    for name, store in sorted(stores.items()):
        if store.packed_sequences < plan.num_blocks:
            pooled[name] = _store_component(store)
            continue
        components[SFT_COMPONENT_PREFIX + name] = _store_component(store)
        counts[SFT_COMPONENT_PREFIX + name] = store.packed_sequences
    if pooled:
        components[SFT_POOLED_COMPONENT] = ConcatDatasetComponent(children=pooled)
        counts[SFT_POOLED_COMPONENT] = sum(stores[name].packed_sequences for name in pooled)
        if counts[SFT_POOLED_COMPONENT] < plan.num_blocks:
            raise ValueError("The pooled SFT component needs at least one sequence per mixture block")
    return components, counts


def final_turn_components(
    ctx: StepContext, caches: Sequence[FinalTurnPasses], plan: SftMixturePlan
) -> dict[str, tuple[DatasetComponentBase, int]]:
    """Each cache's component and its draws: ``passes`` reads of every packed sequence."""
    components: dict[str, tuple[DatasetComponentBase, int]] = {}
    for item in caches:
        name = FINAL_TURN_COMPONENT_PREFIX + item.name
        if ctx.is_fingerprint:
            components[name] = (DatasetComponent(cache_dir=ctx.artifact_path(item.cache)), item.draws)
            continue
        cache = ctx.resolved(item.cache)
        if cache.tokenizer != SFT_TOKENIZER:
            raise ValueError(f"{name} uses tokenizer {cache.tokenizer}, expected {SFT_TOKENIZER}")
        if cache.max_length != HERO_MODEL_CONFIG.max_seq_len:
            raise ValueError(f"{name} is packed at {cache.max_length}, expected {HERO_MODEL_CONFIG.max_seq_len}")
        if cache.packed_sequences != item.packed_sequences:
            raise ValueError(f"{name} holds {cache.packed_sequences} packed sequences, expected {item.packed_sequences}")
        components[name] = (cache.as_component(), item.draws)
    return components


def one_epoch_weight_stages(
    sft_counts: Mapping[str, int], replay_weights: Mapping[str, float], plan: SftMixturePlan
) -> list[tuple[int, dict[str, float]]]:
    """Per-block mixture weights that read each SFT component exactly once over the run.

    Each block takes an even share of every SFT component's sequences and fills the rest with replay,
    split by ``replay_weights`` with at least one draw per replay component. Stage steps count from the
    mixture's start step (``LmDataConfig.mixture_start_step``).
    """
    if plan.block_size % plan.batch_size:
        raise ValueError("Mixture block boundaries must fall on training steps")
    if not replay_weights or any(weight <= 0 for weight in replay_weights.values()):
        raise ValueError("Replay needs at least one positive-weight component")
    replay_total = sum(replay_weights.values())
    stages = []
    for block in range(plan.num_blocks):
        counts = {
            name: (block + 1) * total // plan.num_blocks - block * total // plan.num_blocks
            for name, total in sft_counts.items()
        }
        replay_draws = plan.block_size - sum(counts.values())
        targets = {name: replay_draws * weight / replay_total for name, weight in replay_weights.items()}
        replay_counts = {name: max(1, int(target)) for name, target in targets.items()}
        remainder = replay_draws - sum(replay_counts.values())
        if remainder < 0:
            raise ValueError("Replay components do not fit in the mixture block")
        for name in sorted(targets, key=lambda name: targets[name] % 1, reverse=True)[:remainder]:
            replay_counts[name] += 1
        counts.update(replay_counts)
        assert sum(counts.values()) == plan.block_size
        stages.append(
            (block * plan.block_size // plan.batch_size, {name: n / plan.block_size for name, n in counts.items()})
        )
    return stages


def sft_data_config(
    stores: Mapping[str, SftStore],
    plan: SftMixturePlan,
    *,
    start_step: int,
    replay: LmDataConfig,
    validation: Mapping[str, DatasetComponentBase],
    final_turn: Mapping[str, tuple[DatasetComponentBase, int]],
) -> LmDataConfig:
    """The SFT epoch from ``start_step``, replay from the first stage of ``replay``, and zero-weight ``validation``.

    ``final_turn`` maps extra SFT components to their draws over the run (see :func:`final_turn_components`).
    ``plan`` must count these draws with the stores (see :func:`plan_sft_mixture`).
    """
    components, sft_counts = sft_components(stores, plan)
    for name, (component, draws) in final_turn.items():
        if name in components:
            raise ValueError(f"{name} collides with an SFT store component")
        if draws < plan.num_blocks:
            raise ValueError(f"{name} has {draws} draws, fewer than the {plan.num_blocks} mixture blocks")
        components[name] = component
        sft_counts[name] = draws
    if sum(sft_counts.values()) != plan.sft_sequences:
        raise ValueError(
            f"the plan counts {plan.sft_sequences} SFT sequences, but the components hold {sum(sft_counts.values())}"
        )
    replay_stage = replay.train_weights[0][1] if isinstance(replay.train_weights, list) else replay.train_weights
    assert replay_stage is not None
    replay_weights = {}
    for name, weight in replay_stage.items():
        if weight <= 0:
            continue
        components[REPLAY_COMPONENT_PREFIX + name] = replay.components[name]
        replay_weights[REPLAY_COMPONENT_PREFIX + name] = weight
    stages = one_epoch_weight_stages(sft_counts, replay_weights, plan)
    if collisions := components.keys() & validation.keys():
        raise ValueError(f"validation components collide with training components: {sorted(collisions)}")
    components.update(validation)
    stages = [(step, {**weights, **{name: 0.0 for name in validation}}) for step, weights in stages]
    return LmDataConfig(
        tokenizer=SFT_TOKENIZER,
        cache_dir=None,
        components=components,
        train_weights=stages,
        auto_build_caches=False,
        shuffle=True,
        block_cross_document_attention=True,
        mixture_block_size=plan.block_size,
        stop_strategy=StopStrategy.RESTART_STRATEGY,
        mixture_start_step=start_step,
    )


def special_token_init(start_step: int, tokenizer_path: str = SFT_TOKENIZER) -> SpecialTokenInit:
    """The seven chat-token reseeds, checked against the SFT tokenizer."""
    tokenizer = load_tokenizer(tokenizer_path)
    anchors = tuple(tuple(tokenizer.encode(text, add_special_tokens=False)) for _, text in SPECIAL_TOKEN_ANCHORS)
    if anchors != tuple((anchor,) for anchor in EXPECTED_ANCHOR_IDS):
        raise ValueError(f"SFT tokenizer anchors changed: {anchors}")
    return SpecialTokenInit(
        token_ids=tuple(token_id for token_id, _ in SPECIAL_TOKEN_ANCHORS),
        anchor_ids=EXPECTED_ANCHOR_IDS,
        start_step=start_step,
        lr_multiplier=SPECIAL_TOKEN_LR_MULTIPLIER,
    )


def checkpoint_step(checkpoint: str) -> int:
    """The step recorded in a complete checkpoint's ``metadata.json``."""
    metadata = json.loads((StoragePath(checkpoint) / "metadata.json").read_text())
    if metadata.get("is_temporary"):
        raise ValueError(f"{checkpoint} is a temporary checkpoint")
    step = int(metadata["step"])
    if StoragePath(checkpoint).name != f"step-{step}":
        raise ValueError(f"{checkpoint} records step {step}")
    return step


def sft_resources(dp_racks: int) -> ResourceConfig:
    if dp_racks <= 0:
        raise ValueError(f"dp_racks must be positive, got {dp_racks}")
    return ResourceConfig.with_gpu(
        "GB200",
        count=HERO_GPUS_PER_NODE,
        cpu=HERO_NODE_CPU,
        ram=HERO_NODE_RAM,
        disk=HERO_NODE_DISK,
        replicas=HERO_EP_NODES * dp_racks,
    )


def sft_model_config(capacity_factor: float, shadow_experts: ShadowExperts | None) -> GrugModelConfig:
    model = dataclasses.replace(HERO_MODEL_CONFIG, capacity_factor=capacity_factor, shadow_experts=shadow_experts)
    return with_transport_remat_mode(model)


def build_sft_run(
    *,
    run_id: str,
    initialize_from: str,
    start_step: int,
    muon_lr: float,
    adam_lr: float,
    max_grad_norm: float | None,
    replay_fraction: float,
    dp_racks: int,
    router_bias_mode: RouterBiasMode,
    capacity_factor: float,
    shadow_experts: ShadowExperts | None,
    stop_after_steps: int | None = None,
    eval_every: int = 0,
    checkpoint_root: str | None = None,
    expert_placement: ExpertPlacement | None = None,
    version: str | None = None,
    resources: ResourceConfig | None = None,
    checkpoints: Literal["periodic", "final", "none"] = "periodic",
    prepared_data: PreparedData | None = None,
    updates: int | None = None,
    stores_manifest: Path = SFT_STORES_MANIFEST,
    expert_bank_lr_multiplier: float = 1.0,
    target_block_size: int = SFT_TARGET_BLOCK_SIZE,
    replay_store: ArtifactStep[Artifact] | None = None,
    replay_length_stats: ArtifactStep[Artifact] | None = None,
    final_turn_caches: Sequence[FinalTurnPasses] = (),
) -> ArtifactStep[HeroThroughputResult]:
    """Build the hero SFT run that continues ``initialize_from`` at ``start_step``.

    ``stop_after_steps`` bounds a smoke test to that many updates of the schedule, keeping its horizon.
    ``stores_manifest`` lists the SFT stores of the Harrier store plan.
    ``updates`` sets the optimizer horizon and decay. On the Harrier store plan it trains the first
    ``updates`` of the one-epoch mixture; unset, it trains the whole epoch.
    ``prepared_data`` replaces the Harrier store plan with a published LM data manifest. A manifest
    defines no epoch, so ``updates`` is then required; the mixture clock starts at ``start_step``.
    ``final_turn_caches`` adds pre-packed final-turn caches to the store plan, each read its number of passes;
    the block plan counts their draws with the stores, so replay keeps its share.
    ``checkpoint_root`` puts every checkpoint, permanent ones included, below one lifecycle-managed prefix.
    ``checkpoints`` selects periodic saves, a single final save, or training without checkpoint writes.
    ``eval_every`` counts absolute steps, so the first eval lands on the first multiple after ``start_step``;
    the trainer's first-step eval never fires on a restored run. ``capacity_factor`` replaces the hero's routed
    expert capacity; with a frozen bias, SFT data overflows the hero's 1.5. ``shadow_experts`` takes each EP
    group's most-loaded experts out of that capacity. ``expert_placement`` renumbers the
    routed experts of ``initialize_from`` so each capacity block carries a similar load.
    ``expert_bank_lr_multiplier`` scales ``muon_lr`` for the scanned routed expert banks only.
    ``target_block_size`` sets the sequences per mixture block. One epoch fills whole blocks, so it decides how
    close the replay share gets to ``replay_fraction``.
    ``replay_store`` and ``replay_length_stats`` replace the Harrier store and its length statistics as the
    replay source; the store holds one cache per cooldown cell, at the Harrier store's cell paths.
    """
    allocation = sft_resources(dp_racks)
    if prepared_data is not None and updates is None:
        raise ValueError("prepared_data defines no epoch, so it requires updates")
    if prepared_data is not None and replay_fraction != 0:
        raise ValueError("prepared_data carries its own mixture, so replay_fraction must be 0")
    if prepared_data is not None and final_turn_caches:
        raise ValueError("final_turn_caches extend the store plan, not prepared_data")
    if any(item.passes <= 0 or item.packed_sequences <= 0 for item in final_turn_caches):
        raise ValueError("final_turn_caches need positive passes and packed sequence counts")
    if len({item.name for item in final_turn_caches}) != len(final_turn_caches):
        raise ValueError("final_turn_caches names must be unique")
    if prepared_data is not None and prepared_data.tokenizer != SFT_TOKENIZER:
        raise ValueError("prepared_data.tokenizer must match the Mochi SFT tokenizer")
    if (replay_store is None) != (replay_length_stats is None):
        raise ValueError("replay_store and replay_length_stats describe the same caches, so set both or neither")
    if prepared_data is not None and replay_store is not None:
        raise ValueError("prepared_data carries its own mixture, so it takes no replay_store")
    if muon_lr <= 0 or adam_lr <= 0:
        raise ValueError("learning rates must be positive")
    if expert_placement is not None and not expert_placement.permutes(initialize_from):
        raise ValueError(f"the expert placement permutes {expert_placement.source_checkpoint}, not {initialize_from}")
    if capacity_factor <= 0:
        raise ValueError(f"capacity_factor must be positive, got {capacity_factor}")
    model = sft_model_config(capacity_factor, shadow_experts)
    context_axis_size = HERO_CONTEXT_AXIS_SIZE
    expert_axis_size = hero_expert_axis_size(context_axis_size)
    if expert_placement is not None:
        # Fail before scheduling racks; the trainer checks again against the mesh it builds.
        expert_placement.validate_for(
            num_layers=model.num_layers, num_experts=model.num_experts, expert_axis_size=expert_axis_size
        )
    batch_size = hero_rack_batch_size(model.max_seq_len) * dp_racks
    if prepared_data is None:
        stores = load_sft_stores(stores_manifest)
        plan = plan_sft_mixture(
            stores,
            batch_size=batch_size,
            replay_fraction=replay_fraction,
            target_block_size=target_block_size,
            final_turn=final_turn_caches,
        )
        if updates is None:
            updates = plan.steps
        elif not 0 < updates <= plan.steps:
            raise ValueError(f"updates={updates} must be within the {plan.steps}-update epoch")
    assert updates is not None
    decay_steps = _sft_decay_steps(updates)
    num_train_steps = start_step + updates
    stop_step = num_train_steps if stop_after_steps is None else start_step + stop_after_steps
    if stop_step > num_train_steps:
        raise ValueError(f"stop_after_steps={stop_after_steps} is past the {updates}-update schedule")

    # The restored optimizer state comes from the hero's pretraining recipe, which fixes beta2 and epsilon.
    _, pretrain_optimizer = build_hero_configs(
        num_train_steps=HERO_SCHEDULE_STEPS,
        batch_size=hero_rack_batch_size(model.max_seq_len) * LADDER_RACKS["d6144"],
    )
    optimizer = dataclasses.replace(
        pretrain_optimizer,
        learning_rate=muon_lr,
        adam_lr=adam_lr,
        warmup=0,
        decay=decay_steps,
        min_lr_ratio=SFT_MIN_LR_RATIO,
        weight_decay=0.0,
        gate_router_weight_decay=0.0,
        schedule_extension=None,
        expert_bank_lr_multiplier=expert_bank_lr_multiplier,
    )
    batch_axes = validated_batch_axis_size(
        device_count=HERO_RACK_GPUS * dp_racks,
        dp_racks=dp_racks,
        batch_size=batch_size,
        context_axis_size=context_axis_size,
        expert_axis_size=expert_axis_size,
    )
    validate_model_split(model, context_axis_size=context_axis_size, expert_axis_size=expert_axis_size)
    grug_trainer = dataclasses.replace(
        hero_grug_trainer_config(
            replica_axis_size=dp_racks,
            training_data_mode=TrainingDataMode.MIXTURE,
            watch_mode=WatchMode.INLINE,
            save_checkpoints=checkpoints != "none",
            max_grad_norm=max_grad_norm,
            context_axis_size=context_axis_size,
            expert_axis_size=expert_axis_size,
            balance_attention_rows=HERO_BALANCE_ATTENTION_ROWS,
            gc_interval=100,
        ),
        router_bias_mode=router_bias_mode,
        special_tokens=special_token_init(start_step),
        expert_placement=expert_placement,
    )
    train_resources = allocation if resources is None else resources
    name = f"grug/{run_id}"
    version = resolve_version(name, version)
    if prepared_data is None:
        validation = validation_datasets() if eval_every > 0 else []
        harrier_store = replay_store or HARRIER_MIX_2026_08_18_STORE
        length_statistics = replay_length_stats or harrier_length_statistics()
        final_turn_deps = tuple(item.cache for item in final_turn_caches)
        data_deps = (harrier_store, length_statistics, *validation, *final_turn_deps)
    else:
        data_deps = (prepared_data.step,)
    logger.info(
        "Hero SFT %s: %d updates of %d sequences, data %s, decay over the last %d updates, "
        "router bias %s, capacity factor %g",
        run_id,
        updates,
        batch_size,
        prepared_data.step.name if prepared_data is not None else stores_manifest.name,
        decay_steps,
        router_bias_mode.value,
        capacity_factor,
    )

    def build_config(ctx: StepContext) -> GrugRunConfig:
        # A placed run keeps its checkpoints under its placement's fingerprint, so a relaunch with another
        # placement, or none, starts again from the source checkpoint; the trainer would refuse to resume them.
        root = _sft_checkpoint_root(ctx.output_path, checkpoint_root, expert_placement)
        permanent_path = prefix_join(root, "checkpoints")
        if checkpoints != "periodic":
            temporary_path = None
            resume_paths = [permanent_path] if checkpoints == "final" else []
        elif checkpoint_root is None:
            temporary_path = temporary_checkpoint_base_path(
                root, ttl_days=RESUME_CHECKPOINT_TTL_DAYS, temp_prefix=HERO_RESUME_CHECKPOINT_PREFIX
            )
            resume_paths = checkpoint_resume_paths(
                root, ttl_days=RESUME_CHECKPOINT_TTL_DAYS, temp_prefix=HERO_RESUME_CHECKPOINT_PREFIX
            )
        else:
            temporary_path = prefix_join(root, "resume")
            resume_paths = [temporary_path, permanent_path]
        trainer = hero_trainer_config(
            run_id=run_id,
            seed=0,
            train_batch_size=batch_size,
            num_train_steps=num_train_steps,
            profiler=ProfilerConfig(enabled=False),
            tracker=WandbConfig(
                save_code=False,
                entity="marin-community",
                project=SFT_WANDB_PROJECT,
                tags=[
                    "grug",
                    "moe",
                    "hero",
                    "sft",
                    _stores_tag(stores_manifest),
                    f"racks-{dp_racks}",
                    f"router-bias-{router_bias_mode.value}",
                    f"capacity-{capacity_factor:g}",
                    *([] if expert_placement is None else [_placement_label(expert_placement)]),
                    "gb200",
                ],
                group="hero-sft",
                name=run_id,
                replicate_path=ctx.output_path,
            ),
            watch=WatchConfig(interval=HERO_WATCH_INTERVAL),
            progress_watchdog=ProgressWatchdogConfig(
                step_timeout=HERO_STEP_TIMEOUT,
                process_timeout=HERO_PROCESS_STALL_TIMEOUT,
                startup_timeout=HERO_STARTUP_TIMEOUT,
            ),
            # The run's own checkpoints come first, so a retry resumes the SFT; the base starts it.
            load_checkpoint_path=[*resume_paths, initialize_from],
            load_checkpoint=True,
            checkpointer=CheckpointerConfig(
                base_path=permanent_path,
                temporary_base_path=temporary_path,
                save_interval=RESUME_SAVE_INTERVAL if checkpoints == "periodic" else None,
                keep=[{"every": 500}] if checkpoints == "periodic" else None,
                append_run_id_to_base_path=False,
                delete_old_temp_checkpoints=True,
                keep_last_temporary_checkpoints=1,
            ),
            context_axis_size=context_axis_size,
        )
        if prepared_data is None:
            replay = harrier_long_context_data_config(
                ctx=ctx,
                start_step=0,
                max_seq_len=model.max_seq_len,
                validation=[],
                stats_path=ctx.artifact_path(length_statistics),
                store=ctx.artifact_path(harrier_store),
            )
            data = sft_data_config(
                stores,
                plan,
                start_step=start_step,
                replay=replay,
                validation=validation_components(ctx, validation),
                final_turn=final_turn_components(ctx, final_turn_caches, plan),
            )
        else:
            data = _prepared_data_config(ctx, prepared_data, start_step)
        return GrugRunConfig(
            model=model,
            termination_grace_seconds=None if ctx.is_fingerprint else HERO_TERMINATION_GRACE_SECONDS,
            data=data,
            resources=ctx.runtime_arg("train_resources"),
            tensorstore_cache_bytes=HERO_TENSORSTORE_CACHE_BYTES,
            optimizer=optimizer,
            trainer=dataclasses.replace(grug_trainer, trainer=trainer),
            eval=(
                GrugEvalConfig(
                    steps_per_eval=eval_every,
                    eval_batch_size=batch_axes,
                    eval_current=False,
                    eval_ema=False,
                    compute_bpb=True,
                    dropless_eval=True,
                )
                if eval_every > 0
                else None
            ),
            stop_after_steps=stop_step,
            processes_per_task=HERO_PROCESSES_PER_TASK,
        )

    return ArtifactStep(
        name=user_namespaced_name(name, version),
        version=version,
        artifact_type=HeroThroughputResult,
        run=run_grug,
        build_config=build_config,
        deps=data_deps,
        runtime_args={"train_resources": train_resources},
    )


def _stores_tag(manifest: Path) -> str:
    """W&B tag of a store manifest: ``hero_sft_stores_2026_09_29.json`` is ``full-ab-2026.09.29``."""
    date = manifest.stem.removeprefix("hero_sft_stores_")
    if date == manifest.stem:
        raise ValueError(f"store manifest {manifest.name} is not named hero_sft_stores_<date>.json")
    return f"full-ab-{date.replace('_', '.')}"


def _placement_label(placement: ExpertPlacement) -> str:
    """Names a placed run's checkpoint directory and W&B tag."""
    return f"expert-placement-{placement.fingerprint}"


def _placement_path(base: str, placement: ExpertPlacement) -> str:
    return prefix_join(base, _placement_label(placement))


def permanent_checkpoint_dir(output: str, checkpoint_root: str | None, placement: ExpertPlacement | None) -> str:
    """Return the directory shared by training and export for permanent checkpoints."""
    return prefix_join(_sft_checkpoint_root(output, checkpoint_root, placement), "checkpoints")


def _sft_checkpoint_root(output: str, checkpoint_root: str | None, placement: ExpertPlacement | None) -> str:
    root = output if checkpoint_root is None else checkpoint_root
    return _placement_path(root, placement) if placement is not None else root


def _grad_norm(value: str) -> float | None:
    if value == "none":
        return None
    norm = float(value)
    if norm <= 0:
        raise click.BadParameter("must be positive or 'none'")
    return norm


@click.command()
@click.option("--run-id", required=True, help="Run identifier for artifact and W&B names.")
@click.option("--initialize-from-checkpoint", "initialize_from", required=True, help="Complete pretraining checkpoint.")
@click.option("--muon-lr", type=click.FloatRange(min=0, min_open=True), required=True, help="Peak MuonH/AdamH rate.")
@click.option("--adam-lr", type=click.FloatRange(min=0, min_open=True), required=True, help="Peak Adam rate.")
@click.option("--max-grad-norm", "max_grad_norm", required=True, help="Global gradient-norm clip, or 'none'.")
@click.option(
    "--replay-fraction",
    type=click.FloatRange(min=0, max=1, min_open=True, max_open=True),
    required=True,
    help="Target share of each block drawn from replay; the block count rounds it.",
)
@click.option("--dp-racks", type=click.IntRange(min=1), required=True, help="Data-parallel NVL72 racks.")
@click.option(
    "--stop-after-steps",
    type=click.IntRange(min=1),
    default=None,
    help="Stop after this many updates of the one-epoch schedule (smoke tests). Unset runs the epoch.",
)
@click.option(
    "--router-bias",
    type=click.Choice([mode.value for mode in RouterBiasMode]),
    default=RouterBiasMode.FROZEN.value,
    show_default=True,
    help="'frozen' keeps the restored bias (the 10.05 recipe); 'update' keeps quantile balancing on.",
)
@click.option(
    "--capacity-factor",
    type=click.FloatRange(min=0, min_open=True),
    default=SFT_CAPACITY_FACTOR,
    show_default=True,
    help=f"Routed expert capacity per shard as a multiple of the even share; the hero trained at "
    f"{HERO_MODEL_CONFIG.capacity_factor:g}. The default leaves HBM for the shadow buffer.",
)
@click.option(
    "--shadow-count",
    type=click.IntRange(min=0),
    default=SFT_SHADOW_EXPERTS.count,
    show_default=True,
    help=f"Most-loaded experts per EP group computed outside the all-to-all, with "
    f"{SFT_SHADOW_EXPERTS.rows_per_token:g} rows per token; 0 sends every assignment through the transport.",
)
@click.option(
    "--eval-every",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Dropless eval at every multiple of this absolute step; 0 disables evaluation.",
)
@click.option(
    "--checkpoint-root",
    default=None,
    help="Put all checkpoints below this prefix, e.g. a tmp/ttl=3d path for a smoke test.",
)
@click.option(
    "--expert-placement",
    "expert_placement_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Expert placement JSON from `expert_placement.py`; renumbers the start checkpoint's routed experts.",
)
@build_options
def main(
    run_id: str,
    initialize_from: str,
    muon_lr: float,
    adam_lr: float,
    max_grad_norm: str,
    replay_fraction: float,
    dp_racks: int,
    stop_after_steps: int | None,
    router_bias: str,
    capacity_factor: float,
    shadow_count: int,
    eval_every: int,
    checkpoint_root: str | None,
    expert_placement_path: Path | None,
) -> ArtifactStep[HeroThroughputResult]:
    return build_sft_run(
        run_id=run_id,
        initialize_from=initialize_from,
        start_step=checkpoint_step(initialize_from),
        muon_lr=muon_lr,
        adam_lr=adam_lr,
        max_grad_norm=_grad_norm(max_grad_norm),
        replay_fraction=replay_fraction,
        dp_racks=dp_racks,
        router_bias_mode=RouterBiasMode(router_bias),
        capacity_factor=capacity_factor,
        shadow_experts=(dataclasses.replace(SFT_SHADOW_EXPERTS, count=shadow_count) if shadow_count > 0 else None),
        stop_after_steps=stop_after_steps,
        eval_every=eval_every,
        checkpoint_root=checkpoint_root,
        expert_placement=(
            None if expert_placement_path is None else ExpertPlacement.from_json(expert_placement_path.read_text())
        ),
    )


if __name__ == "__main__":
    main()
