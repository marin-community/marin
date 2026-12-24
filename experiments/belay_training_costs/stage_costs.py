# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Estimate a Belay recipe's GB200-hours from base pre-training through rollout search.

Gate 4 of the Belay page compares recipes at 300,000 GB200-hours of base pre-training
(``infra/marina/apps/belay/web/scaling.json``, drawn by ``front.js`` beside it). This module prices the stages
that follow under one fixed workload (context extension, supervised fine-tuning, RL learning and rollout search),
finds the largest base run whose whole recipe fits the same budget, and re-scores the recipes there.

Each run logs Belay's analytic forward FLOPs per token at its training length, and the page's ``C`` is three
times that per token. Only the softmax attention cores depend on sequence length, so the count moves to any
other length in closed form. A run's other fields give the parameter split and the caches behind the inference
roofline.

The roofline charges each operation ``max(FLOPs / peak FLOPs, HBM bytes / HBM bandwidth)`` in bf16: attention
reads its cache, recurrent mixers read and write their state, the dense weights are read once per pass and each
routed expert once per pass that reaches it. Attention FLOPs are counted as in training.
"""

import functools
import itertools
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import StrEnum

BF16_BYTES = 2
FP32_BYTES = 4
SECONDS_PER_HOUR = 3_600
# Forward plus backward, as in the page's C.
TRAINING_FORWARD_PASSES = 3

# Median search FLOPs over RL learning FLOPs by base-run FLOPs: the search shares s in Figure 3 of the Delphi
# Code+Math study (https://sadhikamalladi.github.io/blog/2026/12/16/end-to-end-scaling/), as s / (1 - s).
SEARCH_RATIO_KNOTS = (
    (3e18, 11.2),
    (9e18, 3.8),
    (1.8e19, 2.6),
    (3e19, 2.2),
    (9e19, 1.45),
    (1.8e20, 0.98),
    (3e20, 0.76),
    (1e21, 0.73),
)
# Bracket and steps of the page's bisection (hwFor in front.js).
LOG10_FLOPS_BRACKET = (17.0, 27.0)
BISECTION_STEPS = 80

# Mochiko's context schedule: the phase boundaries of the hero's 390,251-step schedule, and its 262K extension.
# experiments/grug/moe_hero_ep/launch_h100_ladder_lce.py launches ladder rungs with the same shares. They are
# pinned here so that a change to that launch leaves a workload version as it was.
MOCHI_SCHEDULE_STEPS = 390_251
MOCHI_16K_STEPS = 372_000 - 257_553
MOCHI_65K_STEPS = MOCHI_SCHEDULE_STEPS - 372_000
MOCHI_262K_STEPS = 3_240


class LocalMixer(StrEnum):
    KDA = "KDA"
    SLIDING_WINDOW = "SLIDING_WINDOW"


class MlaCache(StrEnum):
    """What a decode keeps per token for an MLA layer. Belay has no inference server, so both are priced."""

    LATENT = "latent"
    MATERIALIZED = "materialized"


class StageKind(StrEnum):
    BASE = "base"
    CONTEXT = "context"
    SFT = "sft"
    RL_UPDATES = "rl_updates"
    LOGPROB_PASSES = "logprob_passes"
    ROLLOUTS = "rollouts"


@dataclass(frozen=True)
class Run:
    """Architecture and analytic counts of one logged run."""

    name: str
    vocab_size: int
    hidden_dim: int
    num_layers: int
    global_every: int
    sliding_window: int
    max_seq_len: int
    local_mixer: LocalMixer
    num_heads: int
    attention_heads: int
    head_dim: int
    stored_kv_heads: int
    mla_latent_dim: int | None
    num_experts: int
    experts_per_token: int
    expert_params: int
    logged_forward_flops: int
    parameter_count: int
    total_tokens: int


@dataclass(frozen=True)
class AttentionGroup:
    """Softmax attention layers that see the same span: the whole sequence, or a window."""

    layers: int
    window: int | None

    def visible(self, tokens: int) -> int:
        return tokens if self.window is None else min(tokens, self.window)


@dataclass(frozen=True)
class Gpu:
    peak_flops: float
    hbm_bytes: float
    hbm_bandwidth: float


@dataclass(frozen=True)
class Rung:
    name: str
    run: Run
    base_flops: float
    bpb: float


@dataclass(frozen=True)
class Recipe:
    """One ladder of ``scaling.json``: its Paloma fit, its hero MFU and a run with its hero dimensions."""

    id: str
    name: str
    mfu: float
    loss_scale: float
    loss_exponent: float
    ratio_intercept: float
    ratio_slope: float
    hero_run: Run
    rungs: tuple[Rung, ...]


@dataclass(frozen=True)
class Scaling:
    floor: float
    gb200_hours: float
    gpu: Gpu
    reference: str
    recipes: tuple[Recipe, ...]

    def recipe(self, recipe_id: str) -> Recipe:
        return next(recipe for recipe in self.recipes if recipe.id == recipe_id)


@dataclass(frozen=True)
class ContextPhase:
    sequence_tokens: int
    share: float


@dataclass(frozen=True)
class RolloutLayout:
    """The rollouts one GPU serves at a time: their lengths, how many share a prompt, and how many it holds."""

    prompt_tokens: int
    response_tokens: int
    samples_per_prompt: int
    sequences_per_gpu: int

    @property
    def rollout_tokens(self) -> int:
        return self.prompt_tokens + self.response_tokens


@dataclass(frozen=True)
class Workload:
    """The work charged to every recipe after its base run. Shares are fractions of the base run's tokens."""

    version: str
    context_phases: tuple[ContextPhase, ...]
    sft_share: float
    sft_sequence_tokens: int
    rl_share: float
    logprob_passes: int
    rollouts: RolloutLayout
    replica_gpus: int


@dataclass(frozen=True)
class Assumptions:
    """Inputs that no measurement on Belay's architecture fixes yet."""

    # Both MFU ratios are against the recipe's base MFU, which SFT reuses.
    context_mfu_ratio: float
    rl_mfu_ratio: float

    search_ratio_scale: float
    # The share of the roofline's rate that rollout generation reaches.
    serving_efficiency: float
    mla_cache: MlaCache


@dataclass(frozen=True)
class Scenario:
    """A workload priced under one set of assumptions on one kind of GPU."""

    name: str
    workload: Workload
    assumptions: Assumptions
    gpu: Gpu


@dataclass(frozen=True)
class Replica:
    """A model on one inference replica: its GPUs, which split the routed experts evenly, and its MLA cache."""

    run: Run
    gpus: int
    mla_cache: MlaCache


@dataclass(frozen=True)
class Operation:
    """One step of a forward pass on one GPU: its FLOPs and the HBM bytes it moves."""

    flops: float
    hbm_bytes: float


@dataclass(frozen=True)
class SearchRatio:
    ratio: float
    extrapolated: bool


@dataclass(frozen=True)
class RolloutBatch:
    """One batch as one GPU of its replica runs it at the roofline: seconds, tokens, forward FLOPs and memory."""

    prefill_seconds: float
    decode_seconds: float
    prefill_tokens: float
    decode_tokens: int
    forward_flops: float
    weight_bytes: float
    cache_bytes: float
    state_bytes: float
    fits: bool


@dataclass(frozen=True)
class Stage:
    kind: StageKind
    sequence_tokens: int
    hours: float


@dataclass(frozen=True)
class Estimate:
    """Stage costs of one recipe at one base run."""

    base_flops: float
    base_tokens: float
    stages: tuple[Stage, ...]
    search: SearchRatio
    rollouts: float
    batch: RolloutBatch

    @property
    def total_hours(self) -> float:
        return sum(stage.hours for stage in self.stages)

    def hours(self, *kinds: StageKind) -> float:
        return sum(stage.hours for stage in self.stages if stage.kind in kinds)


@dataclass(frozen=True)
class Projection:
    """A recipe at the largest base run whose stages fit the budget, and its speedup over the reference."""

    recipe: Recipe
    estimate: Estimate
    bpb: float
    speedup: float


# The starting workload of the draft doc in https://github.com/marin-community/marin/pull/13823
# (docs/explanations/belay-training-costs.md): Mochiko's context schedule appended to the base run, and the Delphi
# Code+Math study's SFT and RL shares and rollout shape (16 rollouts per prompt, prompts of at most 1,024 tokens
# and responses of at most 1,536). Replicas follow the 16-GPU server of
# https://github.com/marin-community/marin/issues/11430 at 1,024 requests in flight. SFT at the base run's length
# and one log-probability pass per trained token are this module's choices.
WORKLOAD = Workload(
    version="v1",
    context_phases=(
        ContextPhase(16_384, MOCHI_16K_STEPS / MOCHI_SCHEDULE_STEPS),
        ContextPhase(65_536, MOCHI_65K_STEPS / MOCHI_SCHEDULE_STEPS),
        ContextPhase(262_144, MOCHI_262K_STEPS / MOCHI_SCHEDULE_STEPS),
    ),
    sft_share=0.005,
    sft_sequence_tokens=4_096,
    rl_share=0.01,
    logprob_passes=1,
    rollouts=RolloutLayout(prompt_tokens=1_024, response_tokens=1_536, samples_per_prompt=16, sequences_per_gpu=64),
    replica_gpus=16,
)
# Gate 4 as the page shows it today.
PRETRAINING_ONLY = replace(
    WORKLOAD, version="pre-training-only", context_phases=(), sft_share=0.0, rl_share=0.0, logprob_passes=0
)
ROOFLINE = Assumptions(
    context_mfu_ratio=1.0,
    rl_mfu_ratio=1.0,
    search_ratio_scale=1.0,
    serving_efficiency=1.0,
    mla_cache=MlaCache.LATENT,
)


def is_global_layer(layer: int, run: Run) -> bool:
    return (layer + 1) % run.global_every == 0 or layer == run.num_layers - 1


def attention_groups(run: Run) -> tuple[AttentionGroup, ...]:
    """The run's softmax attention layers. KDA local layers keep a recurrent state instead."""
    global_layers = sum(is_global_layer(layer, run) for layer in range(run.num_layers))
    groups = [AttentionGroup(global_layers, window=None)]
    if run.local_mixer is LocalMixer.SLIDING_WINDOW:
        groups.append(AttentionGroup(run.num_layers - global_layers, window=run.sliding_window))
    return tuple(groups)


def attention_flops_per_key(run: Run) -> int:
    """The score and the weighted value of one query and one key, at 2 FLOPs per multiply-add."""
    return 4 * run.attention_heads * run.head_dim


def attended_keys(group: AttentionGroup, cached_tokens: int, new_tokens: int) -> int:
    """Keys the ``new_tokens`` after ``cached_tokens`` attend to in one sequence, each token's own key included."""
    if group.window is None:
        return new_tokens * (2 * cached_tokens + new_tokens + 1) // 2
    growing = max(0, min(cached_tokens + new_tokens, group.window) - cached_tokens)
    return growing * (2 * cached_tokens + growing + 1) // 2 + (new_tokens - growing) * group.window


def attention_flops_per_token(run: Run, sequence_tokens: int) -> float:
    keys = sum(group.layers * attended_keys(group, 0, sequence_tokens) for group in attention_groups(run))
    return attention_flops_per_key(run) * keys / sequence_tokens


def fixed_forward_flops(run: Run) -> float:
    """Forward FLOPs per token that do not depend on sequence length: every matmul and the KDA cores."""
    return run.logged_forward_flops - attention_flops_per_token(run, run.max_seq_len)


def forward_flops_per_token(run: Run, sequence_tokens: int) -> float:
    """Belay's analytic forward FLOPs per token at ``sequence_tokens``, moved from the length the run logged."""
    return fixed_forward_flops(run) + attention_flops_per_token(run, sequence_tokens)


def routed_params(run: Run) -> int:
    return run.num_layers * run.num_experts * run.expert_params


def dense_params(run: Run) -> int:
    """Parameters every token reads: all but the embedding table and the routed experts."""
    return run.parameter_count - run.vocab_size * run.hidden_dim - routed_params(run)


def cache_bytes_per_token(replica: Replica) -> int:
    """Bytes per cached token in one softmax layer: stored K and V heads, the MLA latent, or every MLA head's K and V."""
    run = replica.run
    if run.mla_latent_dim is None:
        return 2 * run.stored_kv_heads * run.head_dim * BF16_BYTES
    if replica.mla_cache is MlaCache.LATENT:
        return run.mla_latent_dim * BF16_BYTES
    return 2 * run.attention_heads * run.head_dim * BF16_BYTES


def sequence_cache_bytes(replica: Replica, sequence_tokens: int) -> int:
    layer_tokens = sum(group.layers * group.visible(sequence_tokens) for group in attention_groups(replica.run))
    return cache_bytes_per_token(replica) * layer_tokens


def recurrent_state_bytes(run: Run) -> int:
    """Bytes of KDA state per sequence: one ``head_dim`` square per head and local layer, in fp32 as in training."""
    if run.local_mixer is not LocalMixer.KDA:
        return 0
    local_layers = sum(not is_global_layer(layer, run) for layer in range(run.num_layers))
    return local_layers * run.num_heads * run.head_dim**2 * FP32_BYTES


def distinct_experts(num_experts: int, experts_per_token: int, tokens: float) -> float:
    """Expected experts of one layer that ``tokens`` reach when each token draws its experts uniformly."""
    return num_experts * (1 - (1 - experts_per_token / num_experts) ** tokens)


def pass_operations(replica: Replica, sequences: float, new_tokens: int, cached_tokens: int) -> list[Operation]:
    """What one GPU does to add ``new_tokens`` to each of its ``sequences`` holding ``cached_tokens``.

    A prefill is one pass over the prompt, and a decode step is a pass with one new token. Every GPU of the
    replica carries the same load.
    """
    run = replica.run
    tokens = sequences * new_tokens
    routed_flops = run.num_layers * run.experts_per_token * 2 * run.expert_params
    replica_experts = distinct_experts(run.num_experts, run.experts_per_token, tokens * replica.gpus)
    expert_bytes = run.num_layers * replica_experts / replica.gpus * run.expert_params * BF16_BYTES
    operations = [
        # The dense weights are read once. The KDA cores' FLOPs are counted here.
        Operation(tokens * (fixed_forward_flops(run) - routed_flops), dense_params(run) * BF16_BYTES),
        Operation(tokens * routed_flops, expert_bytes),
        # The KDA state is read and written.
        Operation(0.0, sequences * 2 * recurrent_state_bytes(run)),
    ]
    for group in attention_groups(run):
        keys = attended_keys(group, cached_tokens, new_tokens)
        # The visible part of the cache is read once and the new entries are written.
        cache_tokens = group.visible(cached_tokens) + new_tokens
        operations.append(
            Operation(
                sequences * group.layers * attention_flops_per_key(run) * keys,
                sequences * group.layers * cache_bytes_per_token(replica) * cache_tokens,
            )
        )
    return operations


def roofline_seconds(operations: Iterable[Operation], gpu: Gpu) -> float:
    """Seconds ``gpu`` needs for ``operations`` in sequence, each bound by its compute or its HBM traffic."""
    return sum(
        max(operation.flops / gpu.peak_flops, operation.hbm_bytes / gpu.hbm_bandwidth) for operation in operations
    )


@functools.cache
def rollout_batch(replica: Replica, layout: RolloutLayout, gpu: Gpu) -> RolloutBatch:
    """Price one full batch on one GPU of ``replica``.

    Each prompt is prefilled once and shared by its samples. The prefill's last position yields the first
    response token, so ``response_tokens - 1`` decode steps follow.
    """
    run = replica.run
    sequences = layout.sequences_per_gpu
    prompts = sequences / layout.samples_per_prompt
    decode_steps = layout.response_tokens - 1
    prefill = pass_operations(replica, prompts, layout.prompt_tokens, 0)
    decode = [
        operation
        for step in range(decode_steps)
        for operation in pass_operations(replica, sequences, 1, layout.prompt_tokens + step)
    ]
    weight_bytes = (run.parameter_count - routed_params(run) * (1 - 1 / replica.gpus)) * BF16_BYTES
    # Counted per sequence at full length, an upper bound while samples share their prompt's cache.
    cache_bytes = sequences * sequence_cache_bytes(replica, layout.rollout_tokens)
    state_bytes = sequences * recurrent_state_bytes(run)
    return RolloutBatch(
        prefill_seconds=roofline_seconds(prefill, gpu),
        decode_seconds=roofline_seconds(decode, gpu),
        prefill_tokens=prompts * layout.prompt_tokens,
        decode_tokens=sequences * decode_steps,
        forward_flops=sum(operation.flops for operation in prefill + decode),
        weight_bytes=weight_bytes,
        cache_bytes=cache_bytes,
        state_bytes=state_bytes,
        fits=weight_bytes + cache_bytes + state_bytes <= gpu.hbm_bytes,
    )


def search_ratio(base_flops: float) -> SearchRatio:
    """Search FLOPs over RL learning FLOPs for a base run of ``base_flops``.

    Linear in log FLOPs and log ratio between the knots. Outside them the nearest knot is held and flagged.
    """
    (first_flops, first_ratio), (last_flops, last_ratio) = SEARCH_RATIO_KNOTS[0], SEARCH_RATIO_KNOTS[-1]
    if base_flops <= first_flops:
        return SearchRatio(first_ratio, extrapolated=base_flops < first_flops)
    if base_flops >= last_flops:
        return SearchRatio(last_ratio, extrapolated=base_flops > last_flops)
    (low_flops, low_ratio), (high_flops, high_ratio) = next(
        pair for pair in itertools.pairwise(SEARCH_RATIO_KNOTS) if base_flops <= pair[1][0]
    )
    weight = math.log(base_flops / low_flops) / math.log(high_flops / low_flops)
    return SearchRatio(low_ratio * (high_ratio / low_ratio) ** weight, extrapolated=False)


def estimate(run: Run, mfu: float, base_flops: float, scenario: Scenario) -> Estimate:
    """GB200-hours of every stage for a base run of ``base_flops`` model FLOPs on ``run``'s architecture."""
    workload, assumptions, gpu = scenario.workload, scenario.assumptions, scenario.gpu
    base_tokens = base_flops / (TRAINING_FORWARD_PASSES * run.logged_forward_flops)
    # Model FLOPs one GPU-hour delivers at the recipe's base MFU.
    hour_flops = SECONDS_PER_HOUR * gpu.peak_flops * mfu
    stages = [Stage(StageKind.BASE, run.max_seq_len, base_flops / hour_flops)]

    def training_flops(share: float, sequence_tokens: int) -> float:
        return share * base_tokens * TRAINING_FORWARD_PASSES * forward_flops_per_token(run, sequence_tokens)

    for phase in workload.context_phases:
        phase_hours = training_flops(phase.share, phase.sequence_tokens) / (hour_flops * assumptions.context_mfu_ratio)
        stages.append(Stage(StageKind.CONTEXT, phase.sequence_tokens, phase_hours))
    sft_hours = training_flops(workload.sft_share, workload.sft_sequence_tokens) / hour_flops
    stages.append(Stage(StageKind.SFT, workload.sft_sequence_tokens, sft_hours))

    layout = workload.rollouts
    rl_hour_flops = hour_flops * assumptions.rl_mfu_ratio
    update_flops = training_flops(workload.rl_share, layout.rollout_tokens)
    logprob_flops = update_flops * workload.logprob_passes / TRAINING_FORWARD_PASSES
    stages.append(Stage(StageKind.RL_UPDATES, layout.rollout_tokens, update_flops / rl_hour_flops))
    stages.append(Stage(StageKind.LOGPROB_PASSES, layout.rollout_tokens, logprob_flops / rl_hour_flops))

    # Search FLOPs are the study's ratio times the learning FLOPs. A batch of the fixed layout turns them into
    # GPU-seconds at its roofline seconds per forward FLOP, which every GPU of the replica shares.
    search = search_ratio(base_flops)
    search_flops = assumptions.search_ratio_scale * search.ratio * (update_flops + logprob_flops)
    batch = rollout_batch(Replica(run, workload.replica_gpus, assumptions.mla_cache), layout, gpu)
    batches = search_flops / batch.forward_flops
    rollout_seconds = batches * (batch.prefill_seconds + batch.decode_seconds) / assumptions.serving_efficiency
    stages.append(Stage(StageKind.ROLLOUTS, layout.rollout_tokens, rollout_seconds / SECONDS_PER_HOUR))
    return Estimate(
        base_flops=base_flops,
        base_tokens=base_tokens,
        stages=tuple(stages),
        search=search,
        rollouts=batches * layout.sequences_per_gpu,
        batch=batch,
    )


def largest_flops(holds: Callable[[float], bool]) -> float:
    """The FLOPs in the page's bracket up to which ``holds`` is true and beyond which it is false."""
    low, high = LOG10_FLOPS_BRACKET
    assert holds(10**low) and not holds(10**high), "the threshold is outside the bracket"
    for _ in range(BISECTION_STEPS):
        middle = (low + high) / 2
        if holds(10**middle):
            low = middle
        else:
            high = middle
    return 10**low


def largest_base_flops(run: Run, mfu: float, budget_hours: float, scenario: Scenario) -> float:
    """Model FLOPs of the largest base run whose stages together fit ``budget_hours``."""
    return largest_flops(lambda base_flops: estimate(run, mfu, base_flops, scenario).total_hours <= budget_hours)


def projected_bpb(recipe: Recipe, floor: float, base_flops: float) -> float:
    """The recipe's Paloma fit at ``base_flops``, in bits per byte (``Lf`` in the page's front.js)."""
    loss = floor + recipe.loss_scale * base_flops**-recipe.loss_exponent
    return loss / (recipe.ratio_intercept + recipe.ratio_slope * math.log10(base_flops))


def base_flops_for_bpb(recipe: Recipe, floor: float, bpb: float) -> float:
    """Model FLOPs of the base run at which the recipe's fit comes down to ``bpb``."""
    return largest_flops(lambda base_flops: projected_bpb(recipe, floor, base_flops) > bpb)


def projections(scaling: Scaling, scenario: Scenario) -> dict[str, Projection]:
    """Gate 4 through every stage of ``scenario``'s workload, by recipe id.

    Each recipe's base run is the largest whose stages fit the budget. Its speedup is the GB200-hours the
    reference recipe needs, through every stage, for the same projected BPB, over the budget.
    """
    reference = scaling.recipe(scaling.reference)
    projected = {}
    for recipe in scaling.recipes:
        base_flops = largest_base_flops(recipe.hero_run, recipe.mfu, scaling.gb200_hours, scenario)
        bpb = projected_bpb(recipe, scaling.floor, base_flops)
        reference_flops = base_flops_for_bpb(reference, scaling.floor, bpb)
        reference_hours = estimate(reference.hero_run, reference.mfu, reference_flops, scenario).total_hours
        projected[recipe.id] = Projection(
            recipe=recipe,
            estimate=estimate(recipe.hero_run, recipe.mfu, base_flops, scenario),
            bpb=bpb,
            speedup=reference_hours / scaling.gb200_hours,
        )
    return projected
