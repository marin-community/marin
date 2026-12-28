# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Harrier followed by the selected September mixture on the 2026.08.18 data store.

Training starts with the evaluated 2026.08.17.1 weights, then switches to the mixture in
https://github.com/marin-community/marin/issues/9126. The store and its
per-cell token counts differ: ``store_4d2e363d`` rebuilds ``store_81e7e39a`` with 16 sources exempt
from fuzzy dedup instead of one (``dna/functional-regions``). The two builds are otherwise the same,
with 40 clusters, 5 quality levels, 200 cells, and 384 tasks. Every cell keeps or increases its
token count, 23.01T to 23.11T overall. The original Harrier weights reached at most 2.09 epochs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from levanter.data.text.datasets import DatasetComponent, LmDataConfig
from levanter.data.text.formats import TextLmDatasetFormat
from marin.execution.lazy import ArtifactStep, StepContext
from marin.processing.tokenize.tokenize import TokenizedCache
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.moe.launch_datakit_moe_mix import (
    _MIXTURE_BLOCK_SIZE,
    _phase_1_start_step,
    _simulated_epoching_budgets,
    _val_component,
)
from experiments.marin_tokenizer import marin_tokenizer

PRETRAIN_TOKENS = 15_000_000_000_000
COOLDOWN_TOKENS = 3_750_000_000_000
TOTAL_TOKENS = PRETRAIN_TOKENS + COOLDOWN_TOKENS
HARRIER_MIX_2026_08_18_TAG = "harrier-mix-2026.08.18-to-996f4891"
# Simulated epoching stretches a short run's mixture as if it were a larger budget. Above this analytic
# training-FLOP budget the run is expensive enough that we want maximally-real data over a simulated
# larger run, so it trains on the raw mixture instead.
SIMULATED_EPOCHING_MAX_FLOPS = 1e23

HARRIER_MIX_2026_08_18_STORE = ArtifactStep.adopt(
    "datakit/store/harrier-all-sources-k40-q5-fuzzy-dedup-exempt16",
    "2026.08.18",
    source="s3://marin-us-east-02a/marin/datakit/store_4d2e363d",
)
# The 2026.08.16 build of the same 200 cells (``harrier_mix_2026_08_17_1``'s store) in marin-us-east-06a. It holds
# at least the 2026.08.18 tokens in every cell; the Mochi-vs-Belay d2048 runs read it because ``store_4d2e363d``
# is gone from every CoreWeave bucket.
HARRIER_2026_08_16_STORE_US_EAST_06A = ArtifactStep.adopt(
    "datakit/store/harrier-all-sources-k40-q5-us-east-06a",
    "2026.08.16",
    source="s3://marin-us-east-06a/marin/datakit/store_0381a974",
)


@dataclass(frozen=True)
class _HarrierMixSpec:
    tokenizer: str
    candidate_store_uri: str
    available_tokens: tuple[tuple[str, int], ...]
    phase_weights: tuple[tuple[tuple[str, float], ...], ...]


def _load_spec() -> _HarrierMixSpec:
    raw = json.loads(Path(__file__).with_name("harrier_mix_2026_08_18.json").read_text())
    return _HarrierMixSpec(
        tokenizer=raw["tokenizer"],
        candidate_store_uri=raw["candidate_store_uri"],
        available_tokens=tuple(raw["available_tokens"].items()),
        phase_weights=tuple(tuple(phase["weights"].items()) for phase in raw["phases"]),
    )


_SPEC = _load_spec()
# Same relative switch for every rung; the 390251-step hero switches after checkpoint 108000.
_MIXTURE_SWITCH_FRACTION = 108_000 / 390_251


def _validate_spec(spec: _HarrierMixSpec) -> None:
    available_tokens = dict(spec.available_tokens)
    phase_weights = tuple(dict(weights) for weights in spec.phase_weights)
    cells = set(available_tokens)
    if len(phase_weights) != 3:
        raise ValueError("Harrier must have initial, main, and cooldown phases")
    initial_tokens = TOTAL_TOKENS * _MIXTURE_SWITCH_FRACTION
    phase_budgets = (initial_tokens, PRETRAIN_TOKENS - initial_tokens, COOLDOWN_TOKENS)
    if spec.tokenizer != marin_tokenizer:
        raise ValueError("Harrier 2026.08.18 must use the Marin tokenizer")
    if spec.candidate_store_uri != HARRIER_MIX_2026_08_18_STORE.adopt_source:
        raise ValueError("Harrier 2026.08.18 store does not match its adopted artifact")
    for phase, weights in enumerate(phase_weights):
        if set(weights) != cells or not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9):
            raise ValueError(f"Harrier 2026.08.18 phase {phase} is not a dense simplex")
    cumulative_epochs = {
        cell: (
            sum(tokens * weights[cell] for tokens, weights in zip(phase_budgets, phase_weights, strict=True))
            / available_tokens[cell]
        )
        for cell in cells
    }
    if max(cumulative_epochs.values()) > 8.0 + 1e-8:
        raise ValueError("Harrier 2026.08.18 exceeds the eight-epoch cap")


_validate_spec(_SPEC)


class HarrierMix(StrEnum):
    """Main and cooldown weights of a Harrier run; the initial phase is unchanged."""

    SELECTED = "selected"
    """The selected September main and cooldown weights."""
    ISOTONIC = "isotonic"
    """Selected, with each cluster's sampling rate made non-decreasing in quality (pool-adjacent-violators over
    q0-q4, weighted by availability), keeping every cluster's total."""
    REVISED = "revised"
    """Isotonic, plus the mixture audit's fixes: c13q0 and c27q0 dropped, c28q4 and c13q3 capped, c26 and c33
    (European-language PDFs, Japanese) raised to half their store share."""
    PROPORTIONAL = "proportional"
    """Every cell at its share of the store in both phases."""
    OPEN_RECIPE = "open-recipe"
    """The PreTrainBench #1 (GPT-6.3 Astra seed 1) realized family shares mapped onto the Harrier clusters, one mix
    for both phases, quality-weighted within each family, synthetic agent transcripts and machine logs dropped."""
    OPEN_RECIPE_ENGLISH = "open-recipe-english"
    """``OPEN_RECIPE`` without its multilingual family (c26, c33), the other families renormalized."""


# Mixture-audit fixes for HarrierMix.REVISED: cells dropped, (cell, cap on its phase share, cells taking the excess
# equally), and the clusters raised to a fraction of their store share (added to q3/q4 by availability).
_REVISED_DROPPED = ("c13q0", "c27q0")
_REVISED_CAPS = (
    ("c28q4", 0.042, ("c28q3", "c32q4")),
    ("c13q3", 0.033, ("c13q4", "c14q3", "c14q4")),
)
_REVISED_RAISED_CLUSTERS = ("c26", "c33")
_REVISED_RAISED_STORE_FRACTION = 0.5


def _quality_cells(cluster: str) -> list[str]:
    return [f"{cluster}q{quality}" for quality in range(5)]


def _isotonic_rates(rates: list[float], weights: list[float]) -> list[float]:
    """Weighted pool-adjacent-violators fit of a non-decreasing sequence."""
    blocks = [[rate, weight, 1] for rate, weight in zip(rates, weights, strict=True)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            (r0, w0, n0), (r1, w1, n1) = blocks[i], blocks[i + 1]
            blocks[i : i + 2] = [[(r0 * w0 + r1 * w1) / (w0 + w1), w0 + w1, n0 + n1]]
            i = max(i - 1, 0)
        else:
            i += 1
    return [rate for rate, _, count in blocks for _ in range(count)]


def _normalized(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    return {cell: weight / total for cell, weight in weights.items()}


def _isotonic_weights(weights: dict[str, float], available: dict[str, int]) -> dict[str, float]:
    clusters = sorted({cell[:3] for cell in available})
    out = {}
    for cluster in clusters:
        cells = _quality_cells(cluster)
        rates = _isotonic_rates([weights[c] / available[c] for c in cells], [float(available[c]) for c in cells])
        out.update({cell: rate * available[cell] for cell, rate in zip(cells, rates, strict=True)})
    return _normalized(out)


def _revised_weights(weights: dict[str, float], available: dict[str, int]) -> dict[str, float]:
    out = dict(_isotonic_weights(weights, available))
    for cell in _REVISED_DROPPED:
        out[cell] = 0.0
    out = _normalized(out)
    for cell, cap, sinks in _REVISED_CAPS:
        excess = max(out[cell] - cap, 0.0)
        out[cell] -= excess
        for sink in sinks:
            out[sink] += excess / len(sinks)
    total_available = sum(available.values())
    for cluster in _REVISED_RAISED_CLUSTERS:
        cells = _quality_cells(cluster)
        target = _REVISED_RAISED_STORE_FRACTION * sum(available[c] for c in cells) / total_available
        added = max(target - sum(out[c] for c in cells), 0.0)
        top = cells[3:]
        top_available = sum(available[c] for c in top)
        for cell in top:
            out[cell] += added * available[cell] / top_available
    return _normalized(out)


# Family shares of the PreTrainBench #1 run's realized mix (GPT-6.3 Astra seed 1, run 1211-224447-f179): ClimbMix +
# DCLM-Edu + FineWeb-Edu + FineWeb is "web"; wiki and books are one "reference" family here.
_OPEN_RECIPE_FAMILY_SHARES = {
    "web": 0.5722,
    "code": 0.1000,
    "multilingual": 0.0931,
    "discussion_news": 0.0663,
    "papers": 0.0598,
    "reference": 0.0741,
    "math": 0.0343,
}
_OPEN_RECIPE_FAMILIES = {
    "code": ("c14", "c22", "c32"),
    "multilingual": ("c26", "c33"),
    "discussion_news": ("c00", "c06"),
    "papers": ("c30",),
    "reference": ("c38",),
    "math": ("c39",),
}
# Synthetic agent transcripts (c13) and machine-emitted logs (c28) have no counterpart in the open recipe.
_OPEN_RECIPE_DROPPED_CLUSTERS = ("c13", "c28")
# Sampling rate per quality bucket relative to availability, within each family.
_OPEN_RECIPE_QUALITY_RATES = (0.0, 0.5, 1.0, 2.0, 3.0)
_OPEN_RECIPE_MAX_EPOCHS = 4.0


def _open_recipe_weights(available: dict[str, int], *, multilingual: bool) -> dict[str, float]:
    clusters = sorted({cell[:3] for cell in available})
    tagged = {cluster for members in _OPEN_RECIPE_FAMILIES.values() for cluster in members}
    families = dict(_OPEN_RECIPE_FAMILIES)
    families["web"] = tuple(c for c in clusters if c not in tagged and c not in _OPEN_RECIPE_DROPPED_CLUSTERS)
    shares = dict(_OPEN_RECIPE_FAMILY_SHARES)
    if not multilingual:
        del shares["multilingual"]
    weights = {cell: 0.0 for cell in available}
    for family, share in shares.items():
        cells = [cell for cluster in families[family] for cell in _quality_cells(cluster)]
        raw = {cell: available[cell] * _OPEN_RECIPE_QUALITY_RATES[int(cell[4])] for cell in cells}
        total = sum(raw.values())
        weights.update({cell: share * value / total for cell, value in raw.items()})
    weights = _normalized(weights)
    # Cap each cell at _OPEN_RECIPE_MAX_EPOCHS over the main+cooldown schedule, spreading the excess over the rest.
    cap = {cell: _OPEN_RECIPE_MAX_EPOCHS * available[cell] / (PRETRAIN_TOKENS + COOLDOWN_TOKENS) for cell in available}
    for _ in range(50):
        over = {cell for cell in weights if weights[cell] > cap[cell] * (1 + 1e-9)}
        if not over:
            break
        excess = sum(weights[cell] - cap[cell] for cell in over)
        for cell in over:
            weights[cell] = cap[cell]
        free = {cell: w for cell, w in weights.items() if w > 0 and cell not in over and w < cap[cell]}
        free_total = sum(free.values())
        for cell, w in free.items():
            weights[cell] += excess * w / free_total
    return weights


def harrier_mix_phase_weights(mix: HarrierMix) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Initial, main and cooldown weights of ``mix``."""
    available = dict(_SPEC.available_tokens)
    initial, main, cooldown = (dict(weights) for weights in _SPEC.phase_weights)
    if mix is HarrierMix.SELECTED:
        return initial, main, cooldown
    if mix is HarrierMix.ISOTONIC:
        return initial, _isotonic_weights(main, available), _isotonic_weights(cooldown, available)
    if mix is HarrierMix.REVISED:
        return initial, _revised_weights(main, available), _revised_weights(cooldown, available)
    if mix is HarrierMix.PROPORTIONAL:
        proportional = _normalized({cell: float(tokens) for cell, tokens in available.items()})
        return initial, proportional, dict(proportional)
    if mix in (HarrierMix.OPEN_RECIPE, HarrierMix.OPEN_RECIPE_ENGLISH):
        weights = _open_recipe_weights(available, multilingual=mix is HarrierMix.OPEN_RECIPE)
        return initial, weights, dict(weights)
    raise ValueError(f"unknown Harrier mix {mix}")


def max_cell_epochs(mix: HarrierMix, *, skip_initial_phase: bool) -> float:
    """Largest per-cell epoch count of ``mix`` over the full 18.75T-token Harrier schedule."""
    available = dict(_SPEC.available_tokens)
    initial, main, cooldown = harrier_mix_phase_weights(mix)
    initial_tokens = 0.0 if skip_initial_phase else TOTAL_TOKENS * _MIXTURE_SWITCH_FRACTION
    budgets = ((initial_tokens, initial), (PRETRAIN_TOKENS - initial_tokens, main), (COOLDOWN_TOKENS, cooldown))
    return max(sum(tokens * weights[cell] for tokens, weights in budgets) / available[cell] for cell in available)


def harrier_mix_2026_08_18_data_config(
    *,
    ctx: StepContext,
    total_steps: int,
    batch_size: int,
    max_seq_len: int,
    experiment_flops: float,
    validation: Sequence[ArtifactStep[TokenizedCache]],
    store: ArtifactStep = HARRIER_MIX_2026_08_18_STORE,
    shuffle: bool | None = None,
    skip_initial_phase: bool = False,
    mix: HarrierMix = HarrierMix.SELECTED,
) -> LmDataConfig:
    """Start on Harrier, switch to the selected September mixture at 108000/390251 of training.

    Both transitions align to mixture blocks; the selected cooldown still starts around 80%.

    Simulated epoching is on by default; it is dropped once ``experiment_flops`` (the run's analytic
    training-FLOP budget) exceeds ``SIMULATED_EPOCHING_MAX_FLOPS``, so an expensive run trains on the
    raw mixture rather than a simulated larger budget.

    ``store`` is the cell store to read. ``shuffle`` overrides the loader's default per-cell shuffle (True: a full
    permutation of each cell). ``skip_initial_phase`` drops the Harrier phase: the main mixture runs from step 0 to the
    cooldown. ``mix`` picks the main and cooldown weights (``HarrierMix``).
    """
    available_tokens = dict(_SPEC.available_tokens)
    phase_weights = harrier_mix_phase_weights(mix)
    components = {
        cell: DatasetComponent(
            source=None,
            cache_dir=prefix_join(
                ctx.artifact_path(store),
                f"cluster={int(cell[1:3])}/quality={int(cell[4])}",
            ),
            format=TextLmDatasetFormat(),
            tags=[cell],
            flat_cache=True,
        )
        for cell in available_tokens
    }
    if ctx.is_fingerprint:
        val_components = {item.name: _val_component(ctx.artifact_path(item)) for item in validation}
    else:
        val_components = {item.name: ctx.resolved(item).as_component() for item in validation}
    collisions = components.keys() & val_components.keys()
    if collisions:
        raise ValueError(f"validation components collide with Harrier buckets: {sorted(collisions)}")
    target_budget, experiment_budget = _simulated_epoching_budgets(
        total_steps=total_steps,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        target_budget=TOTAL_TOKENS,
        enable_simulated_epoching=experiment_flops <= SIMULATED_EPOCHING_MAX_FLOPS,
    )

    step_multiple = _MIXTURE_BLOCK_SIZE // math.gcd(_MIXTURE_BLOCK_SIZE, batch_size)
    switch_step = math.ceil(total_steps * _MIXTURE_SWITCH_FRACTION / step_multiple) * step_multiple
    cooldown_step = _phase_1_start_step(total_steps, batch_size)
    val_zero_weights = {name: 0.0 for name in val_components}
    # A short diagnostic can round both transitions to the same block; cooldown wins there.
    stage_starts = (0, switch_step, cooldown_step)
    if skip_initial_phase:
        stage_starts, phase_weights = (0, cooldown_step), phase_weights[1:]
    stages = {step: {**weights, **val_zero_weights} for step, weights in zip(stage_starts, phase_weights, strict=True)}
    shuffle_args = {} if shuffle is None else {"shuffle": shuffle}
    return LmDataConfig(
        tokenizer=marin_tokenizer,
        cache_dir=None,
        components={**components, **val_components},
        train_weights=sorted(stages.items()),
        auto_build_caches=False,
        mixture_block_size=_MIXTURE_BLOCK_SIZE,
        target_budget=target_budget,
        experiment_budget=experiment_budget,
        **shuffle_args,
    )
