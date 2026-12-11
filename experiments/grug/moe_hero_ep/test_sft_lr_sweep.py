# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import math

import numpy as np
import pytest
from marin.execution.build_context import BuildContext, VersionCodex, build_context
from marin.execution.lazy import materialized_config

from experiments.grug.moe_hero_ep import launch_h100_ladder_sft
from experiments.grug.moe_hero_ep.launch_h100_ladder_sft import LadderSftVariant
from experiments.grug.moe_hero_ep.launch_hero_sft import SFT_DECAY_FRACTION, SFT_POOLED_COMPONENT
from experiments.grug.moe_hero_ep.score_held_out import assistant_mask, pack
from experiments.grug.moe_hero_ep.sft_lr_forecast import PRE_SFT, RungScore, forecast_ratios, held_out_losses
from experiments.grug.moe_hero_ep.sft_lr_sweep import sft_lr_sweep
from experiments.grug.moe_hero_ep.train import SpecialTokenInit

PREFIX = "s3://bucket/marin"
START = {"d512": "s3://bucket/marin/grug/d512-ctx262k/2026.12.11"}


@pytest.fixture
def sweep(monkeypatch):
    """Build sweeps without fetching the SFT tokenizer that the special-token reseed reads."""
    monkeypatch.setattr(
        launch_h100_ladder_sft,
        "special_token_init",
        lambda start_step: SpecialTokenInit((1,), (2,), start_step, lr_multiplier=5.0),
    )

    def build(lr_multipliers, data_seeds, base):
        with build_context(BuildContext(versions=VersionCodex(default="dev"))):
            return sft_lr_sweep(("d512",), lr_multipliers, data_seeds, base, START)

    return build


def test_tenth_budget_sweep_point_shortens_the_schedule_and_rebalances_the_mixture(sweep):
    mochi, point = sweep((1.0, 10.0), (None,), LadderSftVariant())
    (short,) = sweep((10.0,), (None,), LadderSftVariant(adam_muon_ratio=0.25, budget_fraction=0.1, replay_fraction=0.1))
    mochi, point, short = (materialized_config(run, PREFIX) for run in (mochi, point, short))

    # Both start from the rung's 262K checkpoint, so they share a start step.
    start = mochi.trainer.special_tokens.start_step
    assert short.trainer.special_tokens.start_step == start
    mochi_steps = mochi.trainer.trainer.num_train_steps - start
    short_steps = short.trainer.trainer.num_train_steps - start
    assert short_steps == round(0.1 * mochi_steps)
    assert short.optimizer.decay == max(2, round(SFT_DECAY_FRACTION * short_steps))
    assert short.stop_after_steps == short.trainer.trainer.num_train_steps

    assert point.optimizer.learning_rate == pytest.approx(10 * mochi.optimizer.learning_rate)
    assert point.optimizer.adam_lr == pytest.approx(point.optimizer.learning_rate)
    assert short.optimizer.adam_lr == pytest.approx(0.25 * short.optimizer.learning_rate)

    weights = short.data.train_weights
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights[SFT_POOLED_COMPONENT] == pytest.approx(0.9)
    # Replay keeps its own mixture; only its total share changes.
    replay = {name: weight for name, weight in weights.items() if name != SFT_POOLED_COMPONENT}
    mochi_replay = {n: w for n, w in mochi.data.train_weights.items() if n != SFT_POOLED_COMPONENT}
    scale = sum(replay.values()) / sum(mochi_replay.values())
    assert replay == pytest.approx({name: scale * weight for name, weight in mochi_replay.items()})


def test_sweep_points_never_share_an_artifact_and_mochis_recipe_keeps_its_name(sweep):
    full = sweep((1.0, 8.0, 16.0), (None, 1, 2), LadderSftVariant())
    tenth = sweep((1.0, 8.0, 16.0), (None, 1, 2), LadderSftVariant(budget_fraction=0.1, replay_fraction=0.1))
    low_adam = sweep((1.0, 8.0), (None,), LadderSftVariant(adam_muon_ratio=0.25))
    names = [run.name for run in (*full, *tenth, *low_adam)]

    assert len(set(names)) == len(names)
    assert full[0].name.endswith("grug/mochiko-d512-sft")


def _scores(ratio_at, *, widths=(512, 768, 1024, 1536), seeds=(0, 1), multiplier=10.0):
    scores = [RungScore(w, PRE_SFT, 0, sft_loss=2.0 * (w / 512) ** -0.5, replay_loss=1.5) for w in widths]
    for seed in seeds:
        for w, before in zip(widths, scores[: len(widths)], strict=True):
            scores.append(RungScore(w, multiplier, seed, before.sft_loss * ratio_at(w, seed), before.replay_loss * 1.04))
    return scores


def test_forecast_extrapolates_the_sft_ratio_as_a_power_law_and_holds_the_replay_ratio():
    # Each seed's ratio is an exact power law in width, so the forecast must land on it at the target.
    scores = _scores(lambda width, seed: (0.9 + 0.02 * seed) * (width / 512) ** -0.25)

    (forecast,) = forecast_ratios(scores, target_width=6144)

    per_seed = [(0.9 + 0.02 * seed) * (6144 / 512) ** -0.25 for seed in (0, 1)]
    assert forecast.target_sft_ratio == pytest.approx(np.mean(per_seed))
    assert forecast.target_sft_ratio_sd == pytest.approx(np.std(per_seed, ddof=1))
    assert forecast.width_exponent == pytest.approx(-0.25)
    assert forecast.target_replay_ratio == pytest.approx(1.04)


def test_forecast_ignores_a_seed_missing_a_rung_and_ranks_the_lowest_sft_ratio_first():
    complete = _scores(lambda width, seed: 0.8 * (width / 512) ** -0.2, seeds=(0,), multiplier=16.0)
    worse = [s for s in _scores(lambda width, seed: 0.95, seeds=(0,), multiplier=1.0) if s.lr_multiplier != PRE_SFT]
    partial = [
        dataclasses.replace(score, data_seed=1, sft_loss=100.0)
        for score in complete
        if score.lr_multiplier == 16.0 and score.width != 1536
    ]

    best, rule = forecast_ratios([*complete, *worse, *partial], target_width=6144)

    assert (best.lr_multiplier, rule.lr_multiplier) == (16.0, 1.0)
    assert len(best.sft_ratio) == 1
    assert best.target_sft_ratio == pytest.approx(0.8 * (6144 / 512) ** -0.2)
    assert math.isnan(best.target_sft_ratio_sd)


def test_held_out_losses_weight_documents_by_tokens_and_split_sft_from_replay():
    documents = [
        {"set": "sft/source/a", "tokens": "100", "nll": "50"},
        {"set": "sft/pooled", "tokens": "300", "nll": "450"},
        {"set": "pretrain/c30q4", "tokens": "10", "nll": "7"},
    ]

    sft_loss, replay_loss = held_out_losses(documents)

    assert sft_loss == pytest.approx(500 / 400)
    assert replay_loss == pytest.approx(0.7)


def test_pack_places_every_document_once_within_the_row_length():
    lengths = [700, 300, 300, 650, 50, 1000]

    rows = pack(lengths, row_len=1000)

    assert sorted(index for row in rows for index in row) == list(range(len(lengths)))
    assert all(sum(lengths[index] for index in row) <= 1000 for row in rows)
    assert len(rows) == 3
    with pytest.raises(ValueError, match="over the 1000-token row"):
        pack([1001], row_len=1000)


def test_assistant_mask_covers_message_bodies_through_end_of_turn_only():
    header, end_of_turn = (7, 8), 9
    # A user turn, the header, a body ending in end-of-turn, a user turn, the header, an unterminated body.
    ids = [1, 5, 9, 7, 8, 20, 21, 9, 5, 9, 7, 8, 22]

    mask = assistant_mask(ids, header, end_of_turn)

    assert mask.tolist() == [False] * 5 + [True] * 3 + [False] * 4 + [True]
