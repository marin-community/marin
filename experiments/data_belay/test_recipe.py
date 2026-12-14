# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.data_belay.__main__ import LAUNCH_VERSION
from experiments.data_belay.results import trained_mix
from experiments.grug.fast_track.launch import RecipePhase, TrainRecipe, build_h100_ladder_run

BASE = "s3://marin-us-east-02a/marin/datakit/hero_tok/v16384_shuf/train"
MATH = "s3://marin-us-east-02a/marin/data_belay/caches/finemath/e92b25a61673/finemath-4plus-train-4ab2d8f8d6/train"
TWO_PHASES = TrainRecipe(
    components={"base": (BASE,), "math": (MATH,)},
    phases=(RecipePhase(0.0, {"base": 1.0}), RecipePhase(0.5, {"base": 0.7, "math": 0.3})),
)


def _config(**kwargs) -> dict:
    run = build_h100_ladder_run(run_id="r", size="d512", dense=True, version=LAUNCH_VERSION, **kwargs)
    return json.loads(run.fingerprint_payload())


def test_a_stopped_run_ends_where_the_next_phase_starts():
    # A run that continues from the stop trains the next phase from its first step.
    config = _config(recipe=TWO_PHASES, stop_at=0.5)
    (first_start, first), (second_start, second) = config["data"]["train_weights"]
    assert first_start == 0 and first["base"] == 1.0
    assert (second["base"], second["math"]) == pytest.approx((0.7, 0.3))
    assert config["stop_after_steps"] == second_start
    assert 0 < second_start < config["trainer"]["trainer"]["num_train_steps"]


def test_a_resumed_run_also_searches_the_other_runs_checkpoints():
    other = "s3://marin-us-east-02a/marin/tmp/ttl=30d/data_belay/runs/first-half/checkpoints"
    paths = _config(recipe=TWO_PHASES, resume_from=other)["trainer"]["trainer"]["load_checkpoint_path"]
    assert paths[-1] == other
    assert len(paths) > 1, "the run's own checkpoints come first, so a restart after preemption resumes the run"


def test_report_judges_a_recipe_run_against_the_whole_control():
    # A recipe replaces the whole base mix, so no share of it is diluted.
    assert trained_mix(_config(recipe=TWO_PHASES)) is None
    one_phase = TrainRecipe(components=TWO_PHASES.components, phases=(RecipePhase(0.0, {"base": 0.8, "math": 0.2}),))
    assert trained_mix(_config(recipe=one_phase)) is None


@pytest.mark.parametrize(
    "phases",
    [
        (RecipePhase(0.1, {"base": 1.0}),),
        (RecipePhase(0.0, {"base": 1.0}), RecipePhase(0.0, {"math": 1.0})),
        (RecipePhase(0.0, {"base": 1.0}), RecipePhase(1.0, {"math": 1.0})),
        (RecipePhase(0.0, {"other": 1.0}),),
        (RecipePhase(0.0, {"base": 0.0}),),
    ],
)
def test_a_recipe_rejects_phases_that_do_not_cover_the_run(phases):
    with pytest.raises(ValueError):
        TrainRecipe(components=TWO_PHASES.components, phases=phases)
