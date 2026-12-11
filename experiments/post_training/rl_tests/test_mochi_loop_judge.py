# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the matched loop-judge presets and their shared marker charge."""

import json

import pytest
from skyrlrecipe.documents import MISSING, get_path

from experiments.post_training.mochi_combined_105_115 import MOCHI_COMBINED_105_115
from experiments.post_training.mochi_loop_judge import MOCHI_LOOP_JUDGE
from experiments.post_training.rl_compose import _training_config
from experiments.post_training.skyrl_test_support import run_native_test

SHAPING_PREFIX = "generate/reward_shaping"
MARKER_PROBE_MODULE = "cloud.iris.tests.native_marker_charge_probe"


def test_combined_composition_preserves_ep8_proposals_and_training_protocol():
    baseline = MOCHI_LOOP_JUDGE.presets[0]
    previous = _training_config(baseline, (), baseline.model).to_skyrl()
    assert previous["generator"]["speculative_decoding"]["num_speculative_tokens"] == 4
    for preset in MOCHI_COMBINED_105_115.presets:
        composed = _training_config(preset, (), preset.model).to_skyrl()
        generator = composed["generator"]
        assert generator["speculative_decoding"]["num_speculative_tokens"] == 2
        assert generator["speculative_decoding"]["model"] == previous["generator"]["speculative_decoding"]["model"]
        assert preset.recipe.config.context_budget.max_new_tokens_per_turn == 24_576
        assert (
            generator["engine_init_kwargs"]["compilation_config"]
            == previous["generator"]["engine_init_kwargs"]["compilation_config"]
        )
        assert composed["trainer"] == previous["trainer"]
        plan = preset.recipe.layout.workload.plan
        assert plan.num_inference_engines * plan.inference_engine_data_parallel_size == 96
        assert plan.inference_engine_data_parallel_size == plan.inference_engine_expert_parallel_size == 8


def _generator_config(preset_name: str) -> dict:
    preset = MOCHI_LOOP_JUDGE.by_name[preset_name]
    return preset.recipe.config.to_skyrl()["generator"]


def test_arms_share_one_protocol_and_differ_only_in_the_judge():
    control = _generator_config("mochi-loop-judge-control")
    treatment = _generator_config("mochi-loop-judge-treatment")

    # The launch derives the durable trace root; the recipe never sets it. The one
    # lever is the judge itself: everything else must match between the arms.
    judge = treatment.pop("loop_judge")
    assert control.pop("loop_judge", None) is None
    assert judge["enabled"] is True
    assert control == treatment


def test_treatment_ships_no_judge_session_so_launches_must_supply_one():
    """The preset must not pre-satisfy the judge-session guard.

    A preset-provided session (even a placeholder URL) would pass the launch
    guard and then fail every judge call as a transport error, training the
    treatment arm as a silent copy of the control. The run command supplies
    the real endpoint; until it does, the launch translation rejects.
    """
    patch = MOCHI_LOOP_JUDGE.by_name["mochi-loop-judge-treatment"].recipe.config
    assert get_path(patch.to_skyrl(), "environment.task_sessions.remote_judge") is MISSING


def test_marker_charge_path_wires_into_loop_advantages_and_logs_the_hit_rate(tmp_path):
    config = _generator_config("mochi-loop-judge-control")["trajectory_reward_shaping"]
    path = tmp_path / "shaping.json"
    path.write_text(json.dumps(config))
    outcome = run_native_test(MARKER_PROBE_MODULE, [str(path)])

    # The probe's batch has one violated row whose marker sits at response token 1.
    # The charge must land on that token of that row only — the reward component
    # stays zero because the marker is charged in loop_advantages — and the
    # hit-rate metric must report one charged row of two.
    violated, clean = outcome["loop_advantages"]
    charge = violated[1]
    assert charge < 0
    assert [value for value in violated if value] == [charge]
    assert clean == [0.0, 0.0, 0.0]
    assert outcome["components"][0]["reasoning_span"] == 0.0

    metrics = outcome["metrics"]
    assert metrics[f"{SHAPING_PREFIX}/reasoning_span_incidence"] == pytest.approx(0.5)
    assert metrics[f"{SHAPING_PREFIX}/reasoning_span_penalty_mean"] == pytest.approx(charge / 2)
