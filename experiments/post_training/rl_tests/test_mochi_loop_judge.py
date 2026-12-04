# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Binding tests for the matched #105 two-arm loop-judge experiment.

The two arms must differ in exactly one lever — the loop judge — so the
comparison attributes the incremental judge effect. These tests pin the
auditor's amendment conditions: both arms carry identical ``reasoning_span``
marker-token penalty settings, the ``loop_advantages`` marker-charge path is
wired and behaves identically in both arms, and the marker-hit rate is logged
in both arms. The charge behavior runs through the real SkyRL shaping code in
the frozen vendored runtime, not a re-implementation.
"""

import json
from dataclasses import replace

import pytest

from experiments.post_training.mochi_closure_compiler import MOCHI_CLOSURE_COMPILER_TREATMENT
from experiments.post_training.mochi_loop_judge import MOCHI_LOOP_JUDGE
from experiments.post_training.skyrl_test_support import run_native_test

SHAPING_PREFIX = "generate/reward_shaping"
MARKER_PROBE_MODULE = "cloud.iris.tests.native_marker_charge_probe"


def test_closure_treatment_merges_only_the_compiler_into_the_shared_control():
    control = MOCHI_LOOP_JUDGE.by_name["mochi-loop-judge-control"]
    treatment = MOCHI_CLOSURE_COMPILER_TREATMENT
    assert replace(treatment, name=control.name, recipe=control.recipe) == control
    assert replace(treatment.recipe, config=control.recipe.config) == control.recipe

    control_config = control.recipe.config.to_skyrl()
    treatment_config = treatment.recipe.config.to_skyrl()
    compiler = treatment_config["generator"]["trajectory_reward_shaping"].pop("closure_compiler")
    assert compiler["enabled"]
    assert treatment_config == control_config


def _generator_config(preset_name: str) -> dict:
    preset = MOCHI_LOOP_JUDGE.by_name[preset_name]
    return preset.recipe.config.to_skyrl()["generator"]


def _shaping_config(preset_name: str) -> dict:
    return _generator_config(preset_name)["trajectory_reward_shaping"]


def _charged_marker(preset_name: str, tmp_path) -> dict:
    """Run the real marker-charge path under one arm's compiled shaping config."""
    config = _shaping_config(preset_name)
    path = tmp_path / f"{preset_name}.shaping.json"
    path.write_text(json.dumps(config))
    return run_native_test(MARKER_PROBE_MODULE, [str(path)])


def test_arms_share_one_protocol_and_differ_only_in_the_judge():
    control = _generator_config("mochi-loop-judge-control")
    treatment = _generator_config("mochi-loop-judge-treatment")

    # Launch composition supplies the trace root for the treatment arm.
    assert control.pop("loop_judge", None) is None
    assert treatment.pop("loop_judge", None) == {
        "enabled": True,
        "penalty": 1.0,
        "reward_floor": -2.0,
        "max_concurrent": 4,
        "trace_root": "",
        "judge_endpoint": {
            "base_url": "https://api.together.xyz/v1",
            "api_key_env": "TOGETHER_API_KEY",
            "model": "zai-org/GLM-5.3-Flash",
        },
    }
    assert control == treatment


def test_arms_pin_identical_reasoning_span_marker_penalty_settings():
    control = _shaping_config("mochi-loop-judge-control")
    treatment = _shaping_config("mochi-loop-judge-treatment")

    # Amendment condition: identical reasoning_span config values in both arms.
    assert control["reasoning_span"] == treatment["reasoning_span"]
    # The marker-charge path is the active wiring: a positive penalty charged to
    # the marker token's loop_advantage, not a flat reward deduction.
    assert control["reasoning_span"] == {"penalty": 0.1, "target": "marker"}


@pytest.mark.parametrize("preset_name", ["mochi-loop-judge-control", "mochi-loop-judge-treatment"])
def test_marker_charge_path_wires_into_loop_advantages_and_logs_the_hit_rate(preset_name, tmp_path):
    outcome = _charged_marker(preset_name, tmp_path)
    config = _shaping_config(preset_name)
    penalty = config["reasoning_span"]["penalty"]

    # Amendment condition: the charge rides loop_advantages at the violated
    # marker token (the post-normalization channel), outside the reward floor.
    assert outcome["loop_advantages"] == [[0.0, -penalty, 0.0], [0.0, 0.0, 0.0]]
    # The failed row's shaped reward is unchanged by the marker charge: the
    # charge landed in loop_advantages, not in the reward.
    assert outcome["rewards"] == [-1.0, 1.0]
    assert outcome["components"][0]["reasoning_span"] == 0.0

    # Amendment condition: the marker-hit rate is logged in both arms.
    metrics = outcome["metrics"]
    assert metrics[f"{SHAPING_PREFIX}/reasoning_span_incidence"] == pytest.approx(0.5)
    # Mean token charge over the batch rows: -penalty on the violated row, 0 elsewhere.
    assert metrics[f"{SHAPING_PREFIX}/reasoning_span_penalty_mean"] == pytest.approx(-penalty / 2)


def test_marker_charge_is_identical_across_arms_for_the_same_batch(tmp_path):
    """The marker-charge path must be wired identically in both arms: same input, same charge."""
    control = _charged_marker("mochi-loop-judge-control", tmp_path)
    treatment = _charged_marker("mochi-loop-judge-treatment", tmp_path)

    assert control["loop_advantages"] == treatment["loop_advantages"]
    assert control["components"] == treatment["components"]
    for key in ("reasoning_span_incidence", "reasoning_span_penalty_mean"):
        assert control["metrics"][f"{SHAPING_PREFIX}/{key}"] == pytest.approx(
            treatment["metrics"][f"{SHAPING_PREFIX}/{key}"]
        )
