# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the matched loop-judge presets and their shared marker charge."""

import json

import pytest

from experiments.post_training.mochi_loop_judge import MOCHI_LOOP_JUDGE
from experiments.post_training.skyrl_test_support import run_native_test

SHAPING_PREFIX = "generate/reward_shaping"
MARKER_PROBE_MODULE = "cloud.iris.tests.native_marker_charge_probe"


def _generator_config(preset_name: str) -> dict:
    preset = MOCHI_LOOP_JUDGE.by_name[preset_name]
    return preset.recipe.config.to_skyrl()["generator"]


def test_arms_share_one_protocol_and_differ_only_in_the_judge():
    control = _generator_config("mochi-loop-judge-control")
    treatment = _generator_config("mochi-loop-judge-treatment")

    assert control.pop("loop_judge", None) is None
    assert treatment.pop("loop_judge", None) == {
        "enabled": True,
        "penalty": 1.0,
        "reward_floor": -2.0,
        "max_concurrent": 4,
        "trace_root": "${oc.env:SKYRL_RUN_ID,${trainer.run_name}}/loop-judge-traces",
    }
    assert control == treatment


def test_marker_charge_path_wires_into_loop_advantages_and_logs_the_hit_rate(tmp_path):
    config = _generator_config("mochi-loop-judge-control")["trajectory_reward_shaping"]
    path = tmp_path / "shaping.json"
    path.write_text(json.dumps(config))
    outcome = run_native_test(MARKER_PROBE_MODULE, [str(path)])
    penalty = config["reasoning_span"]["penalty"]

    assert outcome["loop_advantages"] == [[0.0, -penalty, 0.0], [0.0, 0.0, 0.0]]
    assert outcome["rewards"] == [-1.0, 1.0]
    assert outcome["components"][0]["reasoning_span"] == 0.0

    metrics = outcome["metrics"]
    assert metrics[f"{SHAPING_PREFIX}/reasoning_span_incidence"] == pytest.approx(0.5)
    assert metrics[f"{SHAPING_PREFIX}/reasoning_span_penalty_mean"] == pytest.approx(-penalty / 2)
