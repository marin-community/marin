# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

from marin.rl.skyrl_records import read_stored_skyrl_attempts

from experiments.post_training import rl_index
from experiments.post_training.rl_measurements import (
    RunInputs,
)
from experiments.post_training.rl_tests.fixtures import (
    RL_TEST_MARKS,
    compare,
    edit_metrics,
)

pytestmark = RL_TEST_MARKS


def test_compare_writes_the_report_for_the_five_newest_base_version_controls(
    recorded_runs, cache_native_compositions, monkeypatch
):
    preset = "speed-medium"
    for index, minute in enumerate((5, 2, 4, 3, 6, 1)):
        recorded_runs(
            preset,
            f"controls/{preset}/r{index}",
            control=True,
            attempt_id=f"control-r{index}",
            cohort_run_id="nightly-batch",
            completed_at=f"2026-11-06T19:{minute:02d}:00+00:00",
            speed=100 + index,
        )
    inputs = RunInputs(preset_name=preset, settings=("trainer.policy.optimizer_config.lr=2e-6",))
    candidate = recorded_runs(preset, "users/test/baseline", speed=102, inputs=inputs)
    index = read_stored_skyrl_attempts(str(candidate))[1]["recorded-attempt"].index
    assert index.base_preset_version != index.preset_version
    indexed = rl_index.list_attempts()
    different = indexed[0].model_copy(
        update={
            "native_run_id": "wrong",
            "attempt_id": "wrong",
            "preset_version": index.preset_version,
            "completed_at": "2026-11-06T20:00:00+00:00",
        }
    )

    monkeypatch.setattr(rl_index, "list_attempts", lambda _service=None: [*indexed, different])
    report = compare(preset, "--candidate", "users/test/baseline")
    assert (report["verdict"], report["effect"]) == ("pass", "no change"), report
    assert report["run"]["attempt_ids"] == ["recorded-attempt"]
    assert report["control"]["version"] == index.base_preset_version
    members = report["control"]["attempts"]
    assert [row["attempt_id"] for row in members] == [f"control-r{i}" for i in (4, 0, 2, 3, 1)]
    assert {row["run_id"] for row in members} == {"nightly-batch"}
    artifact = Path(report.pop("report"))
    assert json.loads(artifact.read_text()) == report and artifact.with_suffix(".md").exists()
    assert {row["role"] for row in report["comparisons"]} >= {"objective", "guard", "reported"}
    edit_metrics(candidate, lambda row: row.update({"policy/mismatch/staleness0/selected_tokens": 0}))
    invalid = compare(preset, "--candidate", "users/test/baseline")
    assert invalid["verdict"] == "invalid" and "missing or non-finite guard metric" in invalid["reason"]
