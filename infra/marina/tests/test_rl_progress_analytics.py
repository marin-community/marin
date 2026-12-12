# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from math import sqrt

import pytest

from infra.marina.apps.rl_progress.server.analytics import configuration_changes, preset_view


def test_control_spread_uses_eligible_comparable_replicates():
    def attempt(name, score, day, *, is_control=True, dirty=False):
        return {
            "run_id": name,
            "attempt_id": name,
            "evaluations": [
                {
                    "run": score,
                    "evaluation_score": {
                        "profile": "eval",
                        "statistic": "mean",
                        "final": True,
                        "comparability": "tasks-a",
                        "step": 25,
                    },
                }
            ],
            "is_control": is_control,
            "dirty": dirty,
            "model": "snowball",
            "series": "learning-medium",
            "preset_version": "existing" if is_control else "candidate",
            "base_preset_version": "existing",
            "base_commit": "a" * 40,
            "commit": "a" * 40,
            "branch": "main" if is_control else "branch",
            "artifact_uri": "s3://fixture/" + name,
            "completed_at": f"2026-12-{day:02}T12:00:00Z",
            "status": "succeeded",
        }

    population = [attempt(f"control-{i}", i / 10, i) for i in range(1, 6)]
    population.append(attempt("dirty", 0.9, 6, dirty=True))
    population.extend(
        [
            attempt("failed-main", 0.1, 6) | {"status": "failed"},
            attempt("failed-unpushed", 0.1, 8)
            | {"status": "failed", "commit": "d" * 40, "preset_version": "unpublished"},
        ]
    )
    candidate = attempt("candidate", 0.5, 3, is_control=False)
    population.append(candidate)

    def no_configs(keys):
        return {}

    view = preset_view(population, no_configs)
    assert view["health"]["failed"] == {"existing": 1}
    assert view["health"]["version"] == "existing"
    chart = {row[1]: row[2] for row in view["trend"]}
    assert chart["candidate"]["eval/mean"]["band"] == pytest.approx((0.3, sqrt(0.025), 5))
    assert chart["candidate"]["eval/mean"]["noise"] == pytest.approx(0.2 / sqrt(0.025))
    candidate["evaluations"][0]["evaluation_score"]["comparability"] = "tasks-b"
    candidate_points = next(row[2] for row in preset_view(population, no_configs)["trend"] if row[1] == "candidate")
    assert candidate_points["eval/mean"] == {"value": 0.5, "comparability": "tasks-b"}
    population.extend([attempt("new-version", 0.6, 7) | {"preset_version": "changed"}, attempt("rollback", 0.3, 8)])
    assert {row[1] for row in preset_view(population, no_configs)["trend"] if row[3]} == {
        "candidate",
        "new-version",
        "rollback",
    }


def test_version_diff_preserves_missing_and_null_settings():
    before = {"launch_config": {"run": {"id": "first"}, "trainer": {"added": None, "batch_size": 32}}}
    after = {"launch_config": {"run": {"id": "second"}, "trainer": {"batch_size": 64, "removed": None}}}
    assert configuration_changes(before, after) == [
        ("trainer.added", None, None, True, False),
        ("trainer.batch_size", 32, 64, True, True),
        ("trainer.removed", None, None, False, True),
    ]
    assert configuration_changes({}, after) is None
    before["comparison_config"] = {"trainer.batch_size": 32}
    after["comparison_config"] = {"trainer.batch_size": 48}
    assert configuration_changes(before, after) == [("trainer.batch_size", 32, 48, True, True)]


def test_weekly_resources_count_attempts_and_kept_output_once():
    rows = [
        {
            "run_id": key,
            "attempt_id": key,
            "status": outcome,
            "artifact_uri": "s3://fixture/same-output",
            "completed_at": day,
            "compute": {"accelerator": "GB200", "reserved_gpu_hours": 2},
            "diagnostics": {
                "failure": "preempted" if outcome == "failed" else None,
                "storage_bytes": size,
                "inference_activity": (
                    {"idle_seconds": 4, "ready_seconds": 10}
                    if outcome == "failed"
                    else {"idle_seconds": 6, "ready_seconds": 20}
                ),
            },
        }
        for key, outcome, day, size in (
            ("lost", "failed", "2026-12-01T00:00:00Z", 70),
            ("finished", "succeeded", "2026-12-02T00:00:00Z", 110),
        )
    ]
    rows[0].update(started_at="2026-11-29T23:00:00Z", completed_at="2026-11-30T01:00:00Z")
    resources = preset_view(rows, dict.fromkeys)["resources"]
    assert (resources["kept_bytes"], resources["listed_roots"]) == (110, 1)
    assert resources["weeks"]["2026-11-30"] == {
        "outcomes": {"preempted": [1, 2.5], "succeeded": [1, 5]},
        "measured_runs": 2,
        "inference_activity": {"idle_seconds": 10, "ready_seconds": 30},
    }
    assert resources["weeks"]["2026-11-23"] == {"outcomes": {"preempted": [0, 2.5]}, "measured_runs": 0}
    assert resources["inference_activity"] == {"idle_seconds": 10, "ready_seconds": 30}


def test_preset_resource_summary_uses_current_control_medians_and_all_failures():
    rows = [
        {
            "run_id": str(index),
            "attempt_id": str(index),
            "branch": "main",
            "dirty": False,
            "commit": "a" * 40,
            "base_commit": "a" * 40,
            "is_control": True,
            "preset_version": "current",
            "status": status,
            "completed_at": f"2026-12-0{index}T00:00:00Z",
            "artifact_uri": f"s3://example/{index}",
            "optimizer_steps": 10,
            "elapsed_excluding_eval_seconds": seconds * 10,
            "compute": {"accelerator": accelerator, "reserved_gpu_hours": reserved, "training_gpu_hours": training},
            "diagnostics": {"storage_bytes": seconds, "step_seconds": {"training": seconds}},
        }
        for index, (status, accelerator, reserved, training, seconds) in enumerate(
            [("succeeded", "GB200", 20, 10, 10), ("succeeded", "H100", 30, 20, 20), ("failed", "H100", 20, 0, 100)],
            start=1,
        )
    ]
    rows[2].update(branch="experiment", is_control=False)
    rows.append(
        rows[0]
        | {
            "run_id": "older",
            "attempt_id": "older",
            "preset_version": "previous",
            "artifact_uri": "s3://example/older",
            "completed_at": "2026-11-30T00:00:00Z",
            "compute": {"accelerator": "H100", "reserved_gpu_hours": 100, "training_gpu_hours": 50},
        }
    )
    assert preset_view(rows, lambda _: {})["resources"]["summary"] == {
        "trainer_seconds": 15,
        "reserved_gpu_hours": 40,
        "training_gpu_hours": 22.5,
        "kept_bytes": 15,
        "failed_reserved_share": 0.1,
        "step_seconds": {"training": 15},
    }
