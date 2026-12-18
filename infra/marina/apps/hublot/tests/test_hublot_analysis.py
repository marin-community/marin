# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from contextlib import closing
from json import dumps

import pyarrow as pa
import pytest
from fastapi.testclient import TestClient
from finestore.rl.rollouts import RolloutLog, RolloutMetric
from finestore.rl.run_records import AttemptRecord, LaunchResult, LaunchState, update_attempt
from finestore.store import DataStore
from finestore.testing.simulated_s3 import simulated_s3
from rigging.filesystem.storage_path import StoragePath

from infra.marina.apps.hublot.backend import analysis
from infra.marina.apps.hublot.backend.analysis_findings import summarize_findings
from infra.marina.apps.hublot.backend.analysis_funnel import Stage, stage_cells, stage_outcome, summarize_funnel
from infra.marina.apps.hublot.backend.analysis_records import FATE_TABLE, TRACE_TABLE, UPDATE_TABLE, RolloutFate
from infra.marina.apps.hublot.backend.app import RunArchive, hublot_api
from infra.marina.apps.hublot.backend.queries import Execution
from infra.marina.apps.hublot.tests.test_hublot_app import rollout_fixture

ROOT = "s3://analysis-test/run-records"
EXECUTION = Execution("fixture", "iris:x37", "/fixtures/analysis")
KEY = {"run": EXECUTION.link_id}


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"fate": "dropped", "fate_reason": "sandbox_error"}, ("sandbox", "sandbox_error")),
        ({"timeout_kind": "sandbox_start"}, ("sandbox", "sandbox_start_timeout")),
        ({"failure_exception_type": "AgentSetupTimeoutError"}, ("sandbox", "sandbox_start_timeout")),
        ({"timeout_kind": "total_turn"}, ("generation", "total_turn_timeout")),
        ({"timeout_kind": "model_turn"}, ("generation", "model_turn_timeout")),
        ({"timeout_kind": "tool_turn"}, ("generation", "tool_turn_timeout")),
        ({"timeout_kind": "attempt"}, ("generation", "attempt_timeout")),
        ({"failure_operation": "advance", "failure_category": "agent"}, ("generation", "tool_error")),
        ({"fate": "dropped", "fate_reason": "prompt_too_long"}, ("generation", "prompt_too_long")),
        ({"stop_reason": "prompt_too_long"}, ("generation", "prompt_too_long")),
        ({"fate": "dropped", "fate_reason": "cancelled"}, ("generation", "cancelled")),
        ({"failure_exception_type": "CancelledError"}, ("generation", "cancelled")),
        ({"fate": "dropped", "stop_reason": "repeat_stall"}, ("generation", "repeat_stall")),
        ({"fate": "dropped", "fate_reason": "grader_error"}, ("reward", "grader_error")),
        ({"timeout_kind": "grader"}, ("reward", "grader_timeout")),
        ({"classification_gap": "incomplete_rewards"}, ("reward", "incomplete_rewards")),
        *[
            ({"fate": "dropped", "fate_reason": reason}, ("admission", reason))
            for reason in ("stale", "below_minimum_group_size", "duplicate_uid", "dynamic_sampling", "fully_masked")
        ],
        *[
            ({"fate": "no_signal", "fate_reason": reason}, ("group_signal", reason))
            for reason in ("all_pass", "all_fail", "all_equal")
        ],
        ({"fate": "dropped", "fate_reason": "nonfinite", "nonfinite_tokens": 1}, ("trainer", "nonfinite")),
        ({"fate": "dropped", "fate_reason": "nonfinite", "nonfinite_tokens": 0}, ("trainer", "rejected_update")),
        ({"stop_reason": "length"}, ("unknown", "in_flight")),
        ({"failure_operation": "advance", "failure_category": "passthrough"}, ("unknown", "in_flight")),
        ({"fate": "dropped", "fate_reason": "timeout"}, ("unknown", "timeout_scope_missing")),
        ({"fate": "trained", "stop_reason": "total_turn_timeout"}, ("trained", "trained")),
        (
            {"fate": "no_signal", "fate_reason": "all_pass", "consume_step": 10, "timeout_kind": "total_turn"},
            ("group_signal", "all_pass"),
        ),
        (
            {"fate": "dropped", "fate_reason": "stale", "stop_reason": "total_turn_timeout"},
            ("generation", "total_turn_timeout"),
        ),
        (
            {"fate": "dropped", "fate_reason": "stale", "classification_gap": "incomplete_rewards"},
            ("reward", "incomplete_rewards"),
        ),
        (
            {"timeout_kind": "total_turn", "failure_operation": "start", "failure_category": "infrastructure"},
            ("sandbox", "sandbox_error"),
        ),
        ({"fate": "dropped", "fate_reason": "stale", "stop_reason": "length"}, ("admission", "stale")),
    ],
)
def test_stage_outcome_uses_earliest_attributable_loss(fields, expected):
    row = RolloutFate.model_validate({"attempt_id": "live", "rollout_id": "r", "lease_policy_step": 9} | fields)
    assert stage_outcome(row, ("live", 8)) == expected


def test_stage_funnel_accounts_for_each_rollout_and_its_known_tokens():
    data = [
        {"failure_operation": "start"},
        {"timeout_kind": "total_turn", "response_tokens": 9},
        {"classification_gap": "incomplete_rewards", "response_tokens": 3},
        {"fate": "dropped", "fate_reason": "stale", "response_tokens": 4},
        {"fate": "no_signal", "fate_reason": "all_pass", "response_tokens": 8},
        {"fate": "dropped", "fate_reason": "nonfinite", "response_tokens": 6},
        {"response_tokens": 2, "lease_policy_step": 4},
        {"fate": "trained", "response_tokens": 10, "loss_tokens": 6, "stop_reason": "length", "nonfinite_tokens": 0},
    ]
    rows = [
        RolloutFate.model_validate(
            {"attempt_id": "a", "rollout_id": str(index), "lease_policy_step": 2 + index // 4} | detail
        )
        for index, detail in enumerate(data)
    ]
    outcomes = {(row.attempt_id, row.rollout_id): stage_outcome(row) for row in rows}
    funnel = summarize_funnel(stage_cells(rows, outcomes))
    assert funnel["generated"] == [8, 42]
    assert funnel["token_coverage"] == 7 and funnel["yield"] is None
    assert [(row["stage"], row["entering"], row["count"]) for row in funnel["stages"]] == [
        (Stage.SANDBOX, [6, 37], [1, 0]),
        (Stage.GENERATION, [5, 37], [1, 9]),
        (Stage.REWARD, [4, 28], [0, 0]),
        (Stage.ADMISSION, [4, 28], [1, 4]),
        (Stage.SIGNAL, [3, 24], [1, 8]),
        (Stage.TRAINER, [2, 16], [1, 6]),
        (Stage.TRAINED, [1, 10], [1, 10]),
        (Stage.UNKNOWN, [8, 42], [2, 5]),
    ]
    before, after, uncovered = funnel["steps"]
    assert before["generated"] == [4, 16] and before["generation_timeouts"] == [1, 9]
    assert before["evidenced"] == [3, 13] and not before["low_coverage"]
    assert after["generated"] == after["evidenced"] == [3, 24]
    assert "generation_timeouts" not in after and not after["low_coverage"]
    assert uncovered["generated"] == [1, 2] and uncovered["evidenced"] == [0, 0]
    assert uncovered["low_coverage"]
    assert funnel["stops"] == {"length": 1}
    scored = summarize_funnel(stage_cells((rows[1], rows[-1]), outcomes))
    assert scored["yield"] == pytest.approx(6 / 19)
    assert scored["trainer_recorded"] and scored["stages"][5]["count"] == [0, 0]
    assert not summarize_funnel(stage_cells(rows[:5], outcomes))["trainer_recorded"]

    mixed = rows[1].model_copy(update={"step": 4})
    half_unknown = summarize_funnel(stage_cells((mixed, rows[6]), outcomes))["steps"][0]
    assert half_unknown["evidenced"] == [1, 9] and half_unknown["generated"] == [2, 11]
    assert not half_unknown["low_coverage"]


def test_findings_rank_measured_costs_and_compare_covered_steps():
    rows = []
    for step in range(1, 19):
        stale_count = 1 if step <= 10 else 5
        for index in range(10):
            stale, solved, tool_error = index < stale_count, index == stale_count, index >= 8
            rows.append(
                RolloutFate(
                    attempt_id="a" if step < 11 else "b",
                    rollout_id=f"{step}-{index}",
                    lease_policy_step=step,
                    disposition_step=step + 3 if stale else None,
                    source=("alpha", "beta", "gamma")[index % 3],
                    family="code" if index % 3 == 0 else "math",
                    fate="dropped" if stale or tool_error else "no_signal" if solved else "trained",
                    fate_reason="stale" if stale else "all_pass" if solved else "tool_error" if tool_error else None,
                    response_tokens=50 if solved else 4,
                    elapsed_seconds=20 if stale and index < 4 else None,
                )
            )
    rows.append(
        RolloutFate(
            attempt_id="a",
            rollout_id="missing",
            lease_policy_step=2,
            source="delta",
            family="tools",
            classification_gap="incomplete_rewards",
            response_tokens=9000,
            elapsed_seconds=99999,
        )
    )
    outcomes = {(row.attempt_id, row.rollout_id): stage_outcome(row) for row in rows}
    funnel = summarize_funnel(stage_cells(rows, outcomes))
    result = summarize_findings(stage_cells(rows, outcomes), funnel["steps"], (5, 11), 10)
    assert result["ranked"] == {
        "tokens": ["stale", "all_pass", "tool_error"],
        "rollouts": ["stale", "tool_error", "all_pass"],
        "seconds": ["stale", "tool_error", "all_pass"],
    }
    assert result["missing"]["rollouts"] == 1 and result["missing"]["reasons"][0]["reason"] == "incomplete_rewards"
    assert result["matrix"]["source"][-1] == {"name": "delta", "generated": 1, "tokens": 0, "cells": {"missing": 1}}
    stale = result["issues"]["stale"]
    assert (stale["rollouts"], stale["tokens"], stale["seconds"], stale["timed"]) == (50, 200, 840, 42)
    assert stale["sources"] == [
        {"name": "alpha", "rollouts": 26, "generated": 72, "tokens": 104, "generated_tokens": 288},
        {"name": "beta", "rollouts": 16, "generated": 54, "tokens": 64, "generated_tokens": 676},
        {"name": "gamma", "rollouts": 8, "generated": 54, "tokens": 32, "generated_tokens": 584},
    ]
    assert stale["families"][0] == {
        "name": "code",
        "rollouts": 26,
        "generated": 72,
        "tokens": 104,
        "generated_tokens": 288,
    }
    assert stale["decision"] == {"rejection_p90": 3, "rejection_count": 26}
    assert result["resume"] == 11 and result["change"]["key"] == "stale"
    assert stale["trend"] == {
        "before": 0.1,
        "before_steps": 8,
        "after": 0.5,
        "after_steps": 8,
        "recent": 0.5,
        "recent_steps": 8,
    }
    assert stale["verdict"]["level"] == "act" and result["issues"]["all_pass"]["verdict"]["level"] == "ok"
    assert result["issues"]["all_pass"]["seconds"] is None and result["length_stop"]["level"] == "watch"


def test_findings_escalate_sustained_timeouts_after_resume():
    losses_by_step = (
        dict(enumerate((1, 3, 0, 2, 5, 2, 3, 4, 2, 3, 4, 4, 3), start=36))
        | dict(enumerate((14, 10, 10, 14, 12, 11, 11), start=56))
        | dict.fromkeys(range(63, 80), 10)
        | dict(enumerate((9, 10, 8, 11), start=80))
    )
    rows = [
        RolloutFate(
            attempt_id="pre" if step < 55 else "post",
            rollout_id=f"{step}-{index}",
            lease_policy_step=step,
            fate=None if step not in losses_by_step else "dropped" if timed_out else "trained",
            timeout_kind="total_turn" if timed_out else None,
            response_tokens=12,
        )
        for step in range(36, 88)
        for index in range(100)
        for timed_out in (index < losses_by_step.get(step, 0),)
    ]
    outcomes = {(row.attempt_id, row.rollout_id): stage_outcome(row) for row in rows}
    funnel = summarize_funnel(stage_cells(rows, outcomes))
    issue = summarize_findings(stage_cells(rows, outcomes), funnel["steps"], (35, 55), 0)["issues"]["total_turn_timeout"]
    assert issue["trend"] == pytest.approx(
        {"before": 0.035, "before_steps": 2, "after": 0.117142857, "after_steps": 7, "recent": 0.095, "recent_steps": 4}
    )
    verdict = issue["verdict"]
    assert verdict["level"] == "act"
    assert (verdict["baseline_steps"], verdict["recent_losses"], verdict["recent_rollouts"]) == (13, 38, 400)
    assert verdict["median"] == 0.03 and verdict["act_at"] == 0.06


def test_analysis_keeps_stage_denominators_and_reads_one_flagged_trace(monkeypatch):
    now = 0.0
    watermark = 0
    full_reads = 0
    monkeypatch.setattr(analysis, "monotonic", lambda: now)

    class Finelog:
        def query(self, query, *, max_rows):
            nonlocal full_reads
            assert EXECUTION.predicate in query
            if "AS sequence" in query:
                return pa.Table.from_pylist([{"latest": watermark, "sequence": watermark, "records": watermark}])
            full_reads += 1
            return pa.Table.from_pylist([])

    with simulated_s3(latency=0), DataStore.open(ROOT) as store:
        fate = store.table(FATE_TABLE, primary_key=("attempt_id", "rollout_id"))
        shared = {
            "attempt_id": "native",
            "task_id": "task",
            "family": "code",
            "source": "tools",
            "lease_policy_step": 5,
            "response_tokens": 20,
            "run_id": "run",
            "execution_uid": EXECUTION.uid,
            "prompt_uid": "prompt",
            "loop_hits": ["loop_family"],
        }
        fate.extend(
            [
                shared
                | {
                    "rollout_id": "kept",
                    "fate": "trained",
                    "consume_step": 7,
                    "lag": 2,
                    "loss_tokens": 10,
                    "reward_raw": 1.0,
                    "log_ratio_abs_max": 2.0,
                    "stop_reason": "done",
                    "response_tokens": 21,
                    "tis_cap": 2.0,
                    "nonfinite_tokens": 0,
                    "tis_truncated_tokens": 1,
                    "band_masked_tokens": 0,
                    "clipped_low_tokens": 0,
                    "clipped_high_tokens": 0,
                },
                shared
                | {
                    "rollout_id": "timed-out",
                    "fate": "dropped",
                    "fate_reason": "timeout",
                    "stop_reason": "total_turn_timeout",
                    "timeout_kind": "total_turn",
                    "reward_raw": None,
                },
                shared
                | {
                    "rollout_id": "equal",
                    "fate": "no_signal",
                    "fate_reason": "all_fail",
                    "reward_raw": 0.0,
                    "consume_step": 7,
                    "lag": 2,
                    "stop_reason": "done",
                },
                shared
                | {
                    "rollout_id": "other",
                    "family": "math",
                    "lease_policy_step": 5,
                    "consume_step": 15,
                    "lag": 10,
                    "fate": "trained",
                    "loss_tokens": 8,
                    "log_ratio_abs_max": 1.0,
                    "stop_reason": "done",
                    "reward_raw": 0.5,
                },
                shared
                | {
                    "rollout_id": "rejected-update",
                    "lease_policy_step": 21,
                    "consume_step": 22,
                    "lag": 1,
                    "fate": "dropped",
                    "fate_reason": "nonfinite",
                    "response_tokens": 21,
                    "loss_tokens": 21,
                    "tis_cap": 2.0,
                    "nonfinite_tokens": 2,
                    "first_nonfinite_token": 19,
                    "first_nonfinite_field": "trainer_logprob",
                },
            ]
        )
        tokens = store.table(TRACE_TABLE, primary_key=("attempt_id", "rollout_id"))
        token = {
            "attempt_id": "native",
            "turn_index": [1] * 21,
            "token_ids": list(range(21)),
            "behavior_logprob": [-2.0] * 21,
            "advantage": [0.25] * 21,
        }
        tokens.extend(
            [
                token
                | {
                    "rollout_id": "kept",
                    "consume_step": 7,
                    "trainer_logprob": [-2.0] * 9 + [None] * 9 + [-1.0, None, None],
                    "nonfinite_field": None,
                    "flags": ["outside_cap"],
                    "loss_mask": [1.0] * 9 + [0.0] * 9 + [1.0, 0.0, 0.0],
                },
                token
                | {
                    "rollout_id": "rejected-update",
                    "consume_step": 22,
                    "trainer_logprob": [-2.0] * 18 + [-1.0, float("inf"), float("nan")],
                    "nonfinite_field": [None] * 19 + ["trainer_logprob"] * 2,
                    "flags": ["nonfinite"],
                    "loss_mask": [1.0] * 21,
                },
            ]
        )
        updates = store.table(UPDATE_TABLE, primary_key=("attempt_id", "step"))
        updates.extend(
            {
                "attempt_id": "native",
                "step": step,
                "raw_grad_norm": norm,
                "loss": 0.1,
                "tis_truncated_fraction": 0.04,
                "nonfinite": {"behavior_logprob": 0, "advantage": 0, "trainer_logprob": 0, "loss": 0, "grad": 0},
                "trained_rollouts": 1,
                "trained_loss_tokens": 10,
            }
            for step, norm in enumerate([0.9, 1.0, 1.1, 1.2, 1.05, 1.0, 1.1, 3.0])
        )
        nonfinite = {"behavior_logprob": 0, "advantage": 0, "trainer_logprob": 2, "loss": 0, "grad": 5}
        updates.extend(
            [
                {
                    "attempt_id": "native",
                    "step": 22,
                    "raw_grad_norm": float("inf"),
                    "loss": float("nan"),
                    "tis_truncated_fraction": None,
                    "clip_low_fraction": None,
                    "clip_high_fraction": None,
                    "nonfinite": nonfinite,
                    "trained_rollouts": 0,
                    "trained_loss_tokens": 0,
                }
            ]
        )
        store.flush()
        update_attempt(
            store,
            AttemptRecord(
                run_id="run",
                attempt_id="native",
                config={
                    "environment": {
                        "task_sessions": {
                            "session": {"total_turn_timeout": 90},
                            "task_spec": {"by_dataset": {"tools": {"total_turn_timeout": 45}}},
                        }
                    },
                },
            ),
        )
        archive_rows = [
            rollout_fixture("native", key, size=18, task="task")
            for key in ("kept", "timed-out", "equal", "other", "old")
        ]
        for record in archive_rows:
            record.attempt.group_id = "lease" if record.attempt.rollout_id in {"kept", "equal"} else "other-lease"
            record.attempt.policy_step = 6 if record.attempt.rollout_id == "old" else 5
            if record.attempt.rollout_id == "old":
                record.attempt.stop_reason = ""
            if record.attempt.rollout_id == "timed-out":
                record.attempt.metrics = [
                    RolloutMetric(name="timing/conversation", value=44.0),
                    RolloutMetric(name="timing/attempt", value=68.0),
                ]
        with closing(RolloutLog(ROOT)) as log:
            log.write(archive_rows, {})
        api = TestClient(
            hublot_api(
                lambda _: Finelog(),
                finelog_key="analysis-native",
                run_archive=RunArchive(EXECUTION, StoragePath(ROOT), 0, attempt_id="native"),
            )
        )
        response = api.get("/analysis", params=KEY | {"group_by": "family", "last": 20})
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["coverage"] == {"rollouts": 5, "classified": 4}
        trainer = next(row for row in report["funnel"]["stages"] if row["stage"] == "trainer")
        assert report["funnel"]["trainer_recorded"] and trainer["count"] == [0, 0]
        assert "slices" not in report and "stops" not in report
        pin = {"commit_id": report["commit_id"], "revision": report["revision"]}
        scope = KEY | pin | {"last": 20}
        code, math, unknown = api.get("/analysis/slices", params=scope).json()["rows"]
        stops = api.get("/analysis/stops", params=scope).json()
        trainer_signals = api.get("/analysis/trainer", params=KEY | pin).json()
        assert trainer_signals["lag_low_coverage_steps"] == [6]
        assert trainer_signals["lag_unit"] == "rollouts"
        assert trainer_signals["lag_events"] == [
            {"step": 7, "lag": 2, "count": 2},
            {"step": 15, "lag": 10, "count": 1},
            {"step": 22, "lag": 1, "count": 1},
        ]
        assert code["label"] == "code" and code["count"] == 3
        assert code["share"] == 0.6
        assert code["interval"] == pytest.approx([0.23072, 0.88238], abs=0.00002)
        assert code["stages"] == {"trained": 1, "group_signal": 1, "generation": 1}
        assert code["elapsed"]["median"] == 68.0
        assert stops["limits"] == [["tools", "total_turn", 45]]
        assert stops["rows"][0]["elapsed"]["median"] == 44.0
        assert math["stages"] == {"trained": 1}
        assert unknown["label"] is None and unknown["stages"] == {"unknown": 1}
        assert [point["step"] for point in trainer_signals["updates"] if (point["grad_norm_z"] or 0) > 6] == [7]
        assert [point["nonfinite"]["grad"] for point in trainer_signals["updates"] if point["step"] <= 20][-1] == 0
        rejected = next(point for point in trainer_signals["updates"] if point["step"] == 22)
        assert rejected["nonfinite"] == nonfinite
        assert rejected["raw_grad_norm"] == "+Inf" and rejected["loss"] == "NaN"
        assert (
            rejected["tis_truncated_fraction"] is rejected["clip_low_fraction"] is rejected["clip_high_fraction"] is None
        )
        stage = next(row for row in report["funnel"]["stages"] if row["stage"] == "generation")
        assert stage["reasons"] == {"total_turn_timeout": [1, 20]}
        findings = report["findings"]
        timeout = findings["issues"]["total_turn_timeout"]
        assert timeout["sources"][0]["name"] == "tools" and timeout["rollouts"] == 1 and timeout["tokens"] == 20
        assert timeout["decision"] == {
            "limits": [45],
            "limit_count": 1,
            "deadline_p90": 44,
            "deadline_count": 1,
            "attempt_p90": 68,
            "attempt_count": 1,
        }
        gaps = api.get("/analysis/rollouts", params=KEY | pin | {"missing_record": True}).json()
        assert gaps["total"] == findings["missing"]["rollouts"] == 1
        stage_matches = api.get(
            "/analysis/rollouts",
            params=KEY
            | pin
            | {
                "family": "code",
                "first": 5,
                "last": 5,
                "step": 5,
                "loss_stage": "generation",
                "loss_reasons": "total_turn_timeout,tool_turn_timeout",
            },
        ).json()
        assert [(row["rollout_id"], row["loss_evidence"]) for row in stage_matches["rows"]] == [
            ("timed-out", "total_turn_timeout")
        ]
        task_slice = api.get("/analysis/slices", params=KEY | pin | {"group_by": "task", "offset": 0, "last": 20}).json()
        assert [(row["label"], row["count"]) for row in task_slice["rows"]] == [("task", 5)]
        assert api.get("/analysis", params=KEY | {"first": 7, "last": 5}).status_code == 422

        binned = api.get("/analysis/stops", params=scope | {"first": 0, "bar_count": 6}).json()
        assert binned["step_bounds"] == [0, 20]
        matrix = binned["matrix"]
        assert matrix["heat_max"] == {"total_turn_timeout": 0.25}
        assert matrix["steps"] == [
            {"first": 4, "last": 7, "count": 4, "counts": {"finished": 3, "total_turn_timeout": 1}}
        ]
        matches = api.get(
            "/analysis/rollouts", params=KEY | pin | {"drill_first": 4, "drill_last": 7, "stop_category": "finished"}
        ).json()["rows"]
        assert {row["rollout_id"] for row in matches} == {"equal", "kept", "other"}
        single = api.get("/analysis/stops", params=scope | {"first": 0, "bar_count": 1}).json()
        assert single["matrix"]["steps"] == [
            {"first": 0, "last": 20, "count": 4, "counts": {"finished": 3, "total_turn_timeout": 1}}
        ]

        report = api.get("/analysis", params=KEY | {"first": 5, "last": 5, "family": "code"}).json()
        assert report["run_stage_rates"]["generation"] == 0.16667
        assert report["funnel"]["generated"] == [3, 61]
        assert report["funnel"]["yield"] == 0.16393
        chosen = api.get("/analysis/rollouts", params=KEY | pin | {"step": 5, "scatter": True, "family": "code"}).json()
        assert [row["rollout_id"] for row in chosen["rows"]] == ["kept"]
        consumed = api.get("/analysis/rollouts", params=KEY | pin | {"step": 7, "consumed": True}).json()
        assert sorted(row["rollout_id"] for row in consumed["rows"]) == ["equal", "kept"]
        assert consumed["families"] == [{"family": "code", "groups": 1}]

        kept = api.get(
            "/analysis/trace", params=KEY | pin | {"rollout": "kept", "attempt": "native", "offset": 18}
        ).json()
        observed, masked, _ = kept["tokens"]
        assert kept["rollout"]["loop_hits"] == ["loop_family"]
        assert kept["flags"] == ["outside_cap"] and observed["tis_weight"] == 2.0
        assert masked["trainer_logprob"] is masked["tis_weight"] is None

        query = KEY | pin | {"rollout": "rejected-update", "attempt": "native", "limit": 8}
        response = api.get("/analysis/trace", params=query)
        assert response.status_code == 200, response.text
        trace = response.json()
        assert trace["status"] == "available" and trace["flags"] == ["nonfinite"]
        assert [row["token_index"] for row in trace["tokens"]] == list(range(11, 19))
        assert trace["tokens"][-1]["log_ratio"] == 1.0
        assert trace["tokens"][-1]["tis_weight"] is trace["tokens"][-1]["clipped"] is None
        assert trace["rollout"]["tis_truncated_tokens"] is trace["rollout"]["clipped_high_tokens"] is None
        assert trace["next"] == 19
        final = api.get("/analysis/trace", params=query | {"offset": 19}).json()
        before, observed = final["tokens"]
        assert before["ratio"] == "+Inf"
        assert observed["trainer_logprob"] == "NaN" and observed["ratio"] == "NaN"
        assert final["rollout"]["first_nonfinite_token"] == before["token_index"] == 19

        for suffix, params in [("slices", scope), ("rollouts", scope), ("trace", query)]:
            path = f"/analysis/{suffix}"
            resource = api.get(path, params=params)
            assert resource.status_code == 200 and "immutable" in resource.headers["Cache-Control"]
            cached = api.get(path, params=params, headers={"If-None-Match": resource.headers["ETag"]})
            assert cached.status_code == 304 and not cached.content
            assert resource.headers["ETag"] != api.get(path, params=params | {"offset": 1}).headers["ETag"]
        latest = api.get("/analysis", params=KEY)
        reads = full_reads
        now = 61.0
        unchanged = api.get("/analysis", params=KEY, headers={"If-None-Match": latest.headers["ETag"]})
        assert unchanged.status_code == 304 and full_reads == reads
        now, watermark = 122.0, 1
        changed = api.get("/analysis", params=KEY, headers={"If-None-Match": latest.headers["ETag"]})
        assert changed.status_code == 200 and full_reads > reads
        assert changed.json()["revision"] != latest.json()["revision"]
        assert api.get("/analysis/rollouts", params=scope).json()["revision"] == pin["revision"]

        wrong = api.get("/analysis/trace", params=KEY | {"rollout": "kept", "attempt": "foreign"})
        assert wrong.status_code == 404
        with DataStore.open(ROOT) as latest_store:
            update_attempt(
                latest_store,
                AttemptRecord(
                    run_id="run",
                    attempt_id="native",
                    result=LaunchResult(
                        state=LaunchState.SUCCEEDED,
                        finished_at="2026-12-17T00:00:00Z",
                    ),
                ),
            )
        now = 183.0
        terminal = api.get("/analysis", params=KEY)
        assert terminal.json()["commit_id"] != changed.json()["commit_id"]
        terminal_reads = full_reads
        now, watermark = 244.0, 2
        response = api.get("/analysis", params=KEY, headers={"If-None-Match": terminal.headers["ETag"]})
        assert response.status_code == 304 and full_reads == terminal_reads


def test_analysis_joins_legacy_rollouts_by_prompt_and_lease():
    with simulated_s3(latency=0):
        a = rollout_fixture("native", "old-lease", size=4, task="task-a")
        b = rollout_fixture("native", "new-lease", size=9, task="task-b")
        missing = rollout_fixture("native", "unjoined", size=1, task="task-c")
        dynamic = rollout_fixture("native", "dynamic", size=1, task="task-d")
        duplicate = rollout_fixture("native", "duplicate", size=1, task="task-e")
        short = rollout_fixture("native", "short", size=1, task="task-f")
        for index, record in enumerate((a, b, missing, dynamic, duplicate, short)):
            record.attempt.native_uid = "same-prompt"
            record.attempt.group_id = f"lease-{index}"
            record.attempt.policy_step = 3 + index
            record.attempt.outcome.reward = 1.0
        b.attempt.stop_reason = "total_turn_timeout"
        with closing(RolloutLog(ROOT)) as log:
            log.write([a, b, missing, dynamic, duplicate, short], {})

        class Finelog:
            def query(self, _query, *, max_rows):
                return pa.Table.from_pylist(
                    [
                        {
                            "name": "rollout_group_disposition",
                            "timestamp_ms": 100,
                            "body_json": dumps(
                                {
                                    "uid": "same-prompt",
                                    "rollout_policy_step": lease,
                                    "trajectory_count": 1,
                                    "primary_rejection": reason,
                                }
                            ),
                            "attributes_json": {"step": str(consume), "disposition": disposition, "source": "train"},
                        }
                        for lease, consume, disposition, reason in [
                            (3, 4, "consumed", None),
                            (4, 6, "fully_masked", "fully_masked"),
                            (6, 8, "dynamic_sampling", "dynamic_sampling"),
                            (7, 9, "duplicate", "duplicate"),
                            (8, 10, "below_min_group", "below_min_group"),
                        ]
                    ]
                )

        api = TestClient(
            hublot_api(
                lambda _: Finelog(),
                finelog_key="analysis-legacy",
                run_archive=RunArchive(EXECUTION, StoragePath(ROOT), 0, attempt_id="native"),
            )
        )
        report = api.get("/analysis", params=KEY).json()
        assert not report["funnel"]["trainer_recorded"]
        assert report["coverage"] == {"rollouts": 6, "classified": 5}
        assert report["findings"]["issues"]["all_pass"]["rollouts"] == 1
        assert {"dynamic_sampling", "duplicate_uid", "below_minimum_group_size"} <= set(report["findings"]["issues"])
        assert report["trace_available"] is False
        chosen = api.get("/analysis/rollouts", params=KEY | {"loss_reasons": "total_turn_timeout"}).json()["rows"]
        assert [(row["step"], row["rollout_id"], row["response_tokens"]) for row in chosen] == [(4, "new-lease", 11)]
        assert api.get("/analysis/rollouts", params=KEY | {"missing_record": True}).json()["total"] == 1
        assert (
            api.get("/analysis/trace", params=KEY | {"attempt": "native", "rollout": "old-lease"}).json()["tokens"] == []
        )


def test_filtered_stage_cells_match_timestamp_row_path(tmp_path, monkeypatch):
    polaris = "POLARIS-Project/Polaris-Dataset-53K"
    ifeval = "allenai/RLVR-IFeval"
    tasktrove = "open-thoughts/TaskTrove"
    aliases = {
        "hf://datasets/open-athena/polaris-project-polaris-dataset-53k-contracts-v7-drops-20261207-v1"
        "@23fab1d4c64766868cf93022566d7f90c61e57d4/tasks.parquet": polaris,
        "AllenAI:rlvr_ifeval": ifeval,
        "TaskTrove:laion__nemotron-gym-instruction-following-calendar-v3": tasktrove,
    }
    cases = [
        {"fate": "trained", "loss_tokens": 12},
        {"fate": "no_signal", "fate_reason": "all_pass", "consume_step": 4},
        {"timeout_kind": "total_turn", "timeout_limit_seconds": 45, "timeout_elapsed_seconds": 47},
        {"fate": "dropped", "fate_reason": "stale", "disposition_step": 5},
        {"classification_gap": "incomplete_rewards"},
    ]
    sources = [*aliases, *aliases.values(), "TaskTrove:laion__another_revision", None]
    rows = [
        {
            "attempt_id": "first",
            "rollout_id": str(index),
            "lease_policy_step": index % 3 + 2,
            "finished_at_ms": 100 + index,
            "family": "tools" if index % 2 else "code",
            "source": sources[index % len(sources)],
            "task_id": f"task-{index % 7}",
            "reward_raw": index % 3 / 2,
            "response_tokens": index + 30,
            "elapsed_seconds": index + 45,
        }
        | cases[index % len(cases)]
        for index in range(80)
    ]
    snapshot = tmp_path / "stages.json"
    snapshot.write_text(dumps({"run_ids": [EXECUTION.link_id], "cached_only": True, "rollouts": rows}))
    monkeypatch.setenv("HUBLOT_ANALYSIS_SNAPSHOT", str(snapshot))
    api = TestClient(hublot_api(lambda _: None, finelog_key="analysis-stage-cells"))
    for filters in (
        {},
        {"source": polaris},
        {"family": "code", "first": 3},
        {"source": ifeval, "last": 3},
        {"source": polaris, "family": "code"},
    ):
        selected = api.get("/analysis", params=KEY | filters).json()
        scanned = api.get("/analysis", params=KEY | filters | {"start_ms": 100, "end_ms": 180}).json()
        for key in ("funnel", "findings", "coverage"):
            assert selected[key] == scanned[key]
        assert (
            selected["coverage"]["classified"] + selected["findings"]["missing"]["rollouts"]
            == selected["coverage"]["rollouts"]
        )
        assert selected["source_aliases"] == aliases
        for group, sort in (("family", "losses"), ("source", "trained"), ("task", "count"), ("reason", "label")):
            scope = KEY | filters | {"revision": selected["revision"], "group_by": group, "sort": sort, "limit": 3}
            precomputed = api.get("/analysis/slices", params=scope)
            row_path = api.get("/analysis/slices", params=scope | {"start_ms": 100, "end_ms": 180})
            assert precomputed.status_code == row_path.status_code == 200
            assert precomputed.json() == row_path.json()
            if not filters and group == "family":
                assert sum(row["stages"].get("unknown", 0) for row in precomputed.json()["rows"]) == 16
    narrowed = api.get("/analysis", params=KEY | {"start_ms": 122, "end_ms": 124}).json()
    assert narrowed["coverage"]["rollouts"] == 2


def test_findings_surface_large_absolute_loss_even_without_a_rising_rate():
    rows = [
        RolloutFate(
            attempt_id="a",
            rollout_id=f"{step}-{index}",
            step=step,
            source="solved",
            fate="no_signal" if index < 70 else "trained",
            fate_reason="all_pass" if index < 70 else None,
        )
        for step in range(20)
        for index in range(100)
    ]
    cells = stage_cells(rows, {(row.attempt_id, row.rollout_id): stage_outcome(row) for row in rows})
    funnel = summarize_funnel(cells)
    issue = summarize_findings(cells, funnel["steps"], (), 0)["issues"]["all_pass"]
    assert issue["verdict"]["trend"] == "steady" and issue["verdict"]["level"] == "watch"
    assert issue["verdict"]["large_source"] == {
        "name": "solved",
        "generated": 2000,
        "rollouts": 1400,
        "tokens": 0,
        "generated_tokens": 0,
    }
    assert 0 <= issue["verdict"]["act_above"] <= 1
    recent = stage_cells(rows[-100:], {(row.attempt_id, row.rollout_id): stage_outcome(row) for row in rows[-100:]})
    issue = summarize_findings(recent, summarize_funnel(recent)["steps"], (), 0)["issues"]["all_pass"]
    assert issue["verdict"]["trend"] == "no_baseline"


def test_analysis_uses_prior_attempts_for_the_filtered_robust_gradient(tmp_path, monkeypatch):
    source = "ibragim-bad/SWE-rebench-V2.1"
    sealed = "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124"
    other = "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@separate-revision"
    path = tmp_path / "lineage.json"
    path.write_text(
        dumps(
            {
                "run_ids": [EXECUTION.link_id],
                "cached_only": True,
                "verified_continuation": True,
                "boundaries": [6],
                "live_attempt": "resume",
                "lag_events": [
                    {"attempt_id": "parent", "step": 5, "lag": 7, "groups": 2},
                    {"attempt_id": "parent", "step": 6, "lag": 99, "groups": 12},
                    {"attempt_id": "resume", "step": 6, "lag": 3, "groups": 1},
                    {"attempt_id": "resume", "step": 6, "lag": 12, "groups": 2},
                ],
                "rollouts": [
                    {"attempt_id": "parent", "rollout_id": "old", "lease_policy_step": 5, "source": source},
                    {"attempt_id": "resume", "rollout_id": "seen", "lease_policy_step": 6, "source": sealed},
                    {"attempt_id": "resume", "rollout_id": "edge", "lease_policy_step": 7, "source": other},
                ],
                "attempts": [
                    {
                        "id": "parent",
                        "rows": [
                            {
                                "policy/step": step,
                                "policy/raw_grad_norm": norm,
                                "async/staleness_tokens_mean": 0.5,
                                "async/staleness_tokens_max": 5,
                            }
                            for step, norm in enumerate([0.9, 1.0, 1.1, 1.2, 1.0, 1.1])
                        ],
                    },
                    {
                        "id": "resume",
                        "rows": [
                            {
                                "policy/step": 6,
                                "policy/raw_grad_norm": 3.0,
                                "async/staleness_tokens_mean": 1.5,
                                "async/staleness_tokens_max": 3,
                                "policy/mismatch/pooled/kl_k1": -0.12,
                                "policy/mismatch/pooled/ess_fraction": 0.45,
                                "policy/mismatch/staleness0/kl_k1": 0.002,
                            }
                        ],
                    },
                ],
            }
        )
    )
    monkeypatch.setenv("HUBLOT_ANALYSIS_SNAPSHOT", str(path))
    api = TestClient(hublot_api(lambda _: None, finelog_key="analysis-lineage"))
    response = api.get("/analysis", params=KEY | {"first": 6, "last": 6})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["boundaries"] == [6]
    assert [row["attempt_id"] for row in data["optimizer"]][-2:] == ["parent", "resume"]
    assert data["optimizer"][-1]["grad_norm_z"] == 26.305
    assert data["policy_health"] == {
        "token_age_mean": 0.64286,
        "token_age_max": 5,
        "mismatch_step": 6,
        "kl_k1": -0.12,
        "ess_fraction": 0.45,
    }
    full = api.get("/analysis", params=KEY).json()
    assert {row["reason"]: row["rollouts"] for row in full["findings"]["missing"]["reasons"]} == {
        "no_disposition": 2,
        "in_flight": 1,
    }
    assert set(full["sources"]) == {source, other} and full["source_aliases"] == {sealed: source}
    assert [(row["name"], row["generated"]) for row in full["findings"]["matrix"]["source"]] == [(source, 2), (other, 1)]
    pin = {"revision": full["revision"]}
    trainer = api.get("/analysis/trainer", params=KEY | pin).json()
    assert trainer["lag_low_coverage_steps"] == [5, 6, 7]
    assert trainer["lag_unit"] == "groups"
    assert trainer["lag_events"] == [
        {"step": 5, "lag": 7, "count": 2},
        {"step": 6, "lag": 3, "count": 1},
        {"step": 6, "lag": 12, "count": 2},
    ]
    slices = api.get("/analysis/slices", params=KEY | pin | {"group_by": "source", "source": sealed}).json()
    assert [(row["label"], row["count"]) for row in slices["rows"]] == [(source, 2)]
    drill = api.get("/analysis/rollouts", params=KEY | pin | {"group_by": "source", "group_value_filter": sealed}).json()
    assert {(row["rollout_id"], row["source"]) for row in drill["rows"]} == {("old", source), ("seen", source)}
