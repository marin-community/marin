# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from contextlib import closing
from json import dumps

import pyarrow as pa
import pytest
from fastapi.testclient import TestClient
from finestore.rl.rollouts import RolloutLog, RolloutMetric
from finestore.rl.run_records import AttemptRecord, update_attempt
from finestore.store import DataStore
from finestore.testing.simulated_s3 import simulated_s3
from rigging.filesystem.storage_path import StoragePath

from infra.marina.apps.hublot.backend.analysis_findings import summarize_findings
from infra.marina.apps.hublot.backend.analysis_funnel import Stage, stage_outcome, summarize_funnel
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
    funnel = summarize_funnel(rows, outcomes)
    assert funnel["generated"] == [8, 42]
    assert funnel["token_coverage"] == 7 and funnel["yield"] is None
    assert [(row["stage"], row["entering"], row["count"]) for row in funnel["stages"]] == [
        (Stage.SANDBOX, [8, 42], [1, 0]),
        (Stage.GENERATION, [7, 42], [1, 9]),
        (Stage.REWARD, [6, 33], [1, 3]),
        (Stage.ADMISSION, [5, 30], [1, 4]),
        (Stage.SIGNAL, [4, 26], [1, 8]),
        (Stage.TRAINER, [3, 18], [1, 6]),
        (Stage.UNKNOWN, [2, 12], [1, 2]),
        (Stage.TRAINED, [1, 10], [1, 10]),
    ]
    before, after, uncovered = funnel["steps"]
    assert before["generated"] == [4, 16] and before["generation_timeouts"] == [1, 9]
    assert before["evidenced"] == [4, 16] and not before["low_coverage"]
    assert after["generated"] == after["evidenced"] == [3, 24]
    assert "generation_timeouts" not in after and not after["low_coverage"]
    assert uncovered["generated"] == [1, 2] and uncovered["evidenced"] == [0, 0]
    assert uncovered["low_coverage"]
    assert funnel["stops"] == {"length": 1}
    scored = summarize_funnel((rows[1], rows[-1]), outcomes)
    assert scored["yield"] == pytest.approx(6 / 19)
    assert scored["trainer_recorded"] and scored["stages"][5]["count"] == [0, 0]
    assert not summarize_funnel(rows[:5], outcomes)["trainer_recorded"]

    mixed = rows[1].model_copy(update={"lease_policy_step": 4})
    half_unknown = summarize_funnel((mixed, rows[6]), outcomes)["steps"][0]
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
    funnel = summarize_funnel(rows, outcomes)
    result = summarize_findings(rows, outcomes, funnel["steps"], (5, 11), 10)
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
        {"name": "alpha", "rollouts": 26, "generated": 72},
        {"name": "beta", "rollouts": 16, "generated": 54},
        {"name": "gamma", "rollouts": 8, "generated": 54},
    ]
    assert stale["families"][0] == {"name": "code", "rollouts": 26, "generated": 72}
    assert stale["decision"] == {"rejection_p90": 3, "rejection_count": 26}
    assert result["resume"] == 11 and result["change"]["key"] == "stale"
    assert stale["trend"] == {"before": 0.1, "after": 0.5, "recent": 0.5}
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
    funnel = summarize_funnel(rows, outcomes)
    issue = summarize_findings(rows, outcomes, funnel["steps"], (35, 55), 0)["issues"]["total_turn_timeout"]
    assert issue["trend"] == pytest.approx({"before": 0.035, "after": 0.117142857, "recent": 0.095})
    verdict = issue["verdict"]
    assert verdict["level"] == "act"
    assert (verdict["baseline_steps"], verdict["recent_losses"], verdict["recent_rollouts"]) == (13, 38, 400)
    assert verdict["median"] == 0.03 and verdict["act_at"] == 0.06


def test_analysis_keeps_fate_denominators_and_reads_one_flagged_trace():
    class Finelog:
        def query(self, query, *, max_rows):
            assert EXECUTION.predicate in query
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
                    "consume_step": 8,
                    "lag": 3,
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
        code, math, unknown = report["slices"]["rows"]
        assert code["label"] == "code" and code["count"] == 3
        assert code["share"] == 0.6
        assert code["interval"] == pytest.approx([0.23072, 0.88238], abs=0.00002)
        assert code["yield"] == pytest.approx(10 / 61)
        assert code["elapsed"]["median"] == 68.0
        assert report["stops"]["limits"] == [["tools", "total_turn", 45]]
        assert report["stops"]["rows"][0]["elapsed"]["median"] == 44.0
        assert math["yield"] == pytest.approx(8 / 20)
        assert unknown["label"] is None and unknown["yield"] is None
        assert [point["step"] for point in report["updates"] if (point["grad_norm_z"] or 0) > 6] == [7]
        assert report["updates"][-1]["nonfinite"]["grad"] == 0
        [rejected] = api.get("/analysis", params=KEY | {"first": 22, "last": 22}).json()["updates"]
        assert rejected["nonfinite"] == nonfinite
        assert rejected["raw_grad_norm"] == "+Inf" and rejected["loss"] == "NaN"
        assert (
            rejected["tis_truncated_fraction"] is rejected["clip_low_fraction"] is rejected["clip_high_fraction"] is None
        )
        pin = {"commit_id": report["commit_id"], "revision": report["revision"]}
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

        binned = api.get("/analysis", params=KEY | {"first": 0, "last": 20, "bar_count": 6}).json()
        [stack] = binned["fate_chart"]["bins"]
        assert (stack["first"], stack["last"], stack["rollouts"]) == (4, 7, 5)
        assert stack["segments"]["trained"]["rollouts"] == [0, 0.4, 2]
        assert stack["segments"]["unclassified"]["rollouts"] == [0.8, 1, 1]
        matrix = binned["stops"]["matrix"]
        assert matrix["heat_max"] == {"total_turn_timeout": 0.25}
        assert matrix["steps"] == [
            {"first": 4, "last": 7, "count": 4, "counts": {"finished": 3, "total_turn_timeout": 1}}
        ]
        matches = api.get(
            "/analysis/rollouts", params=KEY | pin | {"drill_first": 4, "drill_last": 7, "stop_category": "finished"}
        ).json()["rows"]
        assert {row["rollout_id"] for row in matches} == {"equal", "kept", "other"}

        report = api.get("/analysis", params=KEY | {"first": 5, "last": 5, "family": "code"}).json()
        assert report["run_stage_rates"]["generation"] == 1 / 6
        assert report["fate_chart"]["bins"][0]["tokens"] == 61
        assert report["fate_chart"]["bins"][0]["yield"] == pytest.approx(10 / 61)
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

        wrong = api.get("/analysis/trace", params=KEY | {"rollout": "kept", "attempt": "foreign"})
        assert wrong.status_code == 404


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
        assert report["fate_totals"]["drops"] == {
            "timeout": 1,
            "dynamic_sampling": 1,
            "duplicate_uid": 1,
            "below_minimum_group_size": 1,
        }
        assert report["trace_available"] is False
        assert report["fate_chart"]["bins"][0]["segments"]["all_pass"]["rollouts"] == [0, 1, 1]
        chosen = api.get("/analysis/rollouts", params=KEY | {"fate": "timeout"}).json()["rows"]
        assert [(row["step"], row["rollout_id"], row["response_tokens"]) for row in chosen] == [(4, "new-lease", 11)]
        assert api.get("/analysis/rollouts", params=KEY | {"fate": "unclassified"}).json()["total"] == 1
        assert (
            api.get("/analysis/trace", params=KEY | {"attempt": "native", "rollout": "old-lease"}).json()["tokens"] == []
        )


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
                "lag_events": [{"attempt_id": "resume", "step": 6, "lag": 3, "groups": 1}],
                "rollouts": [
                    {"attempt_id": "parent", "rollout_id": "old", "lease_policy_step": 5, "source": source},
                    {"attempt_id": "resume", "rollout_id": "seen", "lease_policy_step": 6, "source": sealed},
                    {"attempt_id": "resume", "rollout_id": "edge", "lease_policy_step": 7, "source": other},
                ],
                "attempts": [
                    {
                        "id": "parent",
                        "rows": [
                            {"policy/step": step, "policy/raw_grad_norm": norm}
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
    assert [row["attempt_id"] for row in data["updates"]] == ["resume"]
    assert data["updates"][0]["grad_norm_z"] == pytest.approx(26.3050993)
    assert data["token_age"] == {"mean": [[6, 1.5]], "max": [[6, 3]]}
    full = api.get("/analysis", params=KEY).json()
    assert full["fate_totals"]["gaps"] == {"no_disposition": 2, "in_flight": 1}
    assert full["fate_chart"]["bins"][-1]["gaps"] == {"in_flight": 1}
    assert set(full["sources"]) == {source, other} and full["source_aliases"] == {sealed: source}
    assert [(row["name"], row["generated"]) for row in full["findings"]["matrix"]["source"]] == [(source, 2), (other, 1)]
    pin = {"revision": full["revision"]}
    slices = api.get("/analysis/slices", params=KEY | pin | {"group_by": "source", "source": sealed}).json()
    assert [(row["label"], row["count"]) for row in slices["rows"]] == [(source, 2)]
    drill = api.get("/analysis/rollouts", params=KEY | pin | {"group_by": "source", "group_value_filter": sealed}).json()
    assert {(row["rollout_id"], row["source"]) for row in drill["rows"]} == {("old", source), ("seen", source)}
