# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from verifyit.grade import InvalidTask, Status
from verifyit.modes import grade_calendar
from verifyit.spec import CalendarSpec

EVENT = {"event_id": 0, "duration": 30, "constraint": "after 10am", "min_time": "09:00", "max_time": "12:00"}
CONTRACT = {"0": EVENT}


def _workspace(tmp_path: Path, contract, answer: str | None) -> tuple[Path, Path]:
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "contract.json").write_text(json.dumps(contract))
    workspace = tmp_path / "app"
    workspace.mkdir()
    if answer is not None:
        (workspace / "answer.txt").write_text(answer)
    return tests, workspace


@pytest.mark.parametrize(
    ("answer", "reward", "reason"),
    [
        ('[{"event_id": 0, "start_time": "10:30", "duration": 30}]', 1.0, "pass"),
        ('[{"event_id": 0, "start_time": "09:00", "duration": 30}]', 0.0, "constraint_violated"),
        ('[{"event_id": 0, "start_time": "10:30", "duration": 15}]', 0.0, "constraint_violated"),
        ("I cannot schedule that.", 0.0, "no_json_list"),
        ('[{"event_id": 0, "start_time": "ten", "duration": 30}]', 0.0, "invalid_response"),
    ],
)
def test_schedule_constraints_decide_the_reward(answer, reward, reason, tmp_path):
    tests, workspace = _workspace(tmp_path, CONTRACT, answer)
    verdict = grade_calendar.grade(CalendarSpec(), tests, workspace)
    assert (verdict.reward, verdict.status, verdict.detail["reason"]) == (reward, Status.SCORED, reason)


def test_two_overlapping_events_score_zero(tmp_path):
    contract = {
        "0": {"event_id": 0, "duration": 30, "min_time": "09:00", "max_time": "12:00"},
        "1": {"event_id": 1, "duration": 30, "min_time": "09:00", "max_time": "12:00"},
    }
    answer = json.dumps(
        [
            {"event_id": 0, "start_time": "09:00", "duration": 30},
            {"event_id": 1, "start_time": "09:15", "duration": 30},
        ]
    )
    tests, workspace = _workspace(tmp_path, contract, answer)
    verdict = grade_calendar.grade(CalendarSpec(), tests, workspace)
    assert verdict.detail["reason"] == "conflicting_events"


def test_empty_schedule_accepts_any_reply(tmp_path):
    tests, workspace = _workspace(tmp_path, {}, "no schedule needed")
    assert grade_calendar.grade(CalendarSpec(), tests, workspace).reward == 1.0


def test_unknown_contract_constraint_is_a_task_defect(tmp_path):
    contract = {"0": {"duration": 30, "min_time": "09:00", "max_time": "12:00", "constraint": "during lunch"}}
    tests, workspace = _workspace(tmp_path, contract, "[]")
    with pytest.raises(InvalidTask):
        grade_calendar.grade(CalendarSpec(), tests, workspace)


def test_duplicate_event_ids_score_zero(tmp_path):
    answer = json.dumps(
        [
            {"event_id": 0, "start_time": "10:30", "duration": 30},
            {"event_id": 0, "start_time": "11:30", "duration": 30},
        ]
    )
    tests, workspace = _workspace(tmp_path, CONTRACT, answer)
    verdict = grade_calendar.grade(CalendarSpec(), tests, workspace)
    assert verdict.detail["reason"] == "duplicate_events"


def test_an_event_id_the_contract_does_not_hold_scores_zero(tmp_path):
    answer = json.dumps([{"event_id": 5, "start_time": "10:30", "duration": 30}])
    tests, workspace = _workspace(tmp_path, CONTRACT, answer)
    verdict = grade_calendar.grade(CalendarSpec(), tests, workspace)
    assert (verdict.reward, verdict.status, verdict.detail["reason"]) == (0.0, Status.SCORED, "unexpected_event_ids")
