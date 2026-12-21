# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from taskcompendium.grading_result import GradeResult, Outcome
from taskforge.model.controls import Candidate, Control, ControlKind, RewardBand

from experiments.post_training.task_curation.taskforge_control_selection import SelectionStatus, select_controls
from experiments.post_training.task_curation.taskforge_release_controls import CONTROLS_COLUMN, decode_release_controls


def positive(reply: str, expected: float = 1.0) -> Control:
    return Control(Candidate(reply), RewardBand(Outcome.GRADED, reward_min=expected), ControlKind.POSITIVE)


def negative(reply: str, *, rejected: bool = False) -> Control:
    band = RewardBand(Outcome.SUBMISSION_FAILURE) if rejected else RewardBand(Outcome.GRADED, reward_max=0.0)
    return Control(Candidate(reply), band, ControlKind.NEGATIVE)


def test_selection_keeps_first_verified_pair_and_reports_mismatches():
    controls = [positive("2", 0.5), positive("5"), negative("4"), positive("7"), positive("07"), negative("8")]
    grades = {"5": 0.0, "4": 1.0, "7": 1.0, "8": 0.0}

    def replay(control: Control) -> GradeResult:
        return GradeResult(Outcome.GRADED, grades[control.candidate.reply])

    result = select_controls(controls, replay)

    assert result.status == SelectionStatus.SELECTED
    assert result.controls is not None
    assert [(r.index, r.matched) for r in result.replays] == [(1, False), (3, True), (2, False), (5, True)]
    task_payload = '{"id":"synthetic-release-task"}'
    original = {"path": "synthetic-release-task", "task_spec": task_payload}
    row = result.controls.with_release_field(original, workpiece_sha256="a" * 64)
    pair = decode_release_controls(row.pop(CONTROLS_COLUMN), task_payload=task_payload)
    assert row == original
    assert (pair.golden_index, pair.golden.reply, pair.negative_index, pair.negative.reply) == (3, "7", 5, "8")


def test_selection_preserves_expected_rejection_and_never_substitutes_malformed_control():
    controls = [
        positive("7"),
        negative("bad", rejected=True),
        Control(Candidate("{"), RewardBand(Outcome.SUBMISSION_FAILURE), ControlKind.MALFORMED),
    ]

    def replay(control: Control) -> GradeResult:
        return GradeResult(Outcome.GRADED, 1.0 if control.candidate.reply == "7" else 0.0)

    result = select_controls(controls, replay)

    assert result.status == SelectionStatus.NO_VERIFIED_NEGATIVE
    assert result.controls is None
    assert [(r.index, r.matched) for r in result.replays] == [(0, True), (1, False)]


def test_infrastructure_error_stops_selection_without_using_later_candidates():
    controls = [positive("7"), positive("07"), negative("8")]

    def replay(control: Control) -> GradeResult:
        if control.candidate.reply == "7":
            return GradeResult(Outcome.INFRA_ERROR, None, "fixture: grader did not start")
        return GradeResult(Outcome.GRADED, 1.0)

    result = select_controls(controls, replay)

    assert result.status == SelectionStatus.INFRASTRUCTURE_ERROR
    assert result.controls is None
    assert [r.index for r in result.replays] == [0]
