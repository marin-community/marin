# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Select a reproducible positive and negative from an accepted workpiece's controls."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from taskcompendium.grading_result import INFRASTRUCTURE_OUTCOMES, GradeResult, Outcome
from taskforge.model.controls import Control, ControlKind

from experiments.post_training.task_curation.taskforge_release_controls import (
    CONTROLS_COLUMN,
    NegativeOutcome,
    ReleaseSubmission,
    encode_release_controls,
    released_task_payload,
)


class SelectionStatus(StrEnum):
    SELECTED = "selected"
    NO_VERIFIED_GOLDEN = "no_verified_golden"
    NO_VERIFIED_NEGATIVE = "no_verified_negative"
    INFRASTRUCTURE_ERROR = "infrastructure_error"


@dataclass(frozen=True)
class ReplayResult:
    """A control replay summary without submission contents or grader logs."""

    index: int
    status: Outcome
    reward: float | None
    matched: bool


@dataclass(frozen=True)
class SelectedControls:
    golden_index: int
    golden: Control
    negative_index: int
    negative: Control

    def with_release_field(self, row: Mapping[str, Any], *, workpiece_sha256: str) -> dict[str, Any]:
        """Add a verified pair to either exporter row without rewriting its task."""
        if row.get(CONTROLS_COLUMN) is not None:
            raise ValueError("release row already has a controls field")
        task_payload, runtime_payload = released_task_payload(row)
        negative_outcome: NegativeOutcome = (
            "rejected" if self.negative.expected.status == Outcome.SUBMISSION_FAILURE else "no_credit"
        )
        payload = encode_release_controls(
            task_payload=task_payload,
            runtime_payload=runtime_payload,
            workpiece_sha256=workpiece_sha256,
            golden_index=self.golden_index,
            negative_index=self.negative_index,
            golden=ReleaseSubmission(reply=self.golden.candidate.reply, files=self.golden.candidate.files),
            negative=ReleaseSubmission(reply=self.negative.candidate.reply, files=self.negative.candidate.files),
            negative_outcome=negative_outcome,
        )
        return {**row, CONTROLS_COLUMN: payload}


@dataclass(frozen=True)
class SelectionResult:
    status: SelectionStatus
    controls: SelectedControls | None
    replays: tuple[ReplayResult, ...]


def _eligible(control: Control, kind: ControlKind) -> bool:
    if control.kind != kind:
        return False
    expected = control.expected
    if kind == ControlKind.POSITIVE:
        return (
            expected.status == Outcome.GRADED
            and expected.reward_min == 1.0
            and bool(control.candidate.reply or control.candidate.files)
        )
    return expected.status == Outcome.SUBMISSION_FAILURE or (expected.no_credit and expected.reward_max == 0.0)


def select_controls(controls: Sequence[Control], replay: Callable[[Control], GradeResult]) -> SelectionResult:
    """Replay positives, then negatives, preserving saved order within each kind.

    Each call to ``replay`` must grade the exact authored submission on a fresh
    grading boundary for the published task, not a solver or a reference model.
    """
    replays: list[ReplayResult] = []
    selected: list[tuple[int, Control]] = []
    for kind, missing in (
        (ControlKind.POSITIVE, SelectionStatus.NO_VERIFIED_GOLDEN),
        (ControlKind.NEGATIVE, SelectionStatus.NO_VERIFIED_NEGATIVE),
    ):
        for index, control in enumerate(controls):
            if not _eligible(control, kind):
                continue
            grade = replay(control)
            matched = control.expected.met_by(grade)
            replays.append(ReplayResult(index, grade.status, grade.reward, matched))
            if grade.status in INFRASTRUCTURE_OUTCOMES:
                return SelectionResult(SelectionStatus.INFRASTRUCTURE_ERROR, None, tuple(replays))
            if matched:
                selected.append((index, control))
                break
        else:
            return SelectionResult(missing, None, tuple(replays))
    (golden_index, golden), (negative_index, negative) = selected
    return SelectionResult(
        SelectionStatus.SELECTED,
        SelectedControls(golden_index, golden, negative_index, negative),
        tuple(replays),
    )


def select_reply_controls(
    controls: Sequence[Control], replay: Callable[[Control], GradeResult]
) -> tuple[SelectionResult, bool]:
    """Select controls with original archive indices and report whether any file candidates were skipped."""
    indices = [i for i, control in enumerate(controls) if not control.candidate.files]
    selected = select_controls([controls[i] for i in indices], replay)
    pair = selected.controls
    if pair is not None:
        pair = replace(pair, golden_index=indices[pair.golden_index], negative_index=indices[pair.negative_index])
    replays = tuple(replace(item, index=indices[item.index]) for item in selected.replays)
    return replace(selected, controls=pair, replays=replays), len(indices) != len(controls)
