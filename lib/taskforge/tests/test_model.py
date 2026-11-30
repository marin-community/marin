# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
from pydantic import ValidationError
from rolloutengine.test_support import arithmetic_task
from taskcompendium.grading_result import GradeResult, Outcome

from taskforge.models import (
    WORKPIECE,
    Abandon,
    Accept,
    AdversaryOutcome,
    AdversaryResult,
    BandOutcome,
    Candidate,
    Cause,
    Control,
    ControlKind,
    ControlResult,
    Conversation,
    Incomplete,
    Message,
    Modify,
    Reject,
    RejectKind,
    Retry,
    RewardBand,
    Role,
    Submission,
    Terminal,
    ToolCall,
    ToolSchema,
    TrialResult,
    ValidationResult,
    Workpiece,
)
from taskforge.policy import DEFAULT_POLICY, Policy, PolicySettings, Prompt
from taskforge.proposal import TaskProposal


@pytest.fixture
def workpiece(proposal: TaskProposal) -> Workpiece:
    task = arithmetic_task()
    controls = (Control(Candidate("12"), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),)
    evidence = ValidationResult(
        "task-digest",
        (TrialResult(0, GradeResult(Outcome.GRADED, 1.0)), TrialResult(1, None, Cause.AGENT_TIMEOUT)),
        (ControlResult(0, GradeResult(Outcome.GRADED, 1.0), True),),
        (AdversaryResult("shortcut", AdversaryOutcome.EXHAUSTED_CONTEXT, (), ("exhausted its context window",)),),
    )
    session = Conversation(
        (
            Message(Role.USER, "make a task"),
            Message(Role.ASSISTANT, "", (ToolCall("1", "submit", "{}"),), reasoning="done"),
        ),
        (ToolSchema("submit", "Submit the task", {"type": "object", "properties": {"task": {"type": "string"}}}),),
    )
    return Workpiece(
        proposal,
        session=session,
        submission=Submission(task, controls, "authored"),
        evidence=(evidence,),
        decisions=(
            Modify(("harder",)),
            Incomplete(("retry later",)),
            Accept(BandOutcome.IN_BAND),
            Reject(RejectKind.TASK, ("ambiguous",)),
            Retry(Cause.NO_GRADE, 2),
            Abandon(("author stopped",)),
        ),
        terminal=Terminal.HELD,
    )


def test_saved_workpiece_round_trip_keeps_conversation_evidence_and_decisions(workpiece: Workpiece) -> None:
    restored = WORKPIECE.validate_json(WORKPIECE.dump_json(workpiece))
    assert restored == workpiece
    assert restored.evidence[0].solver[1].cause is Cause.AGENT_TIMEOUT
    assert tuple(type(d) for d in restored.decisions) == (Modify, Incomplete, Accept, Reject, Retry, Abandon)
    assert restored.session is not None
    assert restored.session.messages[-1].reasoning == "done"


def test_submission_digest_tracks_task_and_controls_but_excludes_notes(workpiece: Workpiece) -> None:
    submission = workpiece.submission
    assert submission is not None
    assert replace(submission, notes="new note").digest == submission.digest
    assert replace(submission, controls=()).digest != submission.digest
    assert replace(submission, task=submission.task.model_copy(update={"id": "different"})).digest != submission.digest


def test_expected_zero_accepts_submission_failure_but_reference_does_not() -> None:
    failure = GradeResult(Outcome.SUBMISSION_FAILURE, None)
    assert RewardBand(Outcome.GRADED, reward_max=0).met_by(failure)
    assert not RewardBand(Outcome.GRADED, reward_min=1).met_by(failure)


def test_policy_overlay_changes_digest_validates_types_and_preserves_original() -> None:
    policy = Policy(PolicySettings(), {"author.system": Prompt("Hello {name}")})
    updated = policy.overlaid({"author.system": "Welcome {name}", "solver.k": 5, "adversary": {"max_revisions": 2}})
    assert updated.prompt("author.system").render(name="Ada") == "Welcome Ada"
    assert updated.stage_digest("author") != policy.stage_digest("author")
    assert policy.prompt("author.system").render(name="Ada") == "Hello Ada"
    assert updated.settings.solver.k == 5
    assert updated.settings.adversary.max_revisions == 2
    assert DEFAULT_POLICY.settings == PolicySettings()
    assert DEFAULT_POLICY.overlaid({"solver.time_limit": 5000.0}).settings.solver.time_limit == 5000.0


@pytest.mark.parametrize(
    "overlay",
    [
        {"unknown.key": 1},
        {"solver.unknown": 1},
        {"solver.k": 0},
        {"solver.k": True},
        {"band.low": 0.9, "band.high": 0.2},
        {"sandbox.memory_mb": 0},
        {"tools.output_chars": 239},
        {"solver.attempt_timeout": 4200.0},
        {"solver.time_limit": 100.0, "solver.attempt_timeout": 4000.0},
        {"provider.backoff_initial": 10.0, "provider.backoff_maximum": 5.0},
        {"decision_model.backoff_initial": 10.0, "decision_model.backoff_maximum": 5.0},
    ],
)
def test_policy_settings_rejects_invalid_and_unknown_overrides(overlay: dict[str, object]) -> None:
    with pytest.raises((ValueError, ValidationError)):
        DEFAULT_POLICY.overlaid(overlay)


@pytest.mark.parametrize("reasons", [(), ("",), (" ",)])
def test_abandon_requires_a_reason(workpiece: Workpiece, reasons: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="non-empty reasons"):
        Abandon(reasons)
    saved = WORKPIECE.dump_python(workpiece, mode="json")
    saved.update(terminal="abandoned", decisions=[{"kind": "abandon", "reasons": reasons}])
    with pytest.raises(ValueError, match=r"decisions.0.abandon"):
        WORKPIECE.validate_python(saved)
