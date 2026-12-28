# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply positive and negative controls to task graders."""

import json
from dataclasses import dataclass

from verifyit.grade import negative_candidate, positive_candidate
from verifyit.modes.extract import extract_boxed
from verifyit.spec import ExactSpec, JsonSchemaSpec, McqSpec, NumericSpec, PredictedActionSpec, Spec

from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    ANSWER_CALL_NAME,
    ANSWER_FIELD,
    CONVERSATION_ANSWERS,
    AnswerCall,
    AssistantToolCalls,
    ConversationToolCall,
    ConversationTrace,
    EnvironmentRequirements,
    GradingAttempt,
    JsonAnswer,
    NoGrader,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    verifyit_spec,
)
from taskcompendium.pipeline.answer_contract import ANSWER_CONTRACT_CHECK_NAME, answer_contract_check
from taskcompendium.pipeline.models import (
    PROMPT_CONTRACT_CHECK,
    CheckResult,
    CheckStatus,
    GraderReadiness,
)
from taskcompendium.pipeline.prompt_contract import prompt_contract_check
from taskcompendium.runtime.task_grading import grade_task

MALFORMED_JSON = "[}"
"""A reply no JSON parser accepts."""

STATIC_CONTRACT_CHECKS = frozenset({ANSWER_CONTRACT_CHECK_NAME, PROMPT_CONTRACT_CHECK})
"""Static declaration checks that leave grader readiness to the controls."""

EMPTY_CONTROL_NAME = "empty"
REFERENCE_CONTROL_NAME = "reference"
PERTURBED_CONTROL_NAME = "perturbed"
"""The control names that persist in verification results."""

DIAGNOSTIC_TAIL_CHARS = 1500
"""Characters of grader stdout and stderr kept in a failed control's detail."""


@dataclass(frozen=True)
class ControlAnswer:
    """One control reply and the reward the grader must give it."""

    name: str
    answer: str
    expected_reward: float


def control_result(grade: GradeResult, name: str, expected_reward: float) -> CheckResult:
    """Require the expected reward, counting a rejected submission as zero, while retaining runtime errors.

    A positive reward where zero is expected is a ``DEFECT``: the grader ran, and the task accepts a
    submission that should earn nothing. A result that is not a pass keeps the grader's exit code and
    the tails of its stdout and stderr.
    """
    if grade.status == Outcome.UNAVAILABLE:
        status = CheckStatus.UNSUPPORTED
    elif grade.status == Outcome.INFRA_ERROR:
        status = CheckStatus.INFRA_ERROR
    elif (grade.status == Outcome.GRADED and grade.reward == expected_reward) or (
        grade.status == Outcome.SUBMISSION_FAILURE and expected_reward == 0.0
    ):
        status = CheckStatus.PASS
    elif grade.status == Outcome.GRADED and expected_reward == 0.0 and grade.reward is not None and grade.reward > 0.0:
        status = CheckStatus.DEFECT
    else:
        status = CheckStatus.FAIL
    detail = f"{grade.status}: reward={grade.reward}; expected={expected_reward}"
    if grade.error is not None:
        detail += f"; error={grade.error}"
    if grade.detail and status != CheckStatus.PASS:
        detail += f"; detail={grade.detail}"
    if grade.diagnostics and status != CheckStatus.PASS:
        diagnostics = grade.diagnostics
        detail += (
            f"; exit_code={diagnostics['exit_code']}"
            f"; stdout_tail={diagnostics['stdout'][-DIAGNOSTIC_TAIL_CHARS:]}"
            f"; stderr_tail={diagnostics['stderr'][-DIAGNOSTIC_TAIL_CHARS:]}"
        )
    return CheckResult(check=name, status=status, detail=detail)


def grader_readiness(checks: list[CheckResult]) -> GraderReadiness:
    """Summarize control coverage independently of the static quality decision.

    A ``DEFECT`` check leaves the grader ready: the grader ran and produced a reward, and the filter
    rejects the defective task's row on its own. The answer contract and the output contract reject or
    hold the task's own declaration rather than the grader, so they do not enter the readiness summary.
    """
    grader_checks = [check for check in checks if check.check not in STATIC_CONTRACT_CHECKS]
    if any(check.status == CheckStatus.FAIL for check in grader_checks):
        return GraderReadiness.FAILED
    if not grader_checks or any(check.status not in (CheckStatus.PASS, CheckStatus.DEFECT) for check in grader_checks):
        return GraderReadiness.UNVERIFIED
    return GraderReadiness.READY


def verify_task(task: TaskSpec) -> list[CheckResult]:
    """Check a task's answer and output contracts and its grader, and record unsupported runtime requirements.

    A task with no grader reports its source evaluator instead, because there is no grader to
    check.
    """
    grader = task.grader
    if isinstance(grader, NoGrader):
        return [CheckResult(check="source_evaluator", status=CheckStatus.UNSUPPORTED, detail=grader.reason)]
    contract = [answer_contract_check(task)] if task.answer_type in CONVERSATION_ANSWERS else []
    contract.append(prompt_contract_check(task))
    if not isinstance(grader, VerifyitGrader) or grader.placement is not None:
        return [
            *contract,
            CheckResult(check="runtime", status=CheckStatus.UNSUPPORTED, detail="A grading machine is required"),
        ]
    try:
        verifier = verifyit_spec(grader)
    except ValueError as error:
        return [*contract, CheckResult(check="verifier_contract", status=CheckStatus.FAIL, detail=str(error))]
    if task.environment_requirements != EnvironmentRequirements():
        return [
            *contract,
            CheckResult(check="runtime", status=CheckStatus.UNSUPPORTED, detail="An isolated runtime is required"),
        ]
    return [*contract, *_verifier_checks(task, verifier)]


def _verifier_checks(task: TaskSpec, verifier: Spec) -> list[CheckResult]:
    """Run the controls the verifier's own mode supports."""
    if isinstance(verifier, PredictedActionSpec):
        return _action_checks(task, verifier)
    if isinstance(verifier, JsonSchemaSpec):
        return [
            *answer_checks(
                task,
                (
                    ControlAnswer(EMPTY_CONTROL_NAME, "", 0.0),
                    ControlAnswer("malformed", MALFORMED_JSON, 0.0),
                ),
            ),
            CheckResult(
                check=REFERENCE_CONTROL_NAME, status=CheckStatus.SKIPPED, detail="No schema-valid reference supplied"
            ),
        ]
    controls = _verifier_controls(verifier)
    grader = task.grader
    assert isinstance(grader, VerifyitGrader)
    if controls is None:
        return [CheckResult(check="grader_controls", status=CheckStatus.UNSUPPORTED, detail=grader.mode)]
    return answer_checks(task, controls)


def _verifier_controls(verifier: Spec) -> tuple[ControlAnswer, ...] | None:
    """The empty, reference, and perturbed answers for a reference-comparison mode.

    ``None`` means these controls cannot be built for the mode, so its caller reports the
    grader controls as unsupported: ``MathSpec`` compares an expected reference but produces no
    perturbed candidate here, and a schema or action verifier has its own controls.
    """
    if isinstance(verifier, NumericSpec):
        perturbed = negative_candidate(verifier)
        assert perturbed is not None
        return _controls(verifier.expected, extract_boxed(perturbed) or perturbed)
    if isinstance(verifier, McqSpec):
        positive = verifier.expected
        return _controls(positive, "B" if positive != "B" else "A")
    if isinstance(verifier, ExactSpec):
        positive = positive_candidate(verifier)
        assert positive is not None
        return _controls(positive, f"{positive}\n__incorrect_answer__")
    return None


def _controls(reference: str, perturbed: str) -> tuple[ControlAnswer, ...]:
    """The empty, reference, and perturbed control answers; only the reference earns the reward."""
    return (
        ControlAnswer(EMPTY_CONTROL_NAME, "", 0.0),
        ControlAnswer(REFERENCE_CONTROL_NAME, reference, 1.0),
        ControlAnswer(PERTURBED_CONTROL_NAME, perturbed, 0.0),
    )


def answer_event(task: TaskSpec, answer: str) -> TextMessage | AssistantToolCalls:
    """Present a control answer in the task's answer format."""
    if isinstance(task.answer_format, AnswerCall):
        call = ConversationToolCall(call_id="control", name=ANSWER_CALL_NAME, arguments={ANSWER_FIELD: answer})
        return AssistantToolCalls(calls=(call,))
    if isinstance(task.answer_format, JsonAnswer):
        return TextMessage(role="assistant", content=json.dumps({ANSWER_FIELD: answer}))
    return TextMessage(role="assistant", content=answer)


def _grade_control(task: TaskSpec, answer: str) -> GradeResult:
    events = (*task.context.events, answer_event(task, answer))
    return grade_task(task, GradingAttempt(ConversationTrace(events=events)))


def answer_checks(task: TaskSpec, controls: tuple[ControlAnswer, ...]) -> list[CheckResult]:
    """Grade control answers while retaining unavailable graders as unsupported."""
    results = []
    for control in controls:
        result = _grade_control(task, control.answer)
        passed = (
            result.reward == control.expected_reward
            if result.status == Outcome.GRADED
            else (control.expected_reward == 0.0 and result.status == Outcome.SUBMISSION_FAILURE)
        )
        status = CheckStatus.PASS if passed else CheckStatus.FAIL
        if result.status in (Outcome.UNAVAILABLE, Outcome.INFRA_ERROR):
            status = CheckStatus.UNSUPPORTED
        results.append(CheckResult(check=control.name, status=status, detail=f"{result.status}: reward={result.reward}"))
    return results


def _action_checks(task: TaskSpec, verifier: PredictedActionSpec) -> list[CheckResult]:
    calls = tuple(
        ConversationToolCall(call_id=f"control-{index}", name=call.name, arguments=call.arguments)
        for index, call in enumerate(verifier.expected_calls)
    )
    reference = AssistantToolCalls(calls=calls)
    wrong = AssistantToolCalls(calls=(calls[0].model_copy(update={"name": "__wrong_tool__"}), *calls[1:]))
    results = []
    for name, response, expected in (
        (EMPTY_CONTROL_NAME, TextMessage(role="assistant", content=""), 0.0),
        (REFERENCE_CONTROL_NAME, reference, 1.0),
        (PERTURBED_CONTROL_NAME, wrong, 0.0),
    ):
        grade = grade_task(task, GradingAttempt(ConversationTrace(events=(*task.context.events, response))))
        passed = grade.status == Outcome.GRADED and grade.reward == expected
        passed = passed or (expected == 0.0 and grade.status == Outcome.SUBMISSION_FAILURE)
        results.append(
            CheckResult(
                check=name,
                status=(
                    CheckStatus.UNSUPPORTED
                    if grade.status == Outcome.UNAVAILABLE
                    else CheckStatus.PASS if passed else CheckStatus.FAIL
                ),
                detail=f"{grade.status}: reward={grade.reward}",
            )
        )
    return results
