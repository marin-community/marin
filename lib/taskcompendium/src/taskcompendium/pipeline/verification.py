# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply positive and negative controls to task graders."""

import json
import re
from collections.abc import Iterable, Iterator
from typing import NamedTuple

from verifyit.grade import negative_candidate, positive_candidate
from verifyit.modes.extract import collapse_whitespace, extract_boxed, strip_math_delimiters
from verifyit.modes.grade_math import math_reference_choice
from verifyit.spec import (
    ExactSpec,
    JsonSchemaSpec,
    MathProfile,
    MathSpec,
    MathType,
    McqSpec,
    NumericSpec,
    PredictedActionSpec,
)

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
from taskcompendium.pipeline.models import CheckResult, CheckStatus, GraderReadiness
from taskcompendium.runtime.task_grading import grade_task

MALFORMED_JSON = "[}"
"""A reply no JSON parser accepts."""

DIAGNOSTIC_TAIL_CHARS = 1500
"""Characters of grader stdout and stderr kept in a failed control's detail."""

PLAIN_DECIMAL = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
COEFFICIENT_RADICAL = re.compile(rf"({PLAIN_DECIMAL})\s*\\sqrt\{{(?:[2-9]|[1-9][0-9]+)\}}")
LATEX_FRACTION = re.compile(r"\\frac(?![A-Za-z])")


class AnswerControl(NamedTuple):
    """An answer submission and the reward it should earn."""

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
    rejects the defective task's row on its own.
    """
    if any(check.status == CheckStatus.FAIL for check in checks):
        return GraderReadiness.FAILED
    if not checks or any(check.status not in (CheckStatus.PASS, CheckStatus.DEFECT) for check in checks):
        return GraderReadiness.UNVERIFIED
    return GraderReadiness.READY


def verify_task(task: TaskSpec) -> list[CheckResult]:
    """Check the answer grader and record unsupported runtime requirements."""
    grader = task.grader
    if isinstance(grader, NoGrader):
        return [CheckResult(check="source_evaluator", status=CheckStatus.UNSUPPORTED, detail=grader.reason)]
    if not isinstance(grader, VerifyitGrader) or grader.placement is not None:
        return [CheckResult(check="runtime", status=CheckStatus.UNSUPPORTED, detail="A grading machine is required")]
    try:
        verifier = verifyit_spec(grader)
    except ValueError as error:
        return [CheckResult(check="verifier_contract", status=CheckStatus.FAIL, detail=str(error))]

    if task.environment_requirements != EnvironmentRequirements():
        return [CheckResult(check="runtime", status=CheckStatus.UNSUPPORTED, detail="An isolated runtime is required")]

    if isinstance(verifier, PredictedActionSpec):
        return _action_checks(task, verifier)
    if isinstance(verifier, JsonSchemaSpec):
        return [
            *answer_checks(task, (("empty", "", 0.0), ("malformed", MALFORMED_JSON, 0.0))),
            CheckResult(check="reference", status=CheckStatus.SKIPPED, detail="No schema-valid reference supplied"),
        ]
    if isinstance(verifier, MathSpec) and task.answer_type in CONVERSATION_ANSWERS:
        return answer_checks(task, math_answer_controls(task, verifier))
    if isinstance(verifier, NumericSpec):
        perturbed = negative_candidate(verifier)
        assert perturbed is not None
        negative = extract_boxed(perturbed) or perturbed
        positive = verifier.expected
    elif isinstance(verifier, McqSpec):
        positive = verifier.expected
        negative = "B" if positive != "B" else "A"
    elif isinstance(verifier, ExactSpec):
        positive = positive_candidate(verifier)
        assert positive is not None
        negative = f"{positive}\n__incorrect_answer__"
    else:
        return [CheckResult(check="grader_controls", status=CheckStatus.UNSUPPORTED, detail=grader.mode)]

    return answer_checks(task, (("empty", "", 0.0), ("reference", positive, 1.0), ("perturbed", negative, 0.0)))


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


def answer_checks(task: TaskSpec, controls: Iterable[tuple[str, str, float]]) -> list[CheckResult]:
    """Grade control answers while retaining unavailable graders as unsupported."""
    results = []
    for name, answer, expected in controls:
        result = _grade_control(task, answer)
        passed = (
            result.reward == expected
            if result.status == Outcome.GRADED
            else (expected == 0.0 and result.status == Outcome.SUBMISSION_FAILURE)
        )
        status = CheckStatus.PASS if passed else CheckStatus.FAIL
        if result.status in (Outcome.UNAVAILABLE, Outcome.INFRA_ERROR):
            status = CheckStatus.UNSUPPORTED
        results.append(CheckResult(check=name, status=status, detail=f"{result.status}: reward={result.reward}"))
    return results


def math_answer_controls(task: TaskSpec, verifier: MathSpec) -> Iterator[AnswerControl]:
    """Build math replies and their expected rewards from the reference and last user message."""
    reference = positive_candidate(verifier)
    assert reference is not None
    yield AnswerControl(name="empty", answer="", expected_reward=0.0)
    yield AnswerControl(name="reference", answer=reference, expected_reward=1.0)

    expected = strip_math_delimiters(verifier.expected)
    respelled = LATEX_FRACTION.sub(lambda _: r"\dfrac", expected)
    if verifier.profile is MathProfile.ANCHORED:
        choice = math_reference_choice(respelled)
        value = choice[1] if choice is not None else respelled
        yield AnswerControl(
            name="reference_variant", answer=f"The answer is {collapse_whitespace(value)}.", expected_reward=1.0
        )
    elif respelled != expected:
        yield AnswerControl(name="reference_variant", answer=rf"\boxed{{{respelled}}}", expected_reward=1.0)

    perturbed = _math_perturbation(verifier, expected)
    if perturbed is not None:
        yield AnswerControl(name="perturbed", answer=rf"\boxed{{{perturbed}}}", expected_reward=0.0)
        if verifier.profile is MathProfile.ANCHORED:
            yield AnswerControl(name="unboxed_perturbed", answer=f"The answer is {perturbed}.", expected_reward=0.0)

    for event in reversed(task.context.events):
        if isinstance(event, TextMessage) and event.role == "user":
            yield AnswerControl(name="prompt_echo", answer=event.content, expected_reward=0.0)
            break


def _math_perturbation(verifier: MathSpec, expected: str) -> str | None:
    if verifier.math_type is not MathType.SCALAR or verifier.allow_additive_constant:
        return None
    if re.fullmatch(PLAIN_DECIMAL, expected) and expected.strip("+-0."):
        return rf"{expected}\sqrt{{3}}"
    # A nonzero coefficient times a square root greater than one differs from the coefficient.
    if (radical := COEFFICIENT_RADICAL.fullmatch(expected)) and radical[1].strip("+-0."):
        return radical[1]
    return None


def _action_checks(task: TaskSpec, verifier: PredictedActionSpec) -> list[CheckResult]:
    calls = tuple(
        ConversationToolCall(call_id=f"control-{index}", name=call.name, arguments=call.arguments)
        for index, call in enumerate(verifier.expected_calls)
    )
    reference = AssistantToolCalls(calls=calls)
    wrong = AssistantToolCalls(calls=(calls[0].model_copy(update={"name": "__wrong_tool__"}), *calls[1:]))
    results = []
    for name, response, expected in (
        ("empty", TextMessage(role="assistant", content=""), 0.0),
        ("reference", reference, 1.0),
        ("perturbed", wrong, 0.0),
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
