# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade an attempt in process with the task's verifyit mode.

The task's answer format extracts one typed submission; this module adapts it to a verifyit
candidate and maps the verifyit reward to a ``GradeResult``. verifyit owns specification
validation and scoring.
"""

import json
import math
import re

from openai import APIError
from verifyit.candidate import Candidate, grade_candidate, grade_ejection_candidate
from verifyit.grade import GradingInfraError, InvalidTask, Reward, Status, empty_output_policy
from verifyit.modes.extract import extract_boxed
from verifyit.modes.grade_judge import JudgeConnection, grade_judge_candidate
from verifyit.reasoning_markup import COMPLETED_STOP_REASON, ReasoningReply
from verifyit.spec import (
    EmptyOutputPolicy,
    ExactSpec,
    JudgeSpec,
    MathProfile,
    MathSpec,
    NumericSpec,
    PredictedActionSpec,
    ReasoningMarkupSpec,
    Spec,
    StructuredExactSpec,
    UnsolvableSpec,
)
from verifyit.spec import FunctionCall as CandidateCall

from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    ActionSubmission,
    AnswerType,
    AssistantToolCalls,
    Boxed,
    GradingAttempt,
    JsonSubmission,
    PlainText,
    ScriptGrader,
    StateSubmission,
    Submission,
    SubmissionFailure,
    TaskSpec,
    TextMessage,
    TextSubmission,
    VerifyitGrader,
    verifyit_spec,
)
from taskcompendium.runtime.resources import resource_bytes
from taskcompendium.submission import (
    EJECT_CALL_NAME,
    extract_submission,
    has_ejection,
    is_ejection,
    native_action_text,
    require_submission_compatibility,
    visible_format,
)

_DEGREE_SIGN = "°"


def grade_result(verifier: Spec | None, verdict: Reward) -> GradeResult:
    """Normalize verifyit outcomes independently of where the verifier ran."""
    if (
        not isinstance(verdict.status, Status)
        or not isinstance(verdict.detail, dict)
        or isinstance(verdict.reward, bool)
        or not isinstance(verdict.reward, int | float)
        or not 0 <= verdict.reward <= 1
        or not math.isfinite(verdict.reward)
        or (verdict.status != Status.SCORED and verdict.reward != 0)
    ):
        raise ValueError("Invalid verifier verdict")
    if verdict.status == Status.SCORED:
        if isinstance(verifier, NumericSpec) and verdict.detail.get("reason") == "invalid_numeric_candidate":
            if verdict.reward != 0:
                raise ValueError("Invalid numeric submissions cannot receive a positive reward")
            return GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, verdict.detail.get("error"), verdict.detail)
        return GradeResult(Outcome.GRADED, float(verdict.reward), verdict.detail.get("error"), verdict.detail)
    status = Outcome.INVALID_TASK if verdict.status == Status.INVALID_TASK else Outcome.INFRA_ERROR
    return GradeResult(status, None, verdict.detail.get("error"), verdict.detail)


def parse_grade_result(verifier: Spec | None, data: bytes) -> GradeResult:
    """Decode a Verifyit verdict from a mode or a task-owned script."""
    try:
        verdict = json.loads(data)
        if not isinstance(verdict, dict):
            raise ValueError("Verifier verdict must be an object")
        return grade_result(verifier, Reward(verdict["reward"], Status(verdict["status"]), verdict["detail"]))
    except (KeyError, TypeError, ValueError):
        return GradeResult(Outcome.INFRA_ERROR, None, "Invalid verifier verdict", failure=GradingFailure.INVALID_REWARD)


def answer_submission(task: TaskSpec, attempt: GradingAttempt) -> Submission:
    """The submission the task's answer type and format select from an attempt.

    Raises ``SubmissionFailure`` when the attempt carries no valid submission.
    """
    if task.answer_type in CONVERSATION_ANSWERS:
        submission = extract_submission(
            task.answer_format, attempt, answer_type=task.answer_type, context_length=len(task.context.events)
        )
        if is_ejection(submission) and not any(tool.name == EJECT_CALL_NAME for tool in task.final_tools):
            raise SubmissionFailure("Ejection was not advertised for this task")
        if (
            isinstance(visible_format(task.answer_format), Boxed)
            and isinstance(submission, TextSubmission)
            and isinstance(task.grader, VerifyitGrader)
            and task.grader.mode == "exact"
        ):
            # One complete LaTeX text group in a math box renders a plain word or phrase.
            group = re.fullmatch(r"\\text\{([A-Za-z]+(?:[ -][A-Za-z]+)*)\}", submission.value)
            if group:
                match verifyit_spec(task.grader):
                    case ExactSpec(expected=[reference], substring=False) if "\\" not in reference:
                        return TextSubmission(group[1])
        return submission
    if task.answer_type == AnswerType.STATE:
        if attempt.state is None:
            raise SubmissionFailure("State submission requires captured state")
        return attempt.state
    if task.answer_type == AnswerType.FILE and len(task.output_paths) == 1:
        return file_submission(task.output_paths[0], attempt)
    raise TypeError(f"A {task.answer_type} answer is not extracted from the attempt")


def file_submission(path: str, attempt: GradingAttempt) -> TextSubmission:
    """The text of the one captured answer file.

    Raises ``SubmissionFailure`` when the agent left no file there or the file is not UTF-8 text.
    """
    content = attempt.files.get(path)
    if content is None:
        raise SubmissionFailure(f"No answer file at {path}")
    try:
        return TextSubmission(content.decode())
    except UnicodeDecodeError as error:
        raise SubmissionFailure(f"The answer file at {path} is not UTF-8 text") from error


def terminal_grade(verifier: Spec, submission: Submission) -> GradeResult | None:
    """Score ejection or a normal answer to a privately unsolvable task."""
    if is_ejection(submission):
        return grade_result(verifier, grade_ejection_candidate(verifier))
    if isinstance(verifier, UnsolvableSpec):
        return GradeResult(Outcome.GRADED, 0.0)
    return None


def _candidate(verifier: Spec, submission: Submission) -> Candidate:
    match verifier, submission:
        case StructuredExactSpec(), JsonSubmission(value=value) | StateSubmission(value=value):
            return value
        case PredictedActionSpec(), ActionSubmission(message=final):
            if not isinstance(final, AssistantToolCalls):
                return ()
            return tuple(CandidateCall(call.name, call.object_arguments()) for call in final.calls)
        case ReasoningMarkupSpec(), ActionSubmission(message=final):
            return final.content if isinstance(final, TextMessage) else final.content or ""
        case ExactSpec(), JsonSubmission(value=value) | StateSubmission(value=value):
            if not isinstance(value, str):
                raise SubmissionFailure("Text verifier requires a string JSON value")
            return value
        case StructuredExactSpec() | PredictedActionSpec(), _:
            raise TypeError(f"{type(verifier).__name__} cannot grade a {type(submission).__name__}")
        case _, TextSubmission(value=value):
            return value
    raise TypeError(f"{type(verifier).__name__} cannot grade a {type(submission).__name__}")


def gradeable_empty_text(task: TaskSpec, attempt: GradingAttempt, verifier: Spec | None) -> bool:
    """Whether a blank final text is a candidate under the verifier's explicit policy."""
    if task.answer_type not in CONVERSATION_ANSWERS or not isinstance(task.answer_format, PlainText):
        return False
    if any(has_ejection(event) for event in attempt.conversation.events[len(task.context.events) :]):
        return False
    if isinstance(task.grader, ScriptGrader):
        policy = task.grader.empty_output
    else:
        assert verifier is not None
        policy = empty_output_policy(verifier)
    if policy is not EmptyOutputPolicy.GRADE:
        return False
    final = attempt.conversation.events[-1]
    return isinstance(final, TextMessage) and final.role == "assistant" and not final.content.strip()


def _plain_quantity(reference: str, value: str) -> bool:
    """Recognize a change of unit notation without accepting a fragment of a longer claim."""
    if _DEGREE_SIGN in value:
        if re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", reference):
            return value == reference + _DEGREE_SIGN
        return value == re.sub(r"\^(?:\\circ\b|\{\\circ\})|\\text\{\s*degrees?\s*\}", _DEGREE_SIGN, reference)

    unit = re.search(r"\\(?:text|mbox|mathrm)\{\s*([A-Za-z. ]+)\}$", reference)
    if unit is None or unit.start() == 0:
        return False
    return value == reference[: unit.start()].rstrip() + " " + unit[1].strip()


def grade_answer(task: TaskSpec, attempt: GradingAttempt) -> GradeResult:
    """Extract the task's submission and score it with its in-process verifyit mode."""
    grader = task.grader
    if not isinstance(grader, VerifyitGrader) or grader.placement is not None:
        raise TypeError(f"In-process grading requires a verifyit grader without a placement, not {grader.kind}")
    verifier = verifyit_spec(grader)
    if task.answer_type in CONVERSATION_ANSWERS:
        require_submission_compatibility(task)
    try:
        submission = answer_submission(task, attempt)
        terminal = terminal_grade(verifier, submission)
        if terminal is not None:
            return terminal
        candidate = _candidate(verifier, submission)
    except SubmissionFailure as error:
        if not gradeable_empty_text(task, attempt, verifier):
            return GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, str(error))
        candidate = ""
    if (
        isinstance(verifier, MathSpec)
        and verifier.profile == MathProfile.ANCHORED
        and isinstance(visible_format(task.answer_format), Boxed)
        and isinstance(candidate, str)
        and _plain_quantity(verifier.expected, candidate)
    ):
        # VerifyIt's boxed parser can accept a matching fragment, so only restore a box for a complete quantity.
        final = attempt.conversation.events[-1]
        if isinstance(final, TextMessage) and extract_boxed(final.content) == candidate:
            candidate = final.content
    if isinstance(verifier, ReasoningMarkupSpec):
        assert isinstance(candidate, str)
        # An attempt without a stop reason is a complete reply, such as a golden or control reply.
        candidate = ReasoningReply(candidate, attempt.stop_reason or COMPLETED_STOP_REASON)
    resources = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    return grade_result(verifier, grade_candidate(verifier, candidate, resources))


def grade_remote_judge_answer(
    task: TaskSpec, attempt: GradingAttempt, connection: JudgeConnection | None
) -> GradeResult:
    """Grade one judge submission, using the explicit endpoint when its local gates do not decide."""
    grader = task.grader
    if not isinstance(grader, VerifyitGrader):
        raise TypeError(f"Remote judge grading requires a verifyit grader, not {grader.kind}")
    verifier = verifyit_spec(grader)
    if not isinstance(verifier, JudgeSpec):
        raise TypeError(f"Remote judge grading requires a judge verifier, not {grader.mode}")
    if task.answer_type in CONVERSATION_ANSWERS:
        require_submission_compatibility(task)
    try:
        submission = answer_submission(task, attempt)
    except SubmissionFailure as error:
        if not gradeable_empty_text(task, attempt, verifier):
            return GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, str(error))
        candidate = ""
    else:
        terminal = terminal_grade(verifier, submission)
        if terminal is not None:
            return terminal
        if isinstance(submission, TextSubmission):
            candidate = submission.value
        elif isinstance(submission, ActionSubmission):
            if isinstance(submission.message, TextMessage) and not submission.message.content.strip():
                return GradeResult(Outcome.GRADED, 0.0, detail={"reason": "empty_candidate"})
            candidate = native_action_text(submission.message)
        else:
            raise TypeError(f"A judge cannot grade a {type(submission).__name__}")
    if not candidate.strip() and verifier.empty_output is EmptyOutputPolicy.ZERO:
        return GradeResult(Outcome.GRADED, 0.0, detail={"reason": "empty_candidate"})
    resources = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    judge = verifier
    if judge.context and judge.context not in resources:
        return GradeResult(Outcome.INVALID_TASK, None, f"judge context {judge.context!r} is not in task resources")
    context = resources.get(judge.context, b"").decode(errors="replace")
    try:
        verdict = grade_judge_candidate(verifier, candidate, connection=connection, runtime=None, context=context)
    except InvalidTask as error:
        return GradeResult(Outcome.INVALID_TASK, None, str(error))
    except GradingInfraError as error:
        return GradeResult(Outcome.INFRA_ERROR, None, str(error), detail=error.detail)
    except APIError as error:
        return GradeResult(Outcome.INFRA_ERROR, None, str(error), detail={"provider_error": error.body})
    except (RuntimeError, OSError) as error:
        return GradeResult(Outcome.INFRA_ERROR, None, str(error))
    return grade_result(verifier, verdict)
