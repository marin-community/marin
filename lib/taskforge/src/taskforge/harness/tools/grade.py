# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import PurePosixPath
from typing import override

from rolloutengine.engine import RolloutEngine
from shellbox.context import ShellboxContext
from taskcompendium.grading_result import Outcome
from taskcompendium.models import CONVERSATION_ANSWERS, PlainText, TaskSpec, VerifyitGrader, judge_spec
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import Mode

from taskforge.effects.context import Context
from taskforge.effects.events import event_digest
from taskforge.effects.issues import EnvironmentSetupFailed, Hold, OutputBudgetExhausted
from taskforge.harness.protocol import DraftPreparation, ToolResult
from taskforge.harness.tools.base import FILE_ERRORS, ValidatedTool
from taskforge.harness.tools.submit import read_draft_task
from taskforge.lowering import InvalidTaskSpec, LoweringSettings, check_candidates, lower
from taskforge.model.content_hash import digest, pretty_json
from taskforge.model.controls import Candidate
from taskforge.model.verdict import grader_checks
from taskforge.resources.env import ReadFile
from taskforge.resources.grading import GradeCandidate, candidate_root

STDIO_FAILURES = frozenset({"build_failed", "command_failed", "runtime_error", "timeout"})
PYTHON_RUNTIME_ERROR = re.compile(
    r"(?m)^(SyntaxError|IndentationError|TabError|ModuleNotFoundError|ImportError|ValueError|TypeError|"
    r"UnboundLocalError|NameError|ZeroDivisionError|IndexError|KeyError|EOFError|AssertionError|FileNotFoundError)\b"
)


def stdio_draft_feedback(task: TaskSpec, detail: dict[str, object]) -> dict[str, object]:
    """Return actionable metadata without disclosing private inputs, outputs or stderr."""
    reason = detail.get("reason")
    feedback: dict[str, object] = {
        "reason": reason if isinstance(reason, str) and reason in STDIO_FAILURES else "output_mismatch",
    }
    for name in ("passed", "total"):
        value = detail.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            feedback[name] = value
    stderr = detail.get("stderr")
    if reason == "runtime_error" and isinstance(stderr, str):
        errors = PYTHON_RUNTIME_ERROR.findall(stderr)
        if errors:
            exception = errors[-1]
            feedback["exception"] = exception
            if (
                exception == "SyntaxError"
                and task.answer_type in CONVERSATION_ANSWERS
                and isinstance(task.answer_format, PlainText)
            ):
                feedback["submission_format"] = "Use raw source or one enclosing code fence with no surrounding prose."
    return feedback


@dataclass(frozen=True, slots=True)
class CandidateArgs:
    reply: str
    files: tuple[str, ...] = ()


def resource_path(path: str, root: PurePosixPath) -> str:
    """``path`` relative to ``root``, the directory grading stages candidate files under."""
    absolute = PurePosixPath(path)
    if not absolute.is_absolute():
        return path
    if not absolute.is_relative_to(root):
        raise ValueError(f"candidate file {path} is outside the workspace {root}; pass a path relative to {root}")
    return str(absolute.relative_to(root))


async def read_candidate(ctx: Context, args: CandidateArgs, task: TaskSpec) -> Candidate:
    root = candidate_root(task)
    files = tuple(
        [
            inline_resource(resource_path(path, root), await ctx.emit(ReadFile(PurePosixPath(path))))
            for path in args.files
        ]
    )
    return Candidate(args.reply, files)


def draft_failure(error: Exception, task: TaskSpec | None = None) -> ToolResult:
    message = f"Cannot grade draft: {error}"
    return ToolResult(message, grade_key=digest(("draft", task, message)))


def draft_grade_key(request: GradeCandidate, feedback: str) -> str:
    """Track the inspected files for VerifyIt's workspace-only verifier."""
    grader = request.spec.task.grader
    if isinstance(grader, VerifyitGrader) and grader.mode == Mode.WORKSPACE_STATE:
        workspace_grade = replace(request, candidate=replace(request.candidate, reply=""))
        return digest((event_digest(workspace_grade), feedback))
    return event_digest(request)


class GradeFeedback(StrEnum):
    VERDICTS = "verdicts"
    DRAFT = "draft"


@dataclass(frozen=True, slots=True)
class GradeTool(ValidatedTool[CandidateArgs]):
    task_path: str
    machines: ShellboxContext
    settings: LoweringSettings
    engine: RolloutEngine | None = None
    prepare_task: DraftPreparation | None = None
    feedback: GradeFeedback = GradeFeedback.VERDICTS
    name = "grade"
    description = "Grade a candidate reply and workspace files against the current task draft."
    args_type = CandidateArgs

    @override
    async def run(self, ctx: Context, args: CandidateArgs) -> ToolResult:
        try:
            task = await read_draft_task(ctx, self.task_path, self.prepare_task)
        except (ValueError, *FILE_ERRORS) as error:
            return draft_failure(error)
        try:
            candidate = await read_candidate(ctx, args, task)
            check_candidates(task, (candidate,))
        except (ValueError, *FILE_ERRORS) as error:
            return ToolResult(f"Cannot grade draft: {error}")
        try:
            spec = lower(task, self.settings, self.machines, engine=self.engine)
        except InvalidTaskSpec as error:
            return draft_failure(error, task)
        except (ValueError, NotImplementedError) as error:
            # A host that cannot run a valid draft is not the author's defect; submit's gate holds the same way.
            raise Hold(f"Lowering failed: {error}") from error
        request = GradeCandidate(spec, candidate)
        try:
            result = await ctx.emit(request)
        except OutputBudgetExhausted as error:
            # The grading machine's budget, not the caller's session: raised, it would read as the caller's own
            # exhausted search. The caller may grade another candidate; reproducing this one stays inconclusive.
            return ToolResult(f"Grading this candidate failed and produced no grade: {error} on the grading machine")
        except EnvironmentSetupFailed as error:
            return ToolResult(f"Cannot grade draft: its environment's setup commands failed: {error}")
        try:
            checks = grader_checks(result)
        except ValueError as error:
            return ToolResult(
                "Grader checks must be a list of {name: string, passed: boolean, weight: number}; "
                f"fix the grader output: {error}"
            )
        feedback: dict[str, object] = {"reward": result.reward, "status": result.status, "grader_checks": checks}
        if (
            self.feedback is GradeFeedback.DRAFT
            and isinstance(task.grader, VerifyitGrader)
            and task.grader.mode == Mode.STDIO
            and result.status is Outcome.GRADED
            and result.reward == 0
            and result.detail
        ):
            feedback["stdio"] = stdio_draft_feedback(task, result.detail)
        if (
            self.feedback is GradeFeedback.DRAFT
            and isinstance(task.grader, VerifyitGrader)
            and task.grader.mode == Mode.JUDGE
            and result.status is Outcome.GRADED
            and result.detail
        ):
            criteria = result.detail.get("criteria")
            if result.detail.get("gate") == "answer_fields" and (judge := judge_spec(task.grader)) is not None:
                feedback["judge"] = {
                    "gate": "answer_fields",
                    "submission_format": (
                        "Use one JSON object with exactly the listed keys. Supply numbers for numeric fields "
                        "and nonempty strings for qualitative fields."
                    ),
                    "numeric_fields": [field.name for field in judge.answer_fields if field.expected],
                    "qualitative_fields": [field.name for field in judge.answer_fields if field.criterion],
                }
            elif isinstance(criteria, list) and all(
                isinstance(entry, dict) and isinstance(entry.get("passed"), bool) for entry in criteria
            ):
                feedback["judge"] = {
                    "failed_criteria": [index for index, entry in enumerate(criteria, start=1) if not entry["passed"]],
                }
        if (
            isinstance(task.grader, VerifyitGrader)
            and task.grader.mode == "ifeval"
            and result.detail is not None
            and "constraints" in result.detail
        ):
            feedback["constraint_verdicts"] = [
                {
                    "name": check["name"],
                    "passed": check["passed"],
                    **(
                        {"detail": check["detail"]}
                        if self.feedback is GradeFeedback.DRAFT and not check["passed"]
                        else {}
                    ),
                }
                for check in result.detail["constraints"]
            ]
        content = pretty_json(feedback)
        if result.status is not Outcome.GRADED:
            return ToolResult(content)
        # Equivalent full-credit replies to a machine-free draft add no new grader evidence.
        draft_validated = result.reward == 1 and task.environment_requirements.docker_image is None
        if self.feedback is GradeFeedback.DRAFT:
            semantic_key = digest((task, content)) if draft_validated else None
            return ToolResult(content, grade_key=semantic_key, exact_draft_grade_key=draft_grade_key(request, content))
        evidence = task if draft_validated else event_digest(request)
        return ToolResult(content, grade_key=digest((evidence, content)))
