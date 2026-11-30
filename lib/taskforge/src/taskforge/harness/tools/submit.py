# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Author submission tool and gate check."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import override

from taskcompendium.models import TaskSpec

from taskforge.effects.context import Context
from taskforge.harness.protocol import SubmitRequest, ToolResult
from taskforge.harness.tools.standard import FILE_ERRORS, ValidatedTool
from taskforge.lowering import check_candidates
from taskforge.models import CONTROLS, Decline, ReviewFinding, Submission, Text
from taskforge.resources.env import ReadFile

type Gate = Callable[[Submission], tuple[str, ...]]


async def read_submission(
    ctx: Context, task_path: str, controls_path: str, notes: str, gate: Gate
) -> Submission | ToolResult:
    try:
        task = TaskSpec.model_validate_json(await ctx.emit(ReadFile(PurePosixPath(task_path))))
        controls = CONTROLS.validate_json(await ctx.emit(ReadFile(PurePosixPath(controls_path))))
        check_candidates(task, tuple(control.candidate for control in controls))
    except (ValueError, *FILE_ERRORS) as error:
        return ToolResult(f"Invalid draft: {error}")
    submission = Submission(task, controls, notes)
    findings = gate(submission)
    return ToolResult("\n".join(findings)) if findings else submission


@dataclass(frozen=True, slots=True)
class SubmitArgs:
    notes: str = ""


@dataclass(frozen=True, slots=True)
class SubmitTool(ValidatedTool[SubmitArgs]):
    gate: Gate
    task_path: str
    controls_path: str
    name = "submit"
    description = "Submit the task JSON and controls JSON after validation."
    args_type = SubmitArgs

    @override
    async def run(self, ctx: Context, args: SubmitArgs) -> ToolResult | SubmitRequest:
        result = await read_submission(ctx, self.task_path, self.controls_path, args.notes, self.gate)
        return result if isinstance(result, ToolResult) else SubmitRequest(result)


@dataclass(frozen=True, slots=True)
class DeclineArgs:
    finding: int
    reason: Text


@dataclass(frozen=True, slots=True)
class RevisedArgs:
    notes: str = ""
    declined: tuple[DeclineArgs, ...] = ()


@dataclass(frozen=True, slots=True)
class RevisedSubmitTool(ValidatedTool[RevisedArgs]):
    """``submit`` during a revision after solve-review, recording any declined findings."""

    submit: SubmitTool
    findings: tuple[ReviewFinding, ...]
    name = "submit"
    description = (
        f"{SubmitTool.description} `declined` lists each solve-review finding you decline by its number, with a reason."
    )
    args_type = RevisedArgs

    @override
    async def run(self, ctx: Context, args: RevisedArgs) -> ToolResult | SubmitRequest:
        numbers = [decline.finding for decline in args.declined]
        if any(not 0 <= n < len(self.findings) for n in numbers) or len(set(numbers)) != len(numbers):
            return ToolResult(f"declined names each finding at most once, by its number 0..{len(self.findings) - 1}")
        outcome = await self.submit.run(ctx, SubmitArgs(args.notes))
        if not isinstance(outcome, SubmitRequest):
            return outcome
        declined = tuple(Decline(self.findings[d.finding], d.reason) for d in args.declined)
        return SubmitRequest(replace(outcome.submission, declined=declined))
