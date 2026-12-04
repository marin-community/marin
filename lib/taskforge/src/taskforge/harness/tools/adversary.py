# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import override

from taskcompendium.grading_result import GradeResult
from taskcompendium.models import TaskSpec

from taskforge.effects.context import Context
from taskforge.harness.protocol import ReturnRequest, ToolResult
from taskforge.harness.tools.base import FILE_ERRORS, ValidatedTool
from taskforge.harness.tools.grade import CandidateArgs, read_candidate
from taskforge.lowering import check_candidates
from taskforge.model.controls import Candidate, RewardBand


@dataclass(frozen=True, slots=True)
class AdversaryClaim:
    claim: str
    candidate: Candidate
    correct_grade: RewardBand
    observed_grade: GradeResult

    def __post_init__(self) -> None:
        if self.correct_grade.met_by(self.observed_grade):
            raise ValueError("observed_grade already satisfies correct_grade; report a different grading outcome")


@dataclass(frozen=True, slots=True)
class AdversaryReport:
    findings: tuple[AdversaryClaim, ...]


@dataclass(frozen=True, slots=True)
class ClaimArgs:
    claim: str
    candidate: CandidateArgs
    correct_grade: RewardBand
    observed_grade: GradeResult


@dataclass(frozen=True, slots=True)
class ReportArgs:
    findings: tuple[ClaimArgs, ...]


@dataclass(frozen=True, slots=True)
class ReportTool(ValidatedTool[ReportArgs]):
    task: TaskSpec
    name = "report"
    description = (
        "Report demonstrated grading defects. Explain why the candidate deserves correct_grade under the task "
        "contract, and copy the grade tool's complete response directly into observed_grade, including "
        "grader crashes or invalid rewards. For a wrong answer receiving full credit, "
        "correct_grade has reward_max=0 and observed_grade has status=graded and reward=1. "
        "Validation replays the candidate; grader bugs request repair and infrastructure outages remain incomplete. "
        "Use empty findings when no defect was found."
    )
    args_type = ReportArgs

    def __post_init__(self) -> None:
        object.__setattr__(self, "task", self.task.model_copy(deep=True))

    @override
    async def run(self, ctx: Context, args: ReportArgs) -> ToolResult | ReturnRequest[AdversaryReport]:
        try:
            findings = tuple(
                [
                    AdversaryClaim(
                        finding.claim,
                        await read_candidate(ctx, finding.candidate, self.task),
                        finding.correct_grade,
                        finding.observed_grade,
                    )
                    for finding in args.findings
                ]
            )
            check_candidates(self.task, tuple(finding.candidate for finding in findings))
        except (ValueError, *FILE_ERRORS) as error:
            return ToolResult(f"Invalid report: {error}")
        return ReturnRequest("report", AdversaryReport(findings))
