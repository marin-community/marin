# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Derive a task's contract shape from its final TaskSpec, independently of declared tags.

The derived shape — agentic, turn count, reply-only delivery, workspace grading and grader
type — is computed late in ingestion from the finished contract. Shape tags are assigned
from this measurement and never declared: stored copies are ignored, and tags keep only
what the contract cannot tell (license, family, upstream provenance).
"""

from collections import Counter
from dataclasses import dataclass, field

from verifyit.spec import JudgeSpec

from taskcompendium.execution_applicability import is_nonagentic_task
from taskcompendium.grader_type import GraderType, JudgeDetails, derive_grader_type
from taskcompendium.models import (
    AnswerType,
    AssistantToolCalls,
    Grader,
    ScriptGrader,
    TaskSpec,
    TextMessage,
    ToolResult,
    VerifyitGrader,
    judge_spec,
)

REPLY_ANSWER_TYPES = frozenset({AnswerType.TEXT, AnswerType.NUMBER, AnswerType.JSON})
"""Answer types delivered as text in the assistant reply, not in a workspace file or state."""

SHAPE_TAGS = frozenset({"agentic", "single-turn", "multi-turn", "reply-only"})
"""Tags the build derives from the measured contract; no declaration carries them."""


@dataclass(frozen=True)
class DerivedContract:
    """One task's derived contract shape."""

    agentic: bool
    single_turn: bool
    reply_only: bool
    workspace_graded: bool
    grader_type: GraderType


def is_workspace_graded(grader: Grader) -> bool:
    """Whether the grader runs in a fresh machine the agent never shares.

    In-process verifyit comparators and host-side judges grade the extracted answer without a
    grading machine; script graders and env-backed verifyit modes provision one.
    """
    if isinstance(grader, ScriptGrader):
        return True
    return isinstance(grader, VerifyitGrader) and grader.environment is not None


def derive_contract(task: TaskSpec) -> DerivedContract:
    """Derive one task's contract shape from its final TaskSpec.

    ``single_turn`` counts user turns: a task is single-turn when its context carries exactly
    one user message and no tool-call history. System and developer messages and a prefilled
    assistant prefix are context, not turns — the model still replies once — while historical
    assistant tool calls and their results make the task multi-step.

    ``reply_only`` records that the finished contract asks for the answer as an assistant reply;
    for rewritten sources the converter's delivery rewrite is what produced that shape, so the
    rewrite need not be re-recorded.
    """
    events = task.context.events
    user_turns = sum(1 for event in events if isinstance(event, TextMessage) and event.role == "user")
    tool_history = any(isinstance(event, (AssistantToolCalls, ToolResult)) for event in events)
    return DerivedContract(
        agentic=not is_nonagentic_task(task),
        single_turn=user_turns == 1 and not tool_history,
        reply_only=task.answer_type in REPLY_ANSWER_TYPES,
        workspace_graded=is_workspace_graded(task.grader),
        grader_type=derive_grader_type(task.grader),
    )


@dataclass(frozen=True)
class DerivedContractSummary:
    """A population's derived contract shape, with per-value grader-type counts."""

    task_count: int
    grader_type_counts: dict[str, int] = field(default_factory=dict)
    agentic_count: int = 0
    single_turn_count: int = 0
    reply_only_count: int = 0
    workspace_graded_count: int = 0
    judge_rubric_counts: dict[str, int] = field(default_factory=dict)
    judge_reference_count: int = 0
    judge_no_reference_count: int = 0

    @property
    def grader_type(self) -> GraderType:
        """The source-level value: the single derived type, or ``MIXED`` with a breakdown."""
        types = [GraderType(value) for value in self.grader_type_counts]
        if len(types) > 1:
            return GraderType.MIXED
        if not types:
            raise ValueError("Cannot name the grader type of an empty population")
        return types[0]

    @property
    def mixed(self) -> bool:
        return len(self.grader_type_counts) > 1

    def judge_details(self) -> JudgeDetails | None:
        """The population's judge profile, only when every judge shares one rubric."""
        if not self.judge_rubric_counts or len(self.judge_rubric_counts) > 1:
            return None
        rubric = next(iter(self.judge_rubric_counts))
        return JudgeDetails(
            rubric=rubric,
            model="",
            reference_based=self.judge_reference_count > 0 and self.judge_no_reference_count == 0,
            exact_gate=False,
        )


def summary_shape_tags(summary: DerivedContractSummary) -> frozenset[str]:
    """The population-wide shape tags the measured contract assigns.

    ``agentic`` holds when any task is agentic. ``single-turn``, ``multi-turn``
    and ``reply-only`` are population-wide claims: ``single-turn`` only when
    every task is single-turn, ``multi-turn`` only when none is, and
    ``reply-only`` only when every task is. A population mixed across turn
    counts claims neither turns tag, and an empty population claims nothing.
    """
    if summary.task_count == 0:
        return frozenset()
    tags = set()
    if summary.agentic_count > 0:
        tags.add("agentic")
    if summary.single_turn_count == summary.task_count:
        tags.add("single-turn")
    elif summary.single_turn_count == 0:
        tags.add("multi-turn")
    if summary.reply_only_count == summary.task_count:
        tags.add("reply-only")
    return frozenset(tags)


def summarize_contracts(
    derived: tuple[DerivedContract, ...], judges: tuple[JudgeSpec, ...] = ()
) -> DerivedContractSummary:
    """Aggregate derived task contracts into a source-level summary.

    ``judges`` carries one judge contract per ``LLM_JUDGE`` task, so the summary can record the
    rubric and reference profile the population's judges actually use.
    """
    if not derived:
        raise ValueError("A contract summary requires at least one task")
    return DerivedContractSummary(
        task_count=len(derived),
        grader_type_counts=dict(sorted(Counter(contract.grader_type.value for contract in derived).items())),
        agentic_count=sum(contract.agentic for contract in derived),
        single_turn_count=sum(contract.single_turn for contract in derived),
        reply_only_count=sum(contract.reply_only for contract in derived),
        workspace_graded_count=sum(contract.workspace_graded for contract in derived),
        judge_rubric_counts=dict(sorted(Counter(judge.rubric for judge in judges).items())),
        judge_reference_count=sum(bool(judge.references) or bool(judge.exact_gate_answers) for judge in judges),
        judge_no_reference_count=sum(not (bool(judge.references) or bool(judge.exact_gate_answers)) for judge in judges),
    )


def task_contracts(tasks: tuple[TaskSpec, ...]) -> DerivedContractSummary:
    """Derive and summarize a source population in one pass."""
    contracts = tuple(derive_contract(task) for task in tasks)
    judges = tuple(
        spec
        for task, contract in zip(tasks, contracts, strict=True)
        if contract.grader_type is GraderType.LLM_JUDGE
        for spec in (judge_spec(task.grader),)
        if spec is not None
    )
    return summarize_contracts(contracts, judges)
