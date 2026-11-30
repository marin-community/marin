# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Core Taskforge domain types: stages, LLM messages, controls, validation evidence, and workpieces."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import TaskResource, TaskSpec

from taskforge.content_hash import digest
from taskforge.proposal import TaskProposal

DEFAULT_WORKDIR = "/workspace"
"""Default machine working directory when a task does not declare one."""
TASK_FILENAME = "task.json"
CONTROLS_FILENAME = "controls.json"

# ---------------------------------------------------------------------------
# Stages and coordinator exits
# ---------------------------------------------------------------------------


class Stage(StrEnum):
    AUTHOR = "author"
    VALIDATE = "validate"
    CONFIRM = "confirm"
    REVIEW = "review"


@dataclass(frozen=True, slots=True)
class Exit:
    """Base type for stage exit values; transitions dispatch on concrete subclasses."""


# ---------------------------------------------------------------------------
# Provider-independent LLM values
# ---------------------------------------------------------------------------


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    ABORT = "abort"


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    reasoning: str = ""


@dataclass(frozen=True, slots=True)
class ToolSchema:
    name: str
    description: str
    parameters: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0


@dataclass(frozen=True, slots=True)
class Completion:
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: FinishReason = FinishReason.STOP
    usage: Usage = Usage()
    reasoning: str = ""
    retries: tuple[str, ...] = ()
    wall_time: float = 0.0
    ttft: float = 0.0


TOOL_SCHEMA = TypeAdapter(ToolSchema)


# ---------------------------------------------------------------------------
# Controls and per-check grader evidence
# ---------------------------------------------------------------------------


class ControlKind(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    MALFORMED = "malformed"


EXPECTED_STATUSES = frozenset({Outcome.GRADED, Outcome.SUBMISSION_FAILURE})


@dataclass(frozen=True, slots=True)
class RewardBand:
    """Expected grading outcome for a control or adversary candidate.

    A graded expectation with only an upper bound (or a 0.0 lower bound) is a
    no-credit expectation: a submission failure, which scores zero, also meets it.
    """

    status: Outcome
    reward_min: float | None = None
    reward_max: float | None = None

    def __post_init__(self) -> None:
        if self.status not in EXPECTED_STATUSES:
            raise ValueError(f"A control expects a graded result or a submission failure, not {self.status}")
        bounds = (self.reward_min, self.reward_max)
        if self.status == Outcome.SUBMISSION_FAILURE and bounds != (None, None):
            raise ValueError("A submission failure should not have reward bounds")
        for bound in bounds:
            if bound is not None and not (math.isfinite(bound) and 0 <= bound <= 1):
                raise ValueError(f"Reward bound {bound} is outside [0, 1]")
        if self.reward_min is not None and self.reward_max is not None and self.reward_min > self.reward_max:
            raise ValueError("Reward bounds are reversed")

    @property
    def no_credit(self) -> bool:
        """Whether the expectation asks only that the submission earn at most ``reward_max``."""
        return self.status == Outcome.GRADED and self.reward_min in (None, 0.0) and self.reward_max is not None

    def met_by(self, grade: GradeResult) -> bool:
        """Return whether ``grade`` satisfies this reward expectation."""
        if self.no_credit and grade.status == Outcome.SUBMISSION_FAILURE:
            return True
        if grade.status != self.status:
            return False
        if self.status != Outcome.GRADED:
            return True
        assert grade.reward is not None
        if self.reward_min is not None and grade.reward < self.reward_min:
            return False
        return self.reward_max is None or grade.reward <= self.reward_max


@dataclass(frozen=True, slots=True)
class Candidate:
    reply: str
    files: tuple[TaskResource, ...] = ()


@dataclass(frozen=True, slots=True)
class Control:
    candidate: Candidate
    expected: RewardBand
    kind: ControlKind


CONTROL = TypeAdapter(Control)
CONTROLS = TypeAdapter(tuple[Control, ...])


@dataclass(frozen=True, slots=True)
class GraderCheck:
    """One independently gradable property of a submission and whether it held."""

    name: str
    passed: bool
    weight: float


def _parse_check(entry: object) -> GraderCheck:
    if not isinstance(entry, dict):
        raise ValueError(f"A grader check must be an object, got {entry!r}")
    name = entry.get("name")
    passed = entry.get("passed")
    weight = entry.get("weight")
    if not isinstance(name, str) or not isinstance(passed, bool):
        raise ValueError(f"A grader check needs a string name and a boolean passed: {entry!r}")
    if isinstance(weight, bool) or not isinstance(weight, int | float):
        raise ValueError(f"A grader check needs a numeric weight: {entry!r}")
    return GraderCheck(name, passed, float(weight))


def grader_checks(grade: GradeResult) -> tuple[GraderCheck, ...] | None:
    """Parse per-check results from ``grade.detail['checks']``, or return ``None`` if absent."""
    if grade.detail is None or "checks" not in grade.detail:
        return None
    entries = grade.detail["checks"]
    if not isinstance(entries, list):
        raise ValueError(f"Grader checks must be a list, got {entries!r}")
    return tuple(_parse_check(entry) for entry in entries)


# ---------------------------------------------------------------------------
# Validation evidence, outcomes, and review decisions
# ---------------------------------------------------------------------------


class Cause(StrEnum):
    """Why a trial has no usable grade."""

    AGENT_TIMEOUT = "agent_timeout"
    BUDGET_EXHAUSTED = "budget_exhausted"
    GENERATION_LIMIT = "generation_limit"
    TIME_LIMIT = "time_limit"
    GRADER_TIMEOUT = "grader_timeout"
    GRADER_MISSING_REWARD = "grader_missing_reward"
    GRADER_EMPTY_REWARD = "grader_empty_reward"
    GRADER_INVALID_REWARD = "grader_invalid_reward"
    GRADER_INVALID_CHECKS = "grader_invalid_checks"
    GRADER_REWARD_RANGE = "grader_reward_range"
    GRADER_EXECUTION = "grader_execution"
    GRADER_INFRA = "grader_infra"
    INVALID_TASK = "invalid_task"
    VERIFIER_SKIPPED = "verifier_skipped"
    NO_GRADE = "no_grade"
    HELD = "held"


class TrialOutcome(StrEnum):
    """Settled classification of one solver trial."""

    GRADED = "graded"
    GENERATION_LIMIT = "generation_limit"
    TIME_LIMIT = "time_limit"
    BUDGET_EXHAUSTED = "budget_exhausted"
    FAULTED = "faulted"
    UNSCORED = "unscored"


LIMIT_OUTCOMES = frozenset({TrialOutcome.GENERATION_LIMIT, TrialOutcome.TIME_LIMIT})
PLACED_OUTCOMES = frozenset({TrialOutcome.GRADED, *LIMIT_OUTCOMES})


class BandOutcome(StrEnum):
    IN_BAND = "in_band"
    TOO_EASY = "too_easy"
    TOO_HARD = "too_hard"


class FindingKind(StrEnum):
    """What a solve-review finding says is wrong with the task. Difficulty is never one."""

    AMBIGUOUS_PROMPT = "ambiguous_prompt"
    GRADER_DEFECT = "grader_defect"
    ANSWER_LEAK = "answer_leak"
    ENVIRONMENT_PROBLEM = "environment_problem"


type Text = Annotated[str, Field(pattern=r"\S")]
"""Prose with at least one non-whitespace character, kept as entered."""


@dataclass(frozen=True, slots=True)
class Citation:
    """Verbatim quote from inclusive parts ``start..end`` of an evidence source."""

    source: str
    start: int
    end: int
    quote: Text


@dataclass(frozen=True, slots=True)
class ReviewFinding:
    """A task defect shown by solver trials, the concrete edit to fix it, and its quoted evidence."""

    kind: FindingKind
    description: Text
    edit: Text
    citations: Annotated[tuple[Citation, ...], Field(min_length=1)]

    @property
    def key(self) -> tuple[str, str, str]:
        """Identity across reports: kind, description, and edit, independent of citations."""
        return (self.kind.value, self.description, self.edit)


def unique_findings(findings: Sequence[ReviewFinding]) -> tuple[ReviewFinding, ...]:
    """Deduplicate ``findings`` by ``ReviewFinding.key``, preserving first occurrence."""
    seen: dict[tuple[str, str, str], ReviewFinding] = {}
    for finding in findings:
        seen.setdefault(finding.key, finding)
    return tuple(seen.values())


class Attribution(StrEnum):
    """What a trial that did not pass reflects."""

    SOLVER = "solver"
    DEFECT = "defect"
    UNINFORMATIVE = "uninformative"


@dataclass(frozen=True, slots=True)
class TrialAccount:
    """Accounting for one solver trial that did not pass."""

    trial: int
    attribution: Attribution
    reason: Text


class EvidenceKind(StrEnum):
    """Validation evidence an acceptance went without."""

    SOLVE_REVIEW = "solve_review"
    TRANSCRIPTS = "transcripts"
    CONFIRMATION_TRIALS = "confirmation_trials"


@dataclass(frozen=True, slots=True)
class MissingEvidence:
    kind: EvidenceKind
    detail: str


class ReviewEnd(StrEnum):
    REPORTED = "reported"
    NO_REPORT = "no_report"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class SolveReview:
    """One solve-review of the evidence index identified by ``evidence`` (SHA-256 version)."""

    evidence: str
    end: ReviewEnd
    findings: tuple[ReviewFinding, ...] = ()
    dropped: tuple[tuple[ReviewFinding, str], ...] = ()
    accounts: tuple[TrialAccount, ...] = ()
    missing: tuple[MissingEvidence, ...] = ()
    notes: tuple[ReviewFinding, ...] = ()


@dataclass(frozen=True, slots=True)
class Decline:
    """A review finding the author declined to act on, with its reason."""

    finding: ReviewFinding
    reason: Text


class Response(StrEnum):
    """What became of a finding a review sent to the author."""

    REQUESTED = "requested"
    REVISED = "revised"
    DECLINED = "declined"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class FindingResponse:
    """The author's response to one finding from ``evidence[review]``."""

    review: int
    finding: ReviewFinding
    response: Response
    reason: str = ""
    discarded: bool = False


class RejectKind(StrEnum):
    TASK = "task"
    BUDGET = "budget"
    HOST = "host"


@dataclass(frozen=True, slots=True)
class Placement:
    """Structured solve-rate placement over graded and limited trials."""

    solved: int
    total: int
    band: BandOutcome

    def summary(self) -> str:
        return f"{self.solved} of {self.total} trials solved: {self.band}"


@dataclass(frozen=True, slots=True)
class Accept:
    band: BandOutcome
    reasons: tuple[str, ...] = ()
    restore: str | None = None
    kind: Literal["accept"] = "accept"
    missing: tuple[MissingEvidence, ...] = ()
    notes: tuple[ReviewFinding, ...] = ()

    def __post_init__(self) -> None:
        if self.restore == "":
            raise ValueError("restore digest must be non-empty when set")


@dataclass(frozen=True, slots=True)
class Confirm:
    """Provisional acceptance queued for a confirmation solver wave before terminal ``Accept``."""

    band: BandOutcome
    reasons: tuple[str, ...] = ()
    restore: str | None = None
    kind: Literal["confirm"] = "confirm"
    missing: tuple[MissingEvidence, ...] = ()
    notes: tuple[ReviewFinding, ...] = ()

    def __post_init__(self) -> None:
        if self.restore == "":
            raise ValueError("restore digest must be non-empty when set")


@dataclass(frozen=True, slots=True)
class Reject:
    category: RejectKind
    reasons: tuple[str, ...]
    kind: Literal["reject"] = "reject"


@dataclass(frozen=True, slots=True)
class Modify:
    findings: tuple[str, ...]
    placement: Placement | None = None
    fallback: str | None = None
    final: bool = False
    kind: Literal["modify"] = "modify"
    review: tuple[ReviewFinding, ...] = ()
    notes: tuple[ReviewFinding, ...] = ()

    def __post_init__(self) -> None:
        if self.fallback == "":
            raise ValueError("fallback digest must be non-empty when set")


@dataclass(frozen=True, slots=True)
class Retry:
    cause: Cause
    count: int
    reasons: tuple[str, ...] = ()
    kind: Literal["retry"] = "retry"


@dataclass(frozen=True, slots=True)
class Incomplete:
    reasons: tuple[str, ...]
    kind: Literal["incomplete"] = "incomplete"
    awaits: Literal["decision_model"] | None = None


@dataclass(frozen=True, slots=True)
class Abandon:
    reasons: Annotated[tuple[str, ...], Field(min_length=1)]
    kind: Literal["abandon"] = "abandon"

    def __post_init__(self) -> None:
        if not self.reasons or any(not reason.strip() for reason in self.reasons):
            raise ValueError("Abandon requires non-empty reasons")


type Decision = Annotated[Accept | Confirm | Reject | Modify | Retry | Incomplete | Abandon, Field(discriminator="kind")]


@dataclass(frozen=True, slots=True)
class CauseMeta:
    """Unified classification metadata for each non-graded ``Cause``."""

    outcome: TrialOutcome
    decision: type[Modify] | type[Reject] | type[Retry] | type[Incomplete] | None
    fault: bool = False


CAUSE_META: Mapping[Cause, CauseMeta] = MappingProxyType(
    {
        Cause.AGENT_TIMEOUT: CauseMeta(TrialOutcome.UNSCORED, Retry),
        Cause.NO_GRADE: CauseMeta(TrialOutcome.UNSCORED, Retry),
        Cause.GRADER_INFRA: CauseMeta(TrialOutcome.UNSCORED, None),
        Cause.HELD: CauseMeta(TrialOutcome.UNSCORED, Incomplete),
        Cause.BUDGET_EXHAUSTED: CauseMeta(TrialOutcome.BUDGET_EXHAUSTED, Reject),
        Cause.GENERATION_LIMIT: CauseMeta(TrialOutcome.GENERATION_LIMIT, None),
        Cause.TIME_LIMIT: CauseMeta(TrialOutcome.TIME_LIMIT, None),
        Cause.GRADER_TIMEOUT: CauseMeta(TrialOutcome.FAULTED, Modify, fault=True),
        Cause.GRADER_MISSING_REWARD: CauseMeta(TrialOutcome.FAULTED, Modify, fault=True),
        Cause.GRADER_EMPTY_REWARD: CauseMeta(TrialOutcome.FAULTED, Modify, fault=True),
        Cause.GRADER_INVALID_REWARD: CauseMeta(TrialOutcome.FAULTED, Modify, fault=True),
        Cause.GRADER_INVALID_CHECKS: CauseMeta(TrialOutcome.FAULTED, Modify, fault=True),
        Cause.GRADER_REWARD_RANGE: CauseMeta(TrialOutcome.FAULTED, Modify, fault=True),
        Cause.GRADER_EXECUTION: CauseMeta(TrialOutcome.FAULTED, Modify, fault=True),
        Cause.INVALID_TASK: CauseMeta(TrialOutcome.FAULTED, Modify, fault=True),
        Cause.VERIFIER_SKIPPED: CauseMeta(TrialOutcome.FAULTED, Modify, fault=True),
    }
)


@dataclass(frozen=True, slots=True)
class BandRules:
    """Inclusive solve-rate acceptance band."""

    low: float
    high: float
    accepted: frozenset[BandOutcome]

    def __post_init__(self) -> None:
        if not 0 <= self.low <= self.high <= 1:
            raise ValueError("the solve-rate band must satisfy 0 <= low <= high <= 1")
        if self.accepted - {BandOutcome.IN_BAND, BandOutcome.TOO_EASY}:
            raise ValueError("too-hard tasks cannot be accepted")

    def place(self, solve_rate: float) -> BandOutcome:
        if solve_rate < self.low:
            return BandOutcome.TOO_HARD
        if solve_rate > self.high:
            return BandOutcome.TOO_EASY
        return BandOutcome.IN_BAND


@dataclass(frozen=True, slots=True)
class TrialResult:
    """Recorded result of one solver trial slot; ``rollout_key`` addresses its cached generation."""

    trial: int
    grade: GradeResult | None
    cause: Cause | None = None
    detail: str = ""
    rollout_key: str | None = None

    @property
    def outcome(self) -> TrialOutcome:
        if self.cause is None:
            return TrialOutcome.GRADED if self.grade is not None else TrialOutcome.UNSCORED
        return CAUSE_META[self.cause].outcome


@dataclass(frozen=True, slots=True)
class ControlResult:
    index: int
    grade: GradeResult | None
    met: bool
    cause: Cause | None = None


class Defect(StrEnum):
    """How a grader mis-scores a candidate relative to the reward it deserves."""

    FALSE_ACCEPT = "false_accept"
    FALSE_REJECT = "false_reject"
    GRADER_CRASH = "grader_crash"


class ObservedStatus(StrEnum):
    GRADED = "graded"
    SUBMISSION_FAILURE = "submission_failure"
    GRADER_ERROR = "grader_error"


REWARD_TOLERANCE = 1e-6


@dataclass(frozen=True, slots=True)
class Observation:
    """What a grader did to a candidate: a finite reward iff status is graded."""

    status: ObservedStatus
    reward: float | None = None

    def __post_init__(self) -> None:
        if (self.status is ObservedStatus.GRADED) != (self.reward is not None and math.isfinite(self.reward)):
            raise ValueError("an observed reward is given, and finite, exactly when the status is graded")

    def matches(self, other: "Observation") -> bool:
        if self.reward is None or other.reward is None:
            return self.status is other.status
        return abs(self.reward - other.reward) <= REWARD_TOLERANCE


@dataclass(frozen=True, slots=True)
class DefectClaim:
    """Observed grader behavior kept distinct from the reward the candidate deserves."""

    defect: Defect
    observed: Observation
    deserved_reward: float | None

    def shown_by(self, observation: Observation) -> bool:
        """Return whether ``observation`` is wrong in the claimed direction."""
        if self.defect is Defect.GRADER_CRASH:
            return observation.status is ObservedStatus.GRADER_ERROR
        deserved = self.deserved_reward
        if deserved is None or observation.status is ObservedStatus.GRADER_ERROR:
            return False
        if observation.reward is None:
            return self.defect is Defect.FALSE_REJECT and deserved > REWARD_TOLERANCE
        if self.defect is Defect.FALSE_ACCEPT:
            return observation.reward > deserved + REWARD_TOLERANCE
        return observation.reward < deserved - REWARD_TOLERANCE


@dataclass(frozen=True, slots=True)
class AdversaryFinding:
    """A reported claim and its replay; ``met`` when a fresh verifier also showed the defect."""

    claim: str
    candidate: Candidate
    defect: DefectClaim
    grade: GradeResult | None
    met: bool
    cause: Cause | None = None


class AdversaryOutcome(StrEnum):
    """How an adversary search ended."""

    REPORTED = "reported"
    EXHAUSTED_CONTEXT = "exhausted_context"
    EXHAUSTED_OUTPUT = "exhausted_output"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class AdversaryResult:
    """One adversary search and its reproduced findings."""

    name: str
    outcome: AdversaryOutcome
    findings: tuple[AdversaryFinding, ...]
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ValidationResult:
    task_digest: str
    solver: tuple[TrialResult, ...]
    controls: tuple[ControlResult, ...]
    adversary: tuple[AdversaryResult, ...]
    lowering_error: str | None = None
    lowering_cause: Cause | None = None
    review: SolveReview | None = None
    confirms: int | None = None
    notes: tuple[ReviewFinding, ...] = ()


@dataclass(frozen=True, slots=True)
class Budget:
    max_modify_rounds: int
    max_validation_retries: int
    max_missing_trials: int = 0
    final_revisions: int = 1


VALIDATION_RESULT = TypeAdapter(ValidationResult)


# ---------------------------------------------------------------------------
# Workpiece, submission, and stage exit state
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Submission:
    task: TaskSpec
    controls: tuple[Control, ...]
    notes: str
    declined: tuple[Decline, ...] = ()

    @property
    def digest(self) -> str:
        return digest((self.task, self.controls))


@dataclass(frozen=True, slots=True)
class Fallback:
    """Accepted-band submission kept for restoration if a later revision faults or stops."""

    submission: Submission
    band: BandOutcome
    evidence: int


@dataclass(frozen=True, slots=True)
class Validated(Exit):
    result: ValidationResult


@dataclass(frozen=True, slots=True)
class Decided(Exit):
    decision: Decision
    fallback: Fallback | None = None


@dataclass(frozen=True, slots=True)
class Conversation:
    messages: tuple[Message, ...]
    tool_schemas: tuple[ToolSchema, ...]


class Terminal(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    ABANDONED = "abandoned"
    HELD = "held"


@dataclass(frozen=True, slots=True)
class Workpiece:
    """Immutable pipeline state for one proposal; update with ``dataclasses.replace``."""

    proposal: TaskProposal
    round: int = 0
    session: Conversation | None = None
    submission: Submission | None = None
    evidence: tuple[ValidationResult, ...] = ()
    decisions: tuple[Decision, ...] = ()
    terminal: Terminal | None = None
    fallback: Fallback | None = None
    accepted_with: BandOutcome | None = None
    responses: tuple[FindingResponse, ...] = ()


WORKPIECE = TypeAdapter(Workpiece)
