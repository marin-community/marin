# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage-owned state. Replace records rather than mutate nested task/grade payloads.

Pydantic frozen models would not freeze those nested payloads either. Callers own
nested payloads and must replace them; persistence boundaries serialize snapshots.
"""

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Annotated, Literal, TypedDict, Unpack

from pydantic import Field, TypeAdapter
from taskcompendium.models import TaskSpec

from taskforge.model.content_hash import digest
from taskforge.model.controls import Control
from taskforge.model.llm import Message, ToolSchema
from taskforge.model.proposal import TaskProposal
from taskforge.model.review import Accept, BandOutcome, Decision, Difficulty, ValidationResult


@dataclass(frozen=True, slots=True)
class Submission:
    task: TaskSpec
    controls: tuple[Control, ...]
    notes: str

    @property
    def digest(self) -> str:
        return digest((self.task, self.controls))


@dataclass(frozen=True, slots=True)
class Conversation:
    messages: tuple[Message, ...]
    tool_schemas: tuple[ToolSchema, ...]


class OriginKind(StrEnum):
    """The ``kind`` that tags each ``Origin`` variant in ``workpiece.json``."""

    GENERATED = "generated"
    REPAIRED = "repaired"


@dataclass(frozen=True, slots=True)
class Generated:
    """The proposal that seeded a new workpiece."""

    proposal: TaskProposal
    kind: Literal[OriginKind.GENERATED] = OriginKind.GENERATED


@dataclass(frozen=True, slots=True)
class Repaired:
    """The submission as the source delivered it, before any repair."""

    source: Submission
    kind: Literal[OriginKind.REPAIRED] = OriginKind.REPAIRED


type Origin = Annotated[Generated | Repaired, Field(discriminator="kind")]


class Terminal(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    ABANDONED = "abandoned"
    HELD = "held"


class WorkpieceChanges(TypedDict, total=False):
    id: str
    round: int
    session: Conversation | None
    submission: Submission | None
    evidence: tuple[ValidationResult, ...]
    decisions: tuple[Decision, ...]
    terminal: Terminal | None
    too_easy_baseline: Submission | None
    accepted_with: BandOutcome | None


@dataclass(frozen=True, slots=True)
class Workpiece:
    """A task in progress, started from a proposal or from an existing task in ``submission``.

    A ``Repaired`` workpiece starts at validation with its source task as ``submission``, and review's
    findings open its author sessions. Its origin keeps the task as the source delivered it, after the
    author replaces ``submission``.
    """

    id: str
    origin: Origin
    round: int = 0
    session: Conversation | None = None
    submission: Submission | None = None
    evidence: tuple[ValidationResult, ...] = ()
    decisions: tuple[Decision, ...] = ()
    terminal: Terminal | None = None
    too_easy_baseline: Submission | None = None
    accepted_with: BandOutcome | None = None

    def __post_init__(self) -> None:
        if isinstance(self.origin, Repaired) and self.submission is None:
            raise ValueError(f"Workpiece {self.id} repairs a source task, so it starts with that task as its submission")

    @property
    def difficulty(self) -> Difficulty | None:
        if self.submission is None:
            return None
        digest = self.submission.digest
        return next((item.difficulty for item in reversed(self.evidence) if item.task_digest == digest), None)

    @property
    def modify_rounds(self) -> int:
        """The review modify rounds charged against ``budget.max_modify_rounds``.

        A source task's first modify only opens its first author session, after review measured the task as
        its source wrote it, so it is not charged: a source task gets as many author sessions as a proposal.
        """
        match self.origin:
            case Generated():
                return self.round
            case Repaired():
                return max(self.round - 1, 0)

    def with_(self, **changes: Unpack[WorkpieceChanges]) -> "Workpiece":
        return replace(self, **changes)


    def accepted_submission(self, decision: Accept) -> Submission | None:
        """Return the submission this acceptance would publish."""
        if decision.revert and self.too_easy_baseline is None:
            raise ValueError("Cannot revert hardening without the too-easy baseline")
        return self.too_easy_baseline if decision.revert else self.submission

    def evidence_for(self, submission: Submission) -> ValidationResult | None:
        """Return the latest validation receipt for the supplied submission."""
        submission_digest = submission.digest
        return next((item for item in reversed(self.evidence) if item.task_digest == submission_digest), None)


WORKPIECE = TypeAdapter(Workpiece)
