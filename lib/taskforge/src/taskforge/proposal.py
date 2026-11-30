# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed task proposal JSON with a Markdown body and structural validation.

Canonical rendering sorts keys and normalizes body whitespace so formatting
changes do not alter a proposal's content digest.
"""

import json
import re
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated

from pydantic import ConfigDict, Field, StringConstraints, TypeAdapter, model_validator, with_config
from verifyit.json_objects import unique_object

from taskforge.content_hash import digest, pretty_json

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

CODE_FENCES = ("```", "~~~")
FENCE_INDENT = " \t"

REQUIRED_HEADINGS = (
    "Task",
    "Realism and workflow",
    "Research plan",
    "Build plan",
    "Grader design and controls",
    "Risks and null conditions",
)

RESEARCH_CITATION = re.compile(r"research\[(\d+)\]")

COMPOSITE_MIN_PARTS = 2
COMPOSITE_WEIGHT_TOLERANCE = 1e-6


class SourceKind(StrEnum):
    CAPABILITY = "capability"
    REPO = "repo"


class Environment(StrEnum):
    """Execution environment for the solver: prompt only, ShellSim, or container."""

    REASONING = "reasoning"
    SHELLSIM = "shellsim"
    CONTAINER = "container"


class Verification(StrEnum):
    """How the private evaluator grades a solver response."""

    ANSWER_IN_BOX = "answer_in_box"
    DECISION_MODEL = "decision_model"
    CODE = "code"
    LLM_AS_JUDGE = "llm_as_judge"
    COMPOSITE = "composite"


class Grounding(StrEnum):
    """Whether the proposal's factual claims were checked against a real source."""

    UNVERIFIED = "unverified"
    GROUNDED = "grounded"


class ResearchKind(StrEnum):
    WEB = "web"
    GITHUB = "github"


class ResearchNeed(StrEnum):
    """Whether the build depends on external facts or artifacts."""

    NEEDED = "needed"
    NOT_NEEDED = "not_needed"


class ProposalFormatError(ValueError):
    """Raised when a proposal document violates format or semantic rules."""


@with_config(ConfigDict(extra="forbid"))
@dataclass(frozen=True, slots=True)
class SourceRef:
    """Origin of a proposal: a catalog capability id or repository, plus content hash."""

    kind: SourceKind
    ref: Text
    hash: Text


@with_config(ConfigDict(extra="forbid"))
@dataclass(frozen=True, slots=True)
class ResearchItem:
    kind: ResearchKind
    purpose: Text


@with_config(ConfigDict(extra="forbid"))
@dataclass(frozen=True, slots=True)
class BuildItem:
    """One named build artifact and a one-line description."""

    name: Text
    description: Text


@with_config(ConfigDict(extra="forbid"))
@dataclass(frozen=True, slots=True)
class CompositePart:
    """One weighted grader kind within a composite verification."""

    kind: Verification
    weight: Annotated[float, Field(strict=True, gt=0, le=1)]


@with_config(ConfigDict(extra="forbid"))
@dataclass(frozen=True, slots=True)
class ProposalHeader:
    id: Text
    source: SourceRef
    environment: Environment
    verification: Verification
    composite: tuple[CompositePart, ...]
    grounding: Grounding
    research_need: ResearchNeed
    research_reason: Text
    research: tuple[ResearchItem, ...]
    build: tuple[BuildItem, ...]
    resources: tuple[Text, ...]
    null_reason: Text | None

    @model_validator(mode="before")
    @classmethod
    def _strip_legacy_solver_machine(cls, value: object) -> object:
        """Drop legacy ``solver_machine`` field present in older input catalogs."""
        return {k: v for k, v in value.items() if k != "solver_machine"} if isinstance(value, dict) else value


@with_config(ConfigDict(extra="forbid"))
@dataclass(frozen=True, slots=True)
class TaskProposal:
    header: ProposalHeader
    body: str

    @property
    def digest(self) -> str:
        return digest(replace(self, body=_canonical_body(self.body)))


def render(proposal: TaskProposal) -> str:
    """Return canonical JSON for ``proposal``."""
    return pretty_json(replace(proposal, body=_canonical_body(proposal.body))) + "\n"


def _canonical_body(body: str) -> str:
    lines = [line.rstrip() for line in body.replace("\r\n", "\n").strip().split("\n")]
    return "\n".join(lines) + "\n"


def parse(text: str) -> TaskProposal:
    """Parse and validate a proposal document, raising ``ProposalFormatError`` on defects."""
    try:
        proposal = TASK_PROPOSAL.validate_python(json.loads(text, object_pairs_hook=unique_object))
    except ValueError as error:
        raise ProposalFormatError(str(error)) from error
    header = proposal.header
    body = proposal.body
    check_composite(header)
    _check_build(header)
    if header.null_reason is None:
        _check_headings(body)
    elif not body.strip():
        raise ProposalFormatError("body: a null proposal still needs a body explaining the null reason")
    _check_research(header, body)
    return TaskProposal(header=header, body=_canonical_body(body))


def _heading_lines(lines: list[str]) -> list[tuple[int, str]]:
    """Index and text of each level-two heading in ``lines``, ignoring fenced code blocks."""
    headings: list[tuple[int, str]] = []
    fence: str | None = None
    for index, line in enumerate(lines):
        marker = line.lstrip(FENCE_INDENT)[:3]
        if fence is None and marker in CODE_FENCES:
            fence = marker
        elif fence is not None and marker == fence:
            fence = None
        elif fence is None and line.startswith("## "):
            headings.append((index, line[3:].strip()))
    return headings


def _headings(body: str) -> list[str]:
    return [heading for _, heading in _heading_lines(body.split("\n"))]


def _check_headings(body: str) -> None:
    found = _headings(body)
    required = [h for h in found if h in REQUIRED_HEADINGS]
    missing = [h for h in REQUIRED_HEADINGS if h not in found]
    if missing:
        raise ProposalFormatError(f"body: missing required heading(s) {['## ' + h for h in missing]}")
    if required != list(REQUIRED_HEADINGS):
        raise ProposalFormatError(
            f"body: required headings must appear once each in the order {list(REQUIRED_HEADINGS)}; found {required}"
        )


def check_composite(header: ProposalHeader) -> None:
    """Validate composite verification parts and weight sum."""
    parts = header.composite
    if any(part.kind is Verification.COMPOSITE for part in parts):
        raise ProposalFormatError("composite: a part may be any kind but composite")
    if header.verification is not Verification.COMPOSITE:
        if parts:
            raise ProposalFormatError(f"composite: verification is {header.verification}, so composite must be []")
        return
    if not parts and header.null_reason is not None:
        return
    if len(parts) < COMPOSITE_MIN_PARTS:
        raise ProposalFormatError(f"composite: a composite verification lists at least {COMPOSITE_MIN_PARTS} parts")
    total = sum(part.weight for part in parts)
    if abs(total - 1) > COMPOSITE_WEIGHT_TOLERANCE:
        raise ProposalFormatError(f"composite: the parts' weights sum to {total}, not 1")


def _check_research(header: ProposalHeader, body: str) -> None:
    """Check that research declarations agree with citations in a non-null body."""
    count = len(header.research)
    if header.research_need is ResearchNeed.NEEDED and not count:
        raise ProposalFormatError("research: research_need is needed but research is empty")
    if header.research_need is ResearchNeed.NOT_NEEDED and count:
        raise ProposalFormatError(f"research: research_need is not_needed but research lists {count} items")
    if header.null_reason is not None:
        return
    cited = {int(index) for index in RESEARCH_CITATION.findall(body)}
    for index in sorted(cited):
        if index >= count:
            raise ProposalFormatError(f"body: cites research[{index}] but research has {count} items")
    for index in range(count):
        if index not in cited:
            raise ProposalFormatError(f"body: research[{index}] is never cited as research[{index}]")


def _check_build(header: ProposalHeader) -> None:
    names = [item.name for item in header.build]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ProposalFormatError(f"build: names repeat: {repeated}")
    escaping = [r for r in header.resources if PurePosixPath(r).is_absolute() or ".." in PurePosixPath(r).parts]
    if escaping:
        raise ProposalFormatError(f"resources: must be relative paths inside the build root: {escaping}")


TASK_PROPOSAL = TypeAdapter(TaskProposal)
