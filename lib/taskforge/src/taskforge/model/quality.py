# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Diagnostic checks tied to one validation result's submission digest."""

from dataclasses import dataclass
from enum import StrEnum

AUTHORING_SCAFFOLD_RULE = "authoring_scaffold"


class QualityProfile(StrEnum):
    DEFAULT = "default"
    CLOSED_FORM = "closed_form"
    PROOF = "proof"
    SHORT_ANSWER = "short_answer"
    SCIENCE_SCALAR = "science_scalar"
    IFBENCH = "ifbench"
    RESEARCH_CHECKLIST = "research_checklist"
    PHYSICS = "physics"
    WORKSPACE_STATE = "workspace_state"
    MULTICHALLENGE = "multichallenge"
    FACTS_GROUNDING = "facts_grounding"
    MRCR = "mrcr"
    LIVECODEBENCH = "livecodebench"
    LONGBENCH = "longbench"


class QualityCheck(StrEnum):
    EVAL_AWARENESS = "eval_awareness"
    KNOWLEDGE_SCOPE = "knowledge_scope"
    VISIBLE_LEAK = "visible_leak"
    MULTIPLE_CHOICE = "multiple_choice"
    ORACLE = "oracle"
    OUTPUT_PATH = "output_path"
    RESOURCES = "resources"
    GRADER_REPLAY = "grader_replay"
    GRADER_CONTRACT = "grader_contract"
    FORMULA_SUBSTITUTION = "formula_substitution"
    SEMANTIC_CUES = "semantic_cues"
    CONTEXT_LENGTH = "context_length"


class QualityStatus(StrEnum):
    PASS = "pass"
    FLAGGED = "flagged"
    FAIL = "fail"
    UNMEASURED = "unmeasured"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True, slots=True)
class QualityFinding:
    rule: str
    location: str


@dataclass(frozen=True, slots=True)
class QualityResult:
    check: QualityCheck
    status: QualityStatus
    findings: tuple[QualityFinding, ...] = ()


@dataclass(frozen=True, slots=True)
class ChoiceObservation:
    """Location and shape of the correct option among visible choices."""

    key_index: int
    word_counts: tuple[int, ...]
    numeric_key_rank: int | None


@dataclass(frozen=True, slots=True)
class ReplayObservation:
    probe: str
    status: QualityStatus
    reward: float | None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class TaskQuality:
    checks: tuple[QualityResult, ...]
    choice: ChoiceObservation | None = None
    replay: tuple[ReplayObservation, ...] = ()
    profile: QualityProfile = QualityProfile.DEFAULT
