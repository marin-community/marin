# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Content QC and PII findings for one SFT source's sampled conversations.

Two measurements describe a source without ever holding or excluding it:

``SftQcRecord`` is the model review of a fixed SAMPLE panel, stated as the counts,
verdict and per-conversation findings the Atlas QC contract serves: one finding per
non-good reviewed conversation, a conclusive verdict, and the stable id of the pinned
``verifyit`` JudgeSpec the reviewer ran. The rubric covers conversation content only
(coherence, formatting and truncation, refusals and leakage, synthetic slop, turn
structure); this source type has no grader or oracle to check.

``SftPiiScan`` is a deterministic scan of the same panel for emails, phone numbers,
API keys and tokens, private-key headers and SSN-shaped strings. A hit is a recorded
finding, never a block: Atlas invariant is that QC reports a source, it never holds or
excludes one, so no field here feeds an admission decision.

A hit names its kind, the conversation and message index, and how many characters
matched. It never repeats the matched text: a receipt is published, and a published
receipt must not carry the secret it reported.
"""

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from finestore.rl.curation import SourceQualityResult, Verdict
from finestore.sft_sample import SFT_SAMPLE_SEED, SftSampleRecord

SFT_QC_PANEL_SIZE = 100
"""The SAMPLE panel a source with at least this many conversations is reviewed on."""

SFT_QC_MIN_CONCLUSIVE_PERCENT = 95
"""The share of the panel, in whole percent, the reviewer must conclude on."""

SftQcBasis = Literal["sample_floor"]
SFT_QC_BASIS: SftQcBasis = "sample_floor"
"""How an SFT QC record's panel was drawn: the fixed floor over the retained population."""

NON_GOOD_VERDICTS = frozenset({Verdict.SOME_ISSUES, Verdict.BAD})
"""The verdicts that owe a per-conversation finding."""


class SftQcCheck(StrEnum):
    """The content dimensions an SFT review checks; there is no grader or oracle check."""

    COHERENCE = "coherence"
    FORMATTING_TRUNCATION = "formatting_truncation"
    REFUSAL_LEAKAGE = "refusal_leakage"
    SYNTHETIC_SLOP = "synthetic_slop"
    TURN_STRUCTURE = "turn_structure"


SFT_QC_CHECKS = frozenset(SftQcCheck)
"""The complete rubric. A record that claims any other check is not this rubric."""


class SftPiiKind(StrEnum):
    """The kinds of personal data and credential a deterministic scan reports."""

    EMAIL = "email"
    PHONE = "phone"
    API_KEY = "api_key"
    PRIVATE_KEY_HEADER = "private_key_header"
    SSN = "ssn"


_PATTERNS: dict[SftPiiKind, re.Pattern[str]] = {
    SftPiiKind.EMAIL: re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
    # Phone numbers carry separators or a country code; an unformatted digit run is a quantity.
    SftPiiKind.PHONE: re.compile(
        r"(?<![\w.])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w.])"
    ),
    SftPiiKind.API_KEY: re.compile(
        r"(?:\bsk-[A-Za-z0-9_-]{16,}"
        r"|\bgh[pousr]_[A-Za-z0-9]{20,}"
        r"|\bgithub_pat_[A-Za-z0-9_]{20,}"
        r"|\bAKIA[0-9A-Z]{16}\b"
        r"|\bxox[abprs]-[A-Za-z0-9-]{10,}"
        r"|\bAIza[0-9A-Za-z_-]{35}\b"
        r"|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
        r"|\b(?:api[_-]?key|access[_-]?token|secret[_-]?key|auth[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_./+-]{16,})",
        re.IGNORECASE,
    ),
    SftPiiKind.PRIVATE_KEY_HEADER: re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"),
    SftPiiKind.SSN: re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
}


class _QcRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def render_content(content: Any) -> str:
    """One message's content as text: text parts joined, other parts named in place."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        rendered = []
        for part in content:
            if isinstance(part, str):
                rendered.append(part)
            elif isinstance(part, Mapping) and isinstance(part.get("text"), str):
                rendered.append(part["text"])
            else:
                rendered.append(json.dumps(part, ensure_ascii=False, sort_keys=True))
        return "\n".join(rendered)
    if isinstance(content, Mapping) and isinstance(content.get("text"), str):
        return content["text"]
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


@dataclass(frozen=True)
class SftConversation:
    """One retained conversation: its stable id and its canonical messages."""

    conversation_id: str
    messages: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        if not self.conversation_id.strip():
            raise ValueError("A reviewed conversation needs its retained id")

    @property
    def text(self) -> str:
        """The conversation as the reviewer and the scan read it, one message per line.

        A message's content is often a list of content parts (the canonical chat
        record keeps text parts apart from tool calls and images). The reviewer
        reads the text the training data carries, not its JSON container, so text
        parts are joined and non-text parts are named in place.
        """
        lines = []
        for message in self.messages:
            content = message.get("content")
            if content is None:
                continue
            lines.append(f"{message.get('role', 'unknown')}: {render_content(content)}")
        return "\n".join(lines)


def panel_sha256(conversation_ids: Iterable[str]) -> str:
    """The digest naming exactly which conversations a panel reviewed."""
    payload = json.dumps(sorted(conversation_ids), separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class SftQcFinding(_QcRecord):
    """One non-good reviewed conversation, with the reviewer's note."""

    conversation_id: str = Field(min_length=1)
    verdict: Verdict
    note: str = Field(min_length=1)

    @model_validator(mode="after")
    def _non_good_only(self) -> Self:
        if self.verdict not in NON_GOOD_VERDICTS:
            raise ValueError("Only a non-good verdict owes a finding")
        return self


class SftQcRecord(SftSampleRecord):
    """A complete content review of one SFT source's sampled conversations.

    ``basis`` states how the sample was drawn, ``judge_spec_id`` names the pinned
    reviewer, and ``checks`` is the rubric it ran. ``reviewed`` counts conclusive
    verdicts, so ``reviewed + inconclusive_count == sample_size``, and
    ``issue_count`` counts the conclusive non-good ones, one finding each.
    """

    panel_floor: ClassVar[int] = SFT_QC_PANEL_SIZE

    basis: SftQcBasis = SFT_QC_BASIS
    judge_spec_id: str = Field(min_length=1)
    judge_model: str = Field(min_length=1)
    reviewed: int = Field(ge=0)
    inconclusive_count: int = Field(ge=0)
    issue_count: int = Field(ge=0)
    verdict: Verdict
    checks: tuple[SftQcCheck, ...]
    findings: list[SftQcFinding]

    @model_validator(mode="after")
    def _complete_panel(self) -> Self:
        if self.reviewed + self.inconclusive_count != self.sample_size:
            raise ValueError("Reviewed and inconclusive conversations must cover the sample")
        if self.reviewed * 100 < self.sample_size * SFT_QC_MIN_CONCLUSIVE_PERCENT:
            raise ValueError("An SFT QC sample needs a conclusive verdict on at least 95% of its conversations")
        if self.issue_count != len(self.findings):
            raise ValueError("An SFT QC issue count must equal its per-conversation findings")
        if self.issue_count > self.reviewed:
            raise ValueError("SFT QC issues cannot exceed the reviewed conversations")
        if len({finding.conversation_id for finding in self.findings}) != len(self.findings):
            raise ValueError("SFT QC findings repeat a conversation")
        if set(self.checks) != SFT_QC_CHECKS or len(self.checks) != len(SFT_QC_CHECKS):
            raise ValueError("An SFT QC record states the pinned content rubric exactly once")
        if self.verdict is not verdict_for_counts(self.reviewed, self.issue_count):
            raise ValueError("SFT QC verdict must follow from its reviewed issue counts")
        return self


class SftPiiHit(_QcRecord):
    """One conversation message that carried personal data or a credential."""

    kind: SftPiiKind
    conversation_id: str = Field(min_length=1)
    message_index: int = Field(ge=0)
    matches: int = Field(gt=0)
    characters: int = Field(gt=0)


class SftPiiScan(SftSampleRecord):
    """The deterministic PII and credential findings of one sampled panel.

    The scan reports what it found and never decides anything: it holds no verdict
    and no admission field, so a source carrying hits is still published.
    """

    panel_floor: ClassVar[int] = SFT_QC_PANEL_SIZE

    hits: list[SftPiiHit]
    kind_counts: dict[SftPiiKind, int]

    @model_validator(mode="after")
    def _finding_ledger(self) -> Self:
        keys = [(hit.kind, hit.conversation_id, hit.message_index) for hit in self.hits]
        if len(set(keys)) != len(keys):
            raise ValueError("SFT PII hits repeat a kind in one conversation message")
        counted: dict[SftPiiKind, int] = {kind: 0 for kind in SftPiiKind}
        for hit in self.hits:
            counted[hit.kind] += 1
        if dict(self.kind_counts) != {kind: count for kind, count in counted.items() if count}:
            raise ValueError("SFT PII kind counts must count the recorded hits")
        return self


def verdict_for_counts(reviewed: int, issue_count: int) -> Verdict:
    """The conclusive verdict these counts imply, at ``SourceQualityResult``'s boundaries."""
    return SourceQualityResult(reviewed=reviewed, issue_count=issue_count, issues=[], repair_recommendation="").verdict


def scan_pii(conversations: Sequence[SftConversation]) -> list[SftPiiHit]:
    """Report every personal-data and credential pattern in the panel, by location.

    One hit per kind, conversation and message folds repeated matches into their
    count and matched characters, so a receipt names where to look without
    repeating what was found.
    """
    hits: list[SftPiiHit] = []
    for conversation in conversations:
        for index, message in enumerate(conversation.messages):
            content = message.get("content")
            if content is None:
                continue
            text = render_content(content)
            for kind, pattern in _PATTERNS.items():
                matches = pattern.findall(text)
                if not matches:
                    continue
                hits.append(
                    SftPiiHit(
                        kind=kind,
                        conversation_id=conversation.conversation_id,
                        message_index=index,
                        matches=len(matches),
                        characters=sum(len(match) for match in matches),
                    )
                )
    return sorted(hits, key=lambda hit: (hit.conversation_id, hit.message_index, hit.kind))


def pii_scan(
    population_size: int, conversations: Sequence[SftConversation], *, seed: int = SFT_SAMPLE_SEED
) -> SftPiiScan:
    """Scan one sampled panel and record its findings with the sample's own identity."""
    hits = scan_pii(conversations)
    counts: dict[SftPiiKind, int] = {}
    for hit in hits:
        counts[hit.kind] = counts.get(hit.kind, 0) + 1
    return SftPiiScan(
        population_size=population_size,
        sample_size=len(conversations),
        seed=seed,
        sample_sha256=panel_sha256(conversation.conversation_id for conversation in conversations),
        hits=hits,
        kind_counts=counts,
    )
