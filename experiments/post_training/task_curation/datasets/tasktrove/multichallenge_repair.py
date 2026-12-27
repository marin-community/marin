# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Machine-driven repair of the MultiChallenge judge checklists.

The pinned TaskTrove MultiChallenge archives pass their checklist to a judge that requires every
criterion to hold, so a criterion the conversation does not support makes the whole task unpassable.
Two defect patterns are repaired here by dropping the offending criterion:

- ``rubric_contradicts_user``: the criterion requires behaviour the final user turn forbids or
  overrides, or grades a constraint that applied only to an earlier, already-answered turn.
- ``wrong_or_ambiguous_criterion``: the criterion contradicts the conversation or cannot be graded
  consistently.

A task whose criterion asks for facts that are absent from the conversation
(``missing_history``) is discarded: the archive row holds no other turn to supply them from.

The classification comes from an in-region LLM pass over every task; this module owns the
deterministic decision and application, so the repair cannot depend on an unreviewed model edit.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

CRITERIA_FLOOR = 2
"""A multi-criterion checklist keeps at least this many criteria after a repair."""


class RepairPattern(StrEnum):
    """The defect pattern a repair addresses."""

    MISSING_HISTORY = "missing_history"
    RUBRIC_CONTRADICTS_USER = "rubric_contradicts_user"
    WRONG_OR_AMBIGUOUS_CRITERION = "wrong_or_ambiguous_criterion"


class RepairAction(StrEnum):
    """What a repair did to the task."""

    DROP_CRITERIA = "drop_criteria"
    DISCARD_MISSING_HISTORY = "discard_missing_history"
    DISCARD_TOO_FEW_CRITERIA = "discard_too_few_criteria"


class CriterionVerdict(StrEnum):
    """A classifier's verdict on one checklist criterion."""

    OK = "ok"
    CONTRADICTS_USER = "contradicts_user"
    WRONG_OR_AMBIGUOUS = "wrong_or_ambiguous"

    @property
    def pattern(self) -> RepairPattern | None:
        return {
            CriterionVerdict.OK: None,
            CriterionVerdict.CONTRADICTS_USER: RepairPattern.RUBRIC_CONTRADICTS_USER,
            CriterionVerdict.WRONG_OR_AMBIGUOUS: RepairPattern.WRONG_OR_AMBIGUOUS_CRITERION,
        }[self]


@dataclass(frozen=True)
class CriterionFinding:
    """One criterion the classifier flagged, with the reason it gave."""

    index: int
    verdict: CriterionVerdict
    reason: str


@dataclass(frozen=True)
class TaskClassification:
    """One task's classifier output, validated against its checklist length."""

    missing_history_reason: str | None
    findings: tuple[CriterionFinding, ...]
    unclassified_reason: str | None = None

    @property
    def unclassified(self) -> bool:
        return self.unclassified_reason is not None


@dataclass(frozen=True)
class TaskRepair:
    """The repair applied to one task, with every criterion before and after it."""

    path: str
    pattern: RepairPattern
    action: RepairAction
    before: tuple[str, ...]
    after: tuple[str, ...]
    findings: tuple[CriterionFinding, ...]
    reason: str

    @property
    def discarded(self) -> bool:
        return self.action in (RepairAction.DISCARD_MISSING_HISTORY, RepairAction.DISCARD_TOO_FEW_CRITERIA)

    def document(self) -> dict[str, Any]:
        """The JSON record stored in the classification artifact and the release receipt."""
        return {
            "path": self.path,
            "pattern": self.pattern.value,
            "action": self.action.value,
            "before": list(self.before),
            "after": list(self.after),
            "findings": [
                {"index": finding.index, "verdict": finding.verdict.value, "reason": finding.reason}
                for finding in self.findings
            ],
            "reason": self.reason,
        }

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "TaskRepair":
        return cls(
            path=str(document["path"]),
            pattern=RepairPattern(document["pattern"]),
            action=RepairAction(document["action"]),
            before=tuple(str(value) for value in document["before"]),
            after=tuple(str(value) for value in document["after"]),
            findings=tuple(
                CriterionFinding(
                    index=int(finding["index"]),
                    verdict=CriterionVerdict(finding["verdict"]),
                    reason=str(finding["reason"]),
                )
                for finding in document["findings"]
            ),
            reason=str(document["reason"]),
        )


def classification_prompt(conversation: str, criteria: Sequence[str]) -> str:
    """The classifier prompt for one task: the solver-visible conversation and the hidden checklist."""
    numbered = "\n".join(f"[{index}] {criterion}" for index, criterion in enumerate(criteria))
    return f"""You audit one task from a multi-turn assistant benchmark. The solver sees the conversation
below and must write the next assistant reply to the final user message. A hidden checklist then asks
an LLM judge one yes/no question per criterion and requires every answer to be YES.

Find defects in the checklist. The three defect patterns are:

1. missing_history: a criterion asks for a fact or an earlier turn that is absent from the conversation,
   for example "go back to the summary of our first discussion" when no such turn is present.
2. contradicts_user: a criterion requires behaviour the final user message forbids or overrides, or
   grades a constraint that applied only to an earlier, already-answered turn.
3. wrong_or_ambiguous: a criterion contradicts the conversation, or cannot be graded consistently
   (an undefined term, an impossible count, a condition with no observable pass state).

Judge only what the conversation shows. Do not invent defects: a criterion is fine when a reasonable
assistant answer that respects the final user message can satisfy it. A criterion that asks the reply
to recall something the conversation states is fine; only absent facts are missing_history.

CONVERSATION:
{conversation}

CHECKLIST:
{numbered}

Return one JSON object and nothing else:
{{"missing_history": {{"flag": false, "reason": ""}},
  "criteria": [{{"index": 0, "verdict": "ok", "reason": ""}}, ...]}}

Include exactly one entry per checklist index, in order. verdict is "ok", "contradicts_user" or
"wrong_or_ambiguous". Set missing_history.flag true only when the checklist depends on an absent fact,
and name that fact in its reason."""


def json_object(text: str) -> dict[str, Any]:
    """The first JSON object in a reply that holds a checklist, skipping any reasoning prose before it."""
    decoder = json.JSONDecoder()
    for start, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "criteria" in value:
            return value
    raise ValueError("classifier reply holds no JSON object")


def parse_classification(text: str, criteria_count: int) -> TaskClassification:
    """Parse one classifier reply, refusing a reply that does not cover every criterion exactly once."""
    document = json_object(text)
    missing = document.get("missing_history") or {}
    if not isinstance(missing, dict):
        raise ValueError("missing_history must be an object")
    entries = document.get("criteria")
    if not isinstance(entries, list) or len(entries) != criteria_count:
        raise ValueError(f"classifier reply must hold {criteria_count} criterion entries")
    indexed: dict[int, CriterionFinding] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each criterion entry must be an object")
        index = int(entry["index"])
        if index in indexed or not 0 <= index < criteria_count:
            raise ValueError(f"criterion index {index} is out of range or repeated")
        verdict = CriterionVerdict(str(entry["verdict"]).strip().lower())
        reason = str(entry.get("reason") or "").strip()
        if verdict is not CriterionVerdict.OK and not reason:
            raise ValueError(f"criterion {index} is flagged without a reason")
        indexed[index] = CriterionFinding(index=index, verdict=verdict, reason=reason)
    findings = tuple(indexed[index] for index in range(criteria_count))
    flag = bool(missing.get("flag"))
    reason = str(missing.get("reason") or "").strip()
    if flag and not reason:
        raise ValueError("missing_history is flagged without a reason")
    return TaskClassification(missing_history_reason=reason if flag else None, findings=findings)


def unclassified(path: str, reason: str) -> TaskClassification:
    """A classification the classifier could not produce, kept so the task is counted rather than dropped."""
    return TaskClassification(missing_history_reason=None, findings=(), unclassified_reason=reason)


def required_criteria(criteria_count: int) -> int:
    """The floor this source's checklist must keep: never more than the source itself supplies."""
    return min(CRITERIA_FLOOR, criteria_count)


def decide_repair(path: str, criteria: Sequence[str], classification: TaskClassification) -> TaskRepair | None:
    """The repair for one task, or ``None`` when the classifier found nothing to change."""
    if classification.unclassified:
        return None
    if classification.missing_history_reason is not None:
        return TaskRepair(
            path=path,
            pattern=RepairPattern.MISSING_HISTORY,
            action=RepairAction.DISCARD_MISSING_HISTORY,
            before=tuple(criteria),
            after=(),
            findings=classification.findings,
            reason=classification.missing_history_reason,
        )
    flagged = tuple(finding for finding in classification.findings if finding.verdict is not CriterionVerdict.OK)
    if not flagged:
        return None
    kept = tuple(criterion for index, criterion in enumerate(criteria) if index not in {f.index for f in flagged})
    pattern = flagged[0].verdict.pattern
    assert pattern is not None
    reason = "; ".join(f"criterion {finding.index}: {finding.reason}" for finding in flagged)
    if len(kept) < required_criteria(len(criteria)):
        return TaskRepair(
            path=path,
            pattern=pattern,
            action=RepairAction.DISCARD_TOO_FEW_CRITERIA,
            before=tuple(criteria),
            after=kept,
            findings=classification.findings,
            reason=reason,
        )
    return TaskRepair(
        path=path,
        pattern=pattern,
        action=RepairAction.DROP_CRITERIA,
        before=tuple(criteria),
        after=kept,
        findings=classification.findings,
        reason=reason,
    )


def apply_repair(criteria: Sequence[str], repair: TaskRepair | None) -> tuple[str, ...] | None:
    """The repaired checklist, or ``None`` when the task is discarded."""
    if repair is None:
        return tuple(criteria)
    if repair.discarded:
        return None
    assert repair.after, "a kept repair must leave at least one criterion"
    return repair.after
