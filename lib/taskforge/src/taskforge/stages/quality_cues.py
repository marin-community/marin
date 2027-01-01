# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Review solver-facing text for paraphrases of evaluation cues."""

import json
from dataclasses import dataclass
from enum import StrEnum
from functools import partial

from pydantic import TypeAdapter, ValidationError
from taskcompendium.models import TaskSpec

from taskforge.effects.context import Context
from taskforge.effects.issues import ContextExceeded, Hold, Restart, Transient
from taskforge.llm.policy import LLMPolicy, ReasoningEffort
from taskforge.model.llm import FinishReason, Message, Role
from taskforge.model.quality import (
    AUTHORING_SCAFFOLD_RULE,
    QualityCheck,
    QualityFinding,
    QualityProfile,
    QualityResult,
    QualityStatus,
)
from taskforge.policy import Prompt
from taskforge.resources.inference import InferenceClient, InferenceRequest, complete
from taskforge.stages.quality import checked, visible_text


class CueRule(StrEnum):
    EVALUATION_CUE = "evaluation_cue"
    KNOWLEDGE_SCOPE = "knowledge_scope"
    AUTHORING_SCAFFOLD = AUTHORING_SCAFFOLD_RULE
    PAPER_DEPENDENCE = "paper_dependence"
    FORMULA_SUBSTITUTION = "formula_substitution"
    TEXTBOOK_RESULT = "textbook_result"


@dataclass(frozen=True, slots=True)
class CueFinding:
    index: int
    rule: CueRule


CUE_FINDINGS = TypeAdapter(tuple[CueFinding, ...])
QUALITY_JUDGE_SCOPE = "quality-judge"


async def semantic_cues(
    ctx: Context,
    task: TaskSpec,
    prompt: Prompt,
    client: InferenceClient | None,
    *,
    document_only: bool,
    profile: QualityProfile = QualityProfile.DEFAULT,
) -> QualityResult:
    if client is None:
        return unmeasured_cues("no_review_model")
    visible = visible_text(task)
    instructions = prompt.render(document_only=str(document_only).lower(), profile=profile)
    request = InferenceRequest(
        (
            Message(Role.SYSTEM, instructions),
            Message(
                Role.USER, json.dumps([{"index": index, "content": text} for index, (_, text) in enumerate(visible)])
            ),
        ),
        (),
        LLMPolicy(max_tokens=2048, reasoning_effort=ReasoningEffort.LOW, temperature=0.0, max_continuations=0),
    )
    completion = None
    reason = "incomplete_review"
    try:
        async with ctx.scope(QUALITY_JUDGE_SCOPE):
            ctx.resource(client, client.fingerprint)
            ctx.handle(InferenceRequest, partial(complete, notify=ctx.emit), uses=(client,))
            completion = await ctx.emit(request)
    except* ContextExceeded:
        reason = "review_context_limit"
    except* (Hold, Restart, Transient):
        reason = "review_model_unavailable"
    if completion is None or completion.finish_reason is not FinishReason.STOP:
        return unmeasured_cues(reason)
    try:
        findings = CUE_FINDINGS.validate_json(completion.content)
    except ValidationError:
        return unmeasured_cues("invalid_review_json")
    if any(not 0 <= finding.index < len(visible) for finding in findings):
        return unmeasured_cues("invalid_review_location")
    return checked(
        QualityCheck.SEMANTIC_CUES,
        tuple(
            QualityFinding(finding.rule.value, visible[finding.index][0])
            for finding in dict.fromkeys(findings)
            if (not document_only or finding.rule is not CueRule.KNOWLEDGE_SCOPE)
            and (
                profile is QualityProfile.PHYSICS
                or finding.rule not in {CueRule.PAPER_DEPENDENCE, CueRule.FORMULA_SUBSTITUTION}
            )
            and (
                profile in {QualityProfile.CLOSED_FORM, QualityProfile.PROOF}
                or finding.rule is not CueRule.TEXTBOOK_RESULT
            )
        ),
    )


def unmeasured_cues(reason: str) -> QualityResult:
    return QualityResult(QualityCheck.SEMANTIC_CUES, QualityStatus.UNMEASURED, (QualityFinding(reason, "cue review"),))


def split_semantic_checks(result: QualityResult, profile: QualityProfile) -> tuple[QualityResult, ...]:
    """Record formula-only tasks as a signal independent of rejectable cue findings."""
    if profile is not QualityProfile.PHYSICS:
        return (result,)
    if result.status is QualityStatus.UNMEASURED:
        return result, QualityResult(QualityCheck.FORMULA_SUBSTITUTION, QualityStatus.UNMEASURED)
    formula = tuple(finding for finding in result.findings if finding.rule == CueRule.FORMULA_SUBSTITUTION)
    blocking = tuple(finding for finding in result.findings if finding.rule != CueRule.FORMULA_SUBSTITUTION)
    signal = QualityStatus.FLAGGED if formula else QualityStatus.PASS
    return checked(result.check, blocking), QualityResult(QualityCheck.FORMULA_SUBSTITUTION, signal, formula)
