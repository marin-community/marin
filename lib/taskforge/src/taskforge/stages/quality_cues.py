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
from taskforge.model.quality import QualityCheck, QualityFinding, QualityResult, QualityStatus
from taskforge.policy import Prompt
from taskforge.resources.inference import InferenceClient, InferenceRequest, complete
from taskforge.stages.quality import checked, visible_text


class CueRule(StrEnum):
    EVALUATION_CUE = "evaluation_cue"
    KNOWLEDGE_SCOPE = "knowledge_scope"


@dataclass(frozen=True, slots=True)
class CueFinding:
    index: int
    rule: CueRule


CUE_FINDINGS = TypeAdapter(tuple[CueFinding, ...])
QUALITY_JUDGE_SCOPE = "quality-judge"


async def semantic_cues(
    ctx: Context, task: TaskSpec, prompt: Prompt, client: InferenceClient | None, *, document_only: bool
) -> QualityResult:
    if client is None:
        return unmeasured_cues("no_review_model")
    visible = visible_text(task)
    instructions = prompt.render(document_only=str(document_only).lower())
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
            if not document_only or finding.rule is not CueRule.KNOWLEDGE_SCOPE
        ),
    )


def unmeasured_cues(reason: str) -> QualityResult:
    return QualityResult(QualityCheck.SEMANTIC_CUES, QualityStatus.UNMEASURED, (QualityFinding(reason, "cue review"),))
