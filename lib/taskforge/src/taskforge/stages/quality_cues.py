# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Review solver-facing text for paraphrases of evaluation cues."""

import json
from dataclasses import dataclass
from functools import partial
from typing import Literal

from pydantic import TypeAdapter, ValidationError
from taskcompendium.models import TaskSpec

from taskforge.effects.context import Context
from taskforge.effects.issues import ContextExceeded, Hold, Restart, Transient
from taskforge.llm.policy import LLMPolicy, ReasoningEffort
from taskforge.model.llm import FinishReason, Message, Role
from taskforge.model.quality import QualityCheck, QualityFinding, QualityResult, QualityStatus
from taskforge.policy import Policy
from taskforge.resources.inference import InferenceClient, InferenceRequest, complete
from taskforge.stages.quality import checked, visible_text


@dataclass(frozen=True, slots=True)
class CueFinding:
    index: int
    rule: Literal["evaluation_cue", "knowledge_scope"]


CUE_FINDINGS = TypeAdapter(tuple[CueFinding, ...])


async def semantic_cues(ctx: Context, task: TaskSpec, policy: Policy, client: InferenceClient | None) -> QualityResult:
    if client is None:
        return QualityResult(QualityCheck.SEMANTIC_CUES, QualityStatus.UNMEASURED)
    visible = visible_text(task)
    document_only = policy.setting("quality.document_only", bool)
    prompt = policy.prompt("quality.cue_review").render(document_only=str(document_only).lower())
    request = InferenceRequest(
        (
            Message(Role.SYSTEM, prompt),
            Message(
                Role.USER, json.dumps([{"index": index, "content": text} for index, (_, text) in enumerate(visible)])
            ),
        ),
        (),
        LLMPolicy(max_tokens=2048, reasoning_effort=ReasoningEffort.LOW, temperature=0.0, max_continuations=0),
    )
    completion = None
    try:
        async with ctx.scope("quality-judge"):
            ctx.resource(client, client.fingerprint)
            ctx.handle(InferenceRequest, partial(complete, notify=ctx.emit), uses=(client,))
            completion = await ctx.emit(request)
    except* (ContextExceeded, Hold, Restart, Transient):
        pass  # The semantic check has no usable verdict after an unavailable review.
    if completion is None or completion.finish_reason is not FinishReason.STOP:
        return QualityResult(QualityCheck.SEMANTIC_CUES, QualityStatus.UNMEASURED)
    try:
        findings = CUE_FINDINGS.validate_json(completion.content)
    except ValidationError:
        return QualityResult(QualityCheck.SEMANTIC_CUES, QualityStatus.UNMEASURED)
    if any(not 0 <= finding.index < len(visible) for finding in findings):
        return QualityResult(QualityCheck.SEMANTIC_CUES, QualityStatus.UNMEASURED)
    return checked(
        QualityCheck.SEMANTIC_CUES,
        tuple(
            QualityFinding(finding.rule, visible[finding.index][0])
            for finding in dict.fromkeys(findings)
            if not document_only or finding.rule != "knowledge_scope"
        ),
    )
