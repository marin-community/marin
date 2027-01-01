# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Review solver-facing text for paraphrases of evaluation cues."""

import json
from dataclasses import dataclass
from enum import StrEnum
from functools import partial

from pydantic import TypeAdapter, ValidationError
from taskcompendium.models import TaskSpec, judge_spec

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
from taskforge.stages.quality import canonical_reply, checked, visible_text


class CueRule(StrEnum):
    EVALUATION_CUE = "evaluation_cue"
    KNOWLEDGE_SCOPE = "knowledge_scope"
    AUTHORING_SCAFFOLD = AUTHORING_SCAFFOLD_RULE
    PAPER_DEPENDENCE = "paper_dependence"
    FORMULA_SUBSTITUTION = "formula_substitution"
    TEXTBOOK_RESULT = "textbook_result"
    FAMILY_FIT = "family_fit"
    FAMILY_MISFIT = "family_misfit"
    AMBIGUOUS_FACT = "ambiguous_fact"
    CRITERION_REQUESTED = "criterion_requested"
    CRITERION_OUTSIDE_PROMPT = "criterion_outside_prompt"


@dataclass(frozen=True, slots=True)
class CueFinding:
    index: int
    rule: CueRule


CUE_FINDINGS = TypeAdapter(tuple[CueFinding, ...])
QUALITY_JUDGE_SCOPE = "quality-judge"
FAMILY_FIT_PROFILES = frozenset({QualityProfile.SHORT_ANSWER, QualityProfile.IFBENCH, QualityProfile.MULTICHALLENGE})
CHECKLIST_PROFILES = frozenset(
    {
        QualityProfile.RESEARCH_CHECKLIST,
        QualityProfile.MULTICHALLENGE,
        QualityProfile.FACTS_GROUNDING,
    }
)
FIT_RULES = frozenset({CueRule.FAMILY_FIT, CueRule.FAMILY_MISFIT, CueRule.AMBIGUOUS_FACT})
CHECKLIST_RULES = frozenset({CueRule.CRITERION_REQUESTED, CueRule.CRITERION_OUTSIDE_PROMPT})


async def semantic_cues(
    ctx: Context,
    task: TaskSpec,
    prompt: Prompt,
    client: InferenceClient | None,
    *,
    document_only: bool,
    profile: QualityProfile = QualityProfile.DEFAULT,
    baseline: TaskSpec | None = None,
    alternate_replies: tuple[str, ...] = (),
) -> QualityResult:
    check_checklist = profile in CHECKLIST_PROFILES
    check_fit = profile in FAMILY_FIT_PROFILES
    required = check_checklist or check_fit
    if client is None:
        return unmeasured_cues("no_review_model", required=required)
    visible = visible_text(task)
    judge = judge_spec(task.grader) if check_checklist else None
    criteria = (
        tuple((f"grader.parameters.criteria[{index}]", criterion) for index, criterion in enumerate(judge.criteria))
        if judge is not None
        else ()
    )
    if check_checklist and not criteria:
        return unmeasured_cues("missing_checklist_criteria", required=True)
    passages = (*visible, *criteria)
    fit_index = len(passages) if check_fit else None
    indexed = [
        {"index": index, "content" if index < len(visible) else "private_criterion": text}
        for index, (_, text) in enumerate(passages)
    ]
    if fit_index is not None:
        indexed.append(
            {
                "index": fit_index,
                "family_fit": profile.value,
                "private_reference": canonical_reply(task),
                "alternate_replies": alternate_replies,
                "previous_visible_request": [text for _, text in visible_text(baseline)] if baseline is not None else [],
            }
        )
    instructions = prompt.render(document_only=str(document_only).lower(), profile=profile)
    payload = Message(Role.USER, json.dumps(indexed))
    reason = "incomplete_review"
    for attempt in range(2 if required else 1):
        request = InferenceRequest(
            (Message(Role.SYSTEM, instructions), payload),
            (),
            LLMPolicy(
                max_tokens=4096 if attempt else 2048,
                reasoning_effort=ReasoningEffort.LOW,
                temperature=0.0,
                top_p=1.0,
                max_continuations=0,
            ),
        )
        completion = None
        try:
            async with ctx.scope(QUALITY_JUDGE_SCOPE):
                ctx.resource(client, client.fingerprint)
                ctx.handle(InferenceRequest, partial(complete, notify=ctx.emit), uses=(client,))
                completion = await ctx.emit(request)
        except* ContextExceeded:
            reason = "review_context_limit"
        except* (Hold, Restart, Transient):
            reason = "review_model_unavailable"
        if completion is None:
            return unmeasured_cues(reason, required=required)
        if completion.finish_reason is not FinishReason.STOP:
            reason = "incomplete_review"
        else:
            try:
                findings = CUE_FINDINGS.validate_json(completion.content)
            except ValidationError:
                reason = "invalid_review_json"
            else:
                problem = cue_response_problem(findings, len(visible), len(passages), fit_index=fit_index)
                if problem is None:
                    break
                reason = problem
        instructions += (
            f"\n\nThe previous review could not be used ({reason}). Review the same question again. "
            "Return only a JSON array, without code fences or prose. "
            "Include exactly one checklist verdict at each of these indices: "
            f"{list(range(len(visible), len(passages)))}."
        )
        if fit_index is not None:
            instructions += f" Include exactly one family-fit verdict at index {fit_index}."
    else:
        return unmeasured_cues(reason, required=required)
    return checked(
        QualityCheck.SEMANTIC_CUES,
        tuple(
            QualityFinding(
                finding.rule.value, "family fit" if finding.index == fit_index else passages[finding.index][0]
            )
            for finding in dict.fromkeys(findings)
            if finding.rule not in {CueRule.CRITERION_REQUESTED, CueRule.FAMILY_FIT}
            and (not document_only or finding.rule is not CueRule.KNOWLEDGE_SCOPE)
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


def cue_response_problem(
    findings: tuple[CueFinding, ...], visible: int, total: int, *, fit_index: int | None = None
) -> str | None:
    fit = [finding for finding in findings if finding.rule in FIT_RULES]
    if fit_index is not None and (len(fit) != 1 or fit[0].index != fit_index):
        return "incomplete_family_fit_review"
    if fit_index is None and fit:
        return "invalid_review_location"
    if any(
        not 0 <= finding.index < total or (finding.rule in CHECKLIST_RULES) != (finding.index >= visible)
        for finding in findings
        if finding.rule not in FIT_RULES
    ):
        return "invalid_review_location"
    reviewed = sorted(finding.index for finding in findings if finding.rule in CHECKLIST_RULES)
    if reviewed != list(range(visible, total)):
        return "incomplete_checklist_review"
    return None


def unmeasured_cues(reason: str, *, required: bool = False) -> QualityResult:
    status = QualityStatus.FAIL if required else QualityStatus.UNMEASURED
    return QualityResult(QualityCheck.SEMANTIC_CUES, status, (QualityFinding(reason, "cue review"),))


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
