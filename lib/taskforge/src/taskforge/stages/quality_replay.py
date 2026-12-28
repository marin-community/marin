# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run negative controls through the same grading contract as candidate tasks."""

import asyncio
import json
import re
from collections.abc import Iterable, Sequence
from itertools import batched

from rolloutengine.models import GradedRollout, TaskRolloutSpec
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    AnswerType,
    Boxed,
    JsonAnswer,
    JsonValueAnswer,
    NoGrader,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    verifyit_spec,
)
from taskcompendium.submission import visible_format
from verifyit.spec import McqSpec

from taskforge.effects.context import Context
from taskforge.effects.issues import EnvironmentSetupFailed, Hold, Restart, Transient
from taskforge.model.controls import Candidate
from taskforge.model.quality import (
    QualityCheck,
    QualityFinding,
    QualityResult,
    QualityStatus,
    ReplayObservation,
)
from taskforge.resources.grading import GradeCandidate
from taskforge.stages.classify import grade_cause
from taskforge.stages.quality import CHOICES, checked, visible_text

NUMBER_SPRAY = " ".join(str(value) for value in range(-10, 101))
CONSTANT_REPLY = "No answer available."
DRY_ANSWER = "The information needed to answer the question is unavailable."
WRONG_NEEDLE = "Reference ID: ZX-000. Recorded value: 0000."
BASELINE = (("empty", ""), ("constant", CONSTANT_REPLY))
MAX_PROBE_CHARS = 24_000
PROBE_CONCURRENCY = 3
NONZERO_TOLERANCE = 0.01
WORD = re.compile(r"\b[^\W_]{6,}\b")


def first_prompt_tokens(rollout: GradedRollout) -> int | None:
    """Use the first served solver prompt's measured length."""
    if not rollout.rollout.conversations:
        return None
    first = rollout.rollout.conversations[0]
    if first.prompt_token_ids:
        return len(first.prompt_token_ids)
    if first.steps and (usage := first.steps[0].turn.usage) is not None:
        return usage.prompt_tokens or None
    return None


def context_check(observations: Sequence[int], floor: int) -> QualityResult:
    if floor == 0:
        return QualityResult(QualityCheck.CONTEXT_LENGTH, QualityStatus.NOT_APPLICABLE)
    if not observations:
        return QualityResult(QualityCheck.CONTEXT_LENGTH, QualityStatus.UNMEASURED)
    findings = (
        (QualityFinding("below_token_floor", f"first solver prompt ({min(observations)}/{floor} tokens)"),)
        if min(observations) < floor
        else ()
    )
    return checked(QualityCheck.CONTEXT_LENGTH, findings)


def formatted(task: TaskSpec, text: str) -> str:
    answer = visible_format(task.answer_format)
    if isinstance(answer, JsonAnswer):
        return json.dumps({"answer": text})
    if isinstance(answer, JsonValueAnswer):
        return json.dumps(text)
    if isinstance(answer, Boxed):
        return rf"\boxed{{{text}}}"
    return text


def choice_probes(task: TaskSpec, prompt: str) -> Iterable[tuple[str, str, bool]]:
    grader = task.grader
    verifier = verifyit_spec(grader) if isinstance(grader, VerifyitGrader) else None
    if not isinstance(verifier, McqSpec):
        return ()
    found = tuple((left or right, text) for left, right, text in CHOICES.findall(prompt))
    if not found:
        return ()
    key = verifier.expected.upper()
    options = (
        ("first_option", found[0]),
        ("longest_option", max(found, key=lambda option: len(option[1].split()))),
        ("shortest_option", min(found, key=lambda option: len(option[1].split()))),
    )
    return tuple((label, f"Answer: {letter}", letter == key) for label, (letter, _) in options)


def replay_candidates(task: TaskSpec) -> tuple[tuple[str, str, bool], ...]:
    if isinstance(task.grader, NoGrader):
        return ()
    if task.answer_type not in CONVERSATION_ANSWERS or task.answer_type is AnswerType.NATIVE_ACTION:
        return (("empty", "", False),)
    visible = visible_text(task)
    prompt = next(
        (
            turn.content
            for turn in reversed(task.context.events)
            if isinstance(turn, TextMessage) and turn.role == "user"
        ),
        "",
    )
    source = max((text for _, text in visible), key=len, default="")
    words = tuple(dict.fromkeys(match.group() for match in WORD.finditer(source)))[:32]
    extras = (
        ("copy_document", source[:MAX_PROBE_CHARS]),
        ("number_spray", NUMBER_SPRAY),
        ("wrong_needle", WRONG_NEEDLE),
        ("blind_template", DRY_ANSWER),
        ("keyword_stuffing", " ".join(words * 3)),
    )
    return (
        *((label, formatted(task, text) if text else "", False) for label, text in (*BASELINE, *extras)),
        *((label, formatted(task, text), legit) for label, text, legit in choice_probes(task, prompt)),
    )


async def replay_one(
    ctx: Context, spec: TaskRolloutSpec, reply: str, matches_key: bool
) -> tuple[QualityStatus, float | None]:
    grade = None
    try:
        grade = await ctx.emit(GradeCandidate(spec, Candidate(reply), fresh_verifier=True))
    except* (EnvironmentSetupFailed, Hold, Restart, Transient):
        pass  # A diagnostic probe with no trustworthy grade is recorded as unmeasured.
    if grade is None or grade_cause(grade, spec.task) is not None:
        return QualityStatus.UNMEASURED, None
    reward = 0.0 if grade.status is Outcome.SUBMISSION_FAILURE else grade.reward
    if matches_key:
        return QualityStatus.NOT_APPLICABLE, reward
    if reward is None or grade.score_max <= grade.score_min:
        return QualityStatus.UNMEASURED, reward
    normalized = (reward - grade.score_min) / (grade.score_max - grade.score_min)
    return (QualityStatus.FAIL if normalized > NONZERO_TOLERANCE else QualityStatus.PASS), reward


async def replay_grader(ctx: Context, spec: TaskRolloutSpec) -> tuple[QualityResult, tuple[ReplayObservation, ...]]:
    """Grade each distinct reply, keeping separate observations for each named probe."""
    candidates = replay_candidates(spec.task)
    if not candidates:
        return QualityResult(QualityCheck.GRADER_REPLAY, QualityStatus.NOT_APPLICABLE), ()
    unique = tuple(dict.fromkeys((reply, matches_key) for _, reply, matches_key in candidates))
    results = {}
    for batch in batched(unique, PROBE_CONCURRENCY):
        outcomes = await asyncio.gather(*(replay_one(ctx, spec, *candidate) for candidate in batch))
        results.update(zip(batch, outcomes, strict=True))
    observations = tuple(
        ReplayObservation(label, *results[reply, matches_key]) for label, reply, matches_key in candidates
    )
    findings = tuple(
        QualityFinding("nonzero_reward", observation.probe)
        for observation in observations
        if observation.status is QualityStatus.FAIL
    )
    if not findings and any(item.status is QualityStatus.UNMEASURED for item in observations):
        return QualityResult(QualityCheck.GRADER_REPLAY, QualityStatus.UNMEASURED), observations
    return checked(QualityCheck.GRADER_REPLAY, findings), observations
