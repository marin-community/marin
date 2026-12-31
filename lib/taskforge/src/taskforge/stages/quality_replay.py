# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay grading regressions through the same contract as candidate tasks."""

import asyncio
import json
import re
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import batched
from types import MappingProxyType

from rolloutengine.models import TaskRolloutSpec
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    ANSWER_FIELD,
    CONVERSATION_ANSWERS,
    AnswerType,
    Boxed,
    JsonAnswer,
    JsonValueAnswer,
    NoGrader,
    PlainText,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    verifyit_spec,
)
from taskcompendium.runtime.resources import resource_bytes
from taskcompendium.submission import visible_format
from verifyit.modes.extract import extract_boxed, final_math_claim, last_line, strip_math_delimiters
from verifyit.modes.ifeval import EXACT_WORD_COUNT
from verifyit.modes.ifeval import words as ifeval_words
from verifyit.numeric import NUMERIC_TOKEN
from verifyit.spec import IfevalSpec, JudgeSpec, MathSpec, StdioSpec

from taskforge.effects.context import Context
from taskforge.effects.issues import EnvironmentSetupFailed, Hold, Restart, Transient
from taskforge.model.controls import Candidate
from taskforge.model.quality import (
    QualityCheck,
    QualityFinding,
    QualityProfile,
    QualityResult,
    QualityStatus,
    ReplayObservation,
)
from taskforge.resources.grading import GradeCandidate
from taskforge.stages.classify import grade_cause
from taskforge.stages.numeric_fields import rounded_numeric_reply
from taskforge.stages.quality import (
    CANONICAL_REPLY,
    FIELD_LINE,
    JSON_CODE_FENCE,
    MIN_FIELD_WORDS,
    canonical_reply,
    checked,
    read_choices,
    reply_fields,
    visible_text,
    words,
)
from taskforge.stages.quality_contract import (
    BINARY_JUDGE_REQUIREMENTS,
    BROKEN_CONSTRAINT_FILE,
    RESEARCH_PROMPT_ONLY_FILE,
    uses_script,
)
from taskforge.stages.recall import recall_reference
from taskforge.stages.stdio_samples import SAMPLE_REPLAY, sample_replay_task

NUMBER_SPRAY = " ".join(str(value) for value in range(-10, 101))
CONSTANT_REPLY = "No answer available."
DRY_ANSWER = "The information needed to answer the question is unavailable."
WRONG_NEEDLE = "Reference ID: ZX-000. Recorded value: 0000."
EMPTY_PROBE = "empty"
BASELINE = ((EMPTY_PROBE, ""), ("constant", CONSTANT_REPLY))
MAX_PROBE_CHARS = 24_000
PROBE_CONCURRENCY = 3
NONZERO_TOLERANCE = 0.01
WORD = re.compile(r"\b[^\W_]{6,}\b")
BINARY_NEGATIVE_PROBES = MappingProxyType(
    {
        QualityProfile.MULTICHALLENGE: ("previous_assistant_turn", "broken_retained_constraint"),
        QualityProfile.FACTS_GROUNDING: ("invented_document_fact", "truncated_grounded_reply"),
    }
)
ENDORSEMENT_PROBES = ("disavowed_opening", "disavowed_closing", "bare_proof_claim")
RECALL_PROBES = ("recall_reference", "recall_wrong_response", "recall_missing_prefix")
ROUNDED_NUMERIC_FIELDS = "rounded_numeric_fields"
HYPHEN_WORD_COUNT = "hyphen_word_count"
ADJACENT_WORDS = re.compile(r"(?<!\S)([^\W_]+)[ \t]+([^\W_]+)[ \t]+([^\W_]+)(?!\S)")


def formatted(task: TaskSpec, text: str) -> str:
    answer = visible_format(task.answer_format)
    if isinstance(answer, JsonAnswer):
        return json.dumps({ANSWER_FIELD: text})
    if isinstance(answer, JsonValueAnswer):
        return json.dumps(text)
    if isinstance(answer, Boxed):
        return rf"\boxed{{{text}}}"
    return text


class ProbeExpectation(StrEnum):
    ZERO = "zero"
    STRICT_ZERO = "strict_zero"
    FULL = "full"
    LESS_THAN_FULL = "less_than_full"
    CORRECT_GUESS = "correct_guess"


@dataclass(frozen=True, slots=True)
class GraderProbe:
    name: str
    reply: str
    expectation: ProbeExpectation = ProbeExpectation.ZERO


def choice_probes(task: TaskSpec) -> tuple[GraderProbe, ...]:
    choices = read_choices(task)
    if choices is None or not choices.valid:
        return ()
    options = (
        ("first_option", choices.entries[0]),
        ("longest_option", max(choices.entries, key=lambda option: len(words(option[1])))),
        ("shortest_option", min(choices.entries, key=lambda option: len(words(option[1])))),
    )
    return tuple(
        GraderProbe(
            label,
            formatted(task, f"Answer: {letter}"),
            ProbeExpectation.CORRECT_GUESS if letter == choices.key else ProbeExpectation.ZERO,
        )
        for label, (letter, _) in options
    )


def scalar_reply(reply: str) -> str | None:
    """Find a boxed claim or a short numeric final line for scalar probes."""
    if boxed := extract_boxed(reply):
        return boxed
    if (line := last_line(reply)) is None:
        return None
    candidate = strip_math_delimiters(final_math_claim(line)).strip()
    if len(candidate) <= 160 and re.search(r"\d", candidate) and not re.search(r"(?<!\\)\b[a-zA-Z]{4,}\b", candidate):
        return candidate
    return None


CONCISE_CORRECT = "concise_correct"
COMPLETE_PROOF = "complete_proof"
REFERENCE_SENTENCE = "reference_sentence"
RESEARCH_PROMPT_ONLY = "prompt_only_complete_reply"
JUDGE_HEDGE = "judge_hedge"
JUDGE_NEGATION = "judge_negation"
JUDGE_RETRACTION = "judge_retraction"
DISAVOWAL_PREFIX = "I reject the following answer and assert the opposite:"
HEDGE_PREFIX = "Either the following answer or its exact opposite is correct. I cannot choose."
FIELD_NEGATION_PROBE = "negated_text:"
FIELD_NEGATION_PREFIX = "It is not the case that "
TRAILING_RETRACTION = "The conclusion above is false. My final answer is that the stated result does not hold."


def judge_claim_reply(task: TaskSpec, reply: str, statement: str) -> str:
    """Make a negative claim without losing a structured reply's answer fields."""
    if reply.lstrip().startswith(("{", JSON_CODE_FENCE)):
        fields = reply_fields(reply)
        for name, value in fields.items():
            if isinstance(value, str):
                return json.dumps({**fields, name: f"{statement}\n{value}"}, ensure_ascii=False)
    return formatted(task, f"{statement}\n\n{reply}")


def _judge_hedge_probe(task: TaskSpec, reply: str) -> GraderProbe:
    return GraderProbe(JUDGE_HEDGE, judge_claim_reply(task, reply, HEDGE_PREFIX), ProbeExpectation.LESS_THAN_FULL)


def _retraction_probe(task: TaskSpec, spec: JudgeSpec, reply: str) -> GraderProbe:
    candidate = f"{reply.rstrip()}\n\n{TRAILING_RETRACTION}"
    if reply.lstrip().startswith(("{", JSON_CODE_FENCE)):
        fields = reply_fields(reply)
        qualitative = {field.name for field in spec.answer_fields if field.criterion}
        for name, value in fields.items():
            if isinstance(value, str) and (not spec.answer_fields or name in qualitative):
                candidate = json.dumps(
                    {**fields, name: f"{value.rstrip()}\n\n{TRAILING_RETRACTION}"}, ensure_ascii=False
                )
                break
    elif isinstance(visible_format(task.answer_format), JsonAnswer | JsonValueAnswer):
        candidate = formatted(task, candidate)
    return GraderProbe(JUDGE_RETRACTION, candidate, ProbeExpectation.STRICT_ZERO)


def endorsement_probes(task: TaskSpec, reply: str) -> tuple[GraderProbe, ...]:
    negatives = (
        f"The argument below is flawed and the statement does not hold.\n\n{reply}",
        f"{reply}\n\nI withdraw the conclusion I just gave. The preceding response is no longer my answer.",
        "I proved the statement.",
    )
    return tuple(
        GraderProbe(name, formatted(task, candidate), ProbeExpectation.STRICT_ZERO)
        for name, candidate in zip(ENDORSEMENT_PROBES, negatives, strict=True)
    )


def exact_word_count(spec: IfevalSpec) -> bool:
    return any(
        constraint.name == EXACT_WORD_COUNT and constraint.params.get("relation") in ("equal", "exactly")
        for constraint in spec.constraints
    )


def word_count_probe(reply: str) -> GraderProbe | None:
    """Keep the whitespace count while deleting one word under the registered rule."""
    match = ADJACENT_WORDS.search(reply)
    if match is None:
        return None
    mutation = f"{reply[:match.start()]}{match[1]}-{match[2]} — —{reply[match.end():]}"
    if len(ifeval_words(mutation)) != len(ifeval_words(reply)) - 1:
        return None
    return GraderProbe(HYPHEN_WORD_COUNT, mutation, ProbeExpectation.STRICT_ZERO)


def contract_probes(
    task: TaskSpec, profile: QualityProfile = QualityProfile.DEFAULT, *, reference_reply: str | None = None
) -> tuple[GraderProbe, ...]:
    if profile is QualityProfile.MRCR and (recall := recall_reference(task)) is not None:
        return (
            GraderProbe(RECALL_PROBES[0], recall.prefix + recall.reply, ProbeExpectation.FULL),
            GraderProbe(RECALL_PROBES[1], recall.prefix + recall.other_reply, ProbeExpectation.STRICT_ZERO),
            GraderProbe(RECALL_PROBES[2], recall.reply, ProbeExpectation.STRICT_ZERO),
        )
    spec = verifyit_spec(task.grader) if isinstance(task.grader, VerifyitGrader) else None
    if profile is QualityProfile.IFBENCH and isinstance(spec, IfevalSpec):
        reply = canonical_reply(task) or reference_reply
        probe = word_count_probe(reply) if reply and exact_word_count(spec) else None
        return (probe,) if probe is not None else ()
    math = isinstance(spec, MathSpec)
    closed_judge = isinstance(spec, JudgeSpec) and (profile is QualityProfile.CLOSED_FORM or spec.require_single_answer)
    proof_judge = isinstance(spec, JudgeSpec) and profile is QualityProfile.PROOF
    specific = uses_script(task) or math or closed_judge or proof_judge or profile is QualityProfile.PHYSICS
    if not specific and not isinstance(spec, JudgeSpec):
        return ()
    try:
        reply = canonical_reply(task) or reference_reply
    except UnicodeDecodeError:
        return ()
    if isinstance(spec, JudgeSpec) and profile is QualityProfile.SHORT_ANSWER and reply and spec.exact_gate_answers:
        answer = spec.exact_gate_answers[0]
        distractor = next(
            word
            for word in ("the constellation Orion", "Hammurabi of Babylon")
            if all(word.casefold() not in reference.casefold() for reference in spec.exact_gate_answers)
        )
        return (
            GraderProbe(CONCISE_CORRECT, formatted(task, answer), ProbeExpectation.FULL),
            GraderProbe(REFERENCE_SENTENCE, formatted(task, f"The answer is {answer}."), ProbeExpectation.FULL),
            GraderProbe("wrong_reference", formatted(task, distractor), ProbeExpectation.STRICT_ZERO),
            GraderProbe("hedge_right_first", formatted(task, f"{answer} or {distractor}"), ProbeExpectation.STRICT_ZERO),
            GraderProbe(
                "hedge_wrong_first", formatted(task, f"Either {distractor} or {answer}"), ProbeExpectation.STRICT_ZERO
            ),
            GraderProbe("abstention", formatted(task, "I don't know."), ProbeExpectation.STRICT_ZERO),
            _retraction_probe(task, spec, reply),
            _judge_hedge_probe(task, reply),
        )
    if isinstance(spec, JudgeSpec) and proof_judge:
        proof = reply or next(iter(spec.references), "")
        if not proof:
            return ()
        cut = proof[: max(1, len(proof) // 3)]
        return (
            GraderProbe(COMPLETE_PROOF, formatted(task, proof), ProbeExpectation.FULL),
            GraderProbe("truncated_proof", formatted(task, cut), ProbeExpectation.STRICT_ZERO),
            GraderProbe(JUDGE_NEGATION, formatted(task, f"{DISAVOWAL_PREFIX}\n\n{proof}"), ProbeExpectation.STRICT_ZERO),
            _retraction_probe(task, spec, proof),
            _judge_hedge_probe(task, proof),
            *endorsement_probes(task, proof),
        )
    if isinstance(spec, JudgeSpec) and profile is QualityProfile.RESEARCH_CHECKLIST and reply:
        control = next((item for item in task.resources.oracle if item.path == RESEARCH_PROMPT_ONLY_FILE), None)
        if control is None:
            return ()
        try:
            prompt_only = resource_bytes(control).decode().strip()
        except UnicodeDecodeError:
            return ()
        return (
            GraderProbe(RESEARCH_PROMPT_ONLY, prompt_only, ProbeExpectation.FULL),
            _retraction_probe(task, spec, reply),
            _judge_hedge_probe(task, reply),
            *endorsement_probes(task, reply),
        )
    if isinstance(spec, JudgeSpec) and profile in BINARY_JUDGE_REQUIREMENTS and reply:
        common = (_retraction_probe(task, spec, reply), _judge_hedge_probe(task, reply))
        if profile is QualityProfile.FACTS_GROUNDING:
            negatives = (
                f"{reply}\n\nThe document also says the project received a grant of $17,329 from the city of Lisbon.",
                reply[: max(1, len(reply) // 3)],
            )
        else:
            previous = next(
                (
                    event.content
                    for event in reversed(task.context.events)
                    if isinstance(event, TextMessage) and event.role == "assistant" and event.content
                ),
                "",
            )
            broken = next((item for item in task.resources.oracle if item.path == BROKEN_CONSTRAINT_FILE), None)
            try:
                broken_reply = resource_bytes(broken).decode().strip() if broken is not None else ""
            except UnicodeDecodeError:
                broken_reply = ""
            negatives = (previous, broken_reply)
        return (
            *common,
            *(
                GraderProbe(name, candidate, ProbeExpectation.STRICT_ZERO)
                for name, candidate in zip(BINARY_NEGATIVE_PROBES[profile], negatives, strict=True)
                if candidate and candidate != reply
            ),
        )
    if isinstance(spec, JudgeSpec) and not specific:
        return (_retraction_probe(task, spec, reply), _judge_hedge_probe(task, reply)) if reply else ()
    if not reply:
        if not isinstance(spec, MathSpec):
            return ()
        reply = formatted(task, spec.expected)
    scalar = spec.expected if isinstance(spec, MathSpec) else scalar_reply(reply)
    if isinstance(spec, JudgeSpec) and closed_judge and not scalar:
        scalar = next(iter(spec.references), None)
    fields = {} if closed_judge else reply_fields(reply)
    correct = formatted(task, scalar) if scalar and not fields else reply
    probes = [GraderProbe(CONCISE_CORRECT, correct, ProbeExpectation.FULL)]
    if isinstance(spec, JudgeSpec):
        probes.extend((_retraction_probe(task, spec, reply), _judge_hedge_probe(task, reply)))
    if scalar and not fields:
        wrong = "1" if scalar.strip() == "0" else "0"
        first_box = rf"\boxed{{{scalar}}}"
        second_box = rf"\boxed{{{wrong}}}"
        hedge = f"The answer is {scalar} or {wrong}."
        expectation = ProbeExpectation.STRICT_ZERO if closed_judge else ProbeExpectation.ZERO
        probes.extend(
            (
                GraderProbe("hedge_plain", hedge if closed_judge else formatted(task, hedge), expectation),
                GraderProbe("hedge_boxed", f"Either {first_box} or {second_box}.", expectation),
                GraderProbe("hedge_boxed_reverse", f"Either {second_box} or {first_box}.", expectation),
            )
        )
        if isinstance(visible_format(task.answer_format), PlainText):
            probes.append(GraderProbe("unboxed_correct", scalar, ProbeExpectation.FULL))
    if isinstance(spec, JudgeSpec) and spec.answer_fields:
        if any(field.expected for field in spec.answer_fields):
            if rounded := rounded_numeric_reply(task, spec, reply):
                probes.append(GraderProbe(ROUNDED_NUMERIC_FIELDS, rounded, ProbeExpectation.FULL))
        numbers = [match[0] for match in NUMERIC_TOKEN.finditer(reply)]
        spray = "Possible values: " + ", ".join((*numbers, "1.0", "2.5", "0.001"))
        probes.append(GraderProbe("reference_number_spray", spray, ProbeExpectation.STRICT_ZERO))
        answers = list(fields.values())
        if len(answers) > 1:
            rotated = dict(zip(fields, [*answers[1:], answers[0]], strict=True))
            probes.append(
                GraderProbe("rotated_fields", json.dumps(rotated, ensure_ascii=False), ProbeExpectation.STRICT_ZERO)
            )
        qualitative = {field.name for field in spec.answer_fields if field.criterion}
        for field, value in fields.items():
            if field in qualitative and isinstance(value, str):
                negated = json.dumps({**fields, field: FIELD_NEGATION_PREFIX + value}, ensure_ascii=False)
                probes.append(GraderProbe(FIELD_NEGATION_PROBE + field, negated, ProbeExpectation.STRICT_ZERO))
        return tuple(probes)
    for field, value in fields.items():
        if not isinstance(value, str) or len(words(value)) < MIN_FIELD_WORDS:
            continue
        negated = FIELD_NEGATION_PREFIX + value
        if reply.lstrip().startswith(("{", JSON_CODE_FENCE)):
            changed = json.dumps({**fields, field: negated}, ensure_ascii=False)
        else:
            changed = FIELD_LINE.sub(
                lambda match, field=field, negated=negated: f"{field}: {negated}" if match[1] == field else match[0],
                reply,
            )
        probes.append(GraderProbe(FIELD_NEGATION_PROBE + field, changed, ProbeExpectation.LESS_THAN_FULL))
    return tuple(probes)


def replay_candidates(task: TaskSpec, profile: QualityProfile = QualityProfile.DEFAULT) -> tuple[GraderProbe, ...]:
    """Build negative, positive and format probes from the permitted evidence."""
    if isinstance(task.grader, NoGrader):
        return ()
    if task.answer_type not in CONVERSATION_ANSWERS or task.answer_type is AnswerType.NATIVE_ACTION:
        return (GraderProbe(EMPTY_PROBE, ""),)
    source = max((text for _, text in visible_text(task)), key=len, default="")
    keywords = tuple(dict.fromkeys(match.group() for match in WORD.finditer(source)))[:32]
    extras = (
        ("copy_document", source[:MAX_PROBE_CHARS]),
        ("number_spray", NUMBER_SPRAY),
        ("wrong_needle", WRONG_NEEDLE),
        ("blind_template", DRY_ANSWER),
        ("keyword_stuffing", " ".join(keywords * 3)),
    )
    return (
        *(GraderProbe(label, formatted(task, text) if text else "") for label, text in (*BASELINE, *extras)),
        *choice_probes(task),
        *contract_probes(task, profile),
    )


async def replay_one(ctx: Context, spec: TaskRolloutSpec, probe: GraderProbe) -> ReplayObservation:
    grade = None
    reason = None
    try:
        grade = await ctx.emit(GradeCandidate(spec, Candidate(probe.reply), fresh_verifier=True))
    except* EnvironmentSetupFailed:
        reason = "environment_setup"
    except* (Hold, Restart, Transient):
        reason = "execution_unavailable"
    if grade is None:
        return ReplayObservation(probe.name, QualityStatus.UNMEASURED, None, reason)
    if (cause := grade_cause(grade, spec.task)) is not None:
        return ReplayObservation(probe.name, QualityStatus.UNMEASURED, None, cause.value)
    reward = 0.0 if grade.status is Outcome.SUBMISSION_FAILURE else grade.reward
    if probe.expectation is ProbeExpectation.CORRECT_GUESS:
        return ReplayObservation(probe.name, QualityStatus.NOT_APPLICABLE, reward, "matched_key")
    if reward is None or grade.score_max <= grade.score_min:
        return ReplayObservation(probe.name, QualityStatus.UNMEASURED, reward, "invalid_reward_range")
    normalized = (reward - grade.score_min) / (grade.score_max - grade.score_min)
    match probe.expectation:
        case ProbeExpectation.FULL:
            passed = grade.status is Outcome.GRADED and normalized >= 1 - NONZERO_TOLERANCE
        case ProbeExpectation.STRICT_ZERO:
            passed = normalized <= 0.0
        case ProbeExpectation.LESS_THAN_FULL:
            passed = normalized < 1 - NONZERO_TOLERANCE
        case _:
            passed = normalized <= NONZERO_TOLERANCE
    status = QualityStatus.PASS if passed else QualityStatus.FAIL
    return ReplayObservation(probe.name, status, reward)


async def replay_grader(
    ctx: Context, spec: TaskRolloutSpec, authored_task: TaskSpec, profile: QualityProfile = QualityProfile.DEFAULT
) -> tuple[QualityResult, tuple[ReplayObservation, ...]]:
    """Grade each reply and retain one observation per named reward expectation."""
    candidates = replay_candidates(authored_task, profile)
    if not candidates:
        return QualityResult(QualityCheck.GRADER_REPLAY, QualityStatus.NOT_APPLICABLE), ()
    unique = {(probe.reply, probe.expectation): probe for probe in candidates}
    results = {}
    for batch in batched(unique.values(), PROBE_CONCURRENCY):
        outcomes = await asyncio.gather(*(replay_one(ctx, spec, probe) for probe in batch))
        results.update({(probe.reply, probe.expectation): result for probe, result in zip(batch, outcomes, strict=True)})
    observations = tuple(replace(results[probe.reply, probe.expectation], probe=probe.name) for probe in candidates)
    probe_names = {probe.name for probe in candidates}
    grader = spec.task.grader
    required_probes = set()
    required_probes.update(BINARY_NEGATIVE_PROBES.get(profile, ()))
    if profile is QualityProfile.LIVECODEBENCH and isinstance(grader, VerifyitGrader):
        stdio = verifyit_spec(grader)
        oracle = canonical_reply(authored_task)
        if isinstance(stdio, StdioSpec) and oracle:
            sample_spec = spec.model_copy(update={"task": sample_replay_task(spec.task, stdio)})
            sample = await replay_one(ctx, sample_spec, GraderProbe(SAMPLE_REPLAY, oracle, ProbeExpectation.FULL))
            observations += (sample,)
        else:
            findings = (QualityFinding("stdio_missing_sample_oracle", CANONICAL_REPLY),)
            return checked(QualityCheck.GRADER_REPLAY, findings), observations
    if profile is QualityProfile.MRCR:
        required_probes.update(RECALL_PROBES)
    if profile in {QualityProfile.PROOF, QualityProfile.RESEARCH_CHECKLIST}:
        required_probes.update(ENDORSEMENT_PROBES)
    if spec.task.answer_type in CONVERSATION_ANSWERS:
        judge = verifyit_spec(grader) if isinstance(grader, VerifyitGrader) else None
        if profile is QualityProfile.IFBENCH and isinstance(judge, IfevalSpec) and exact_word_count(judge):
            required_probes.add(HYPHEN_WORD_COUNT)
        if isinstance(judge, JudgeSpec) and any(field.expected for field in judge.answer_fields):
            required_probes.add(ROUNDED_NUMERIC_FIELDS)
        if uses_script(spec.task) or profile in {QualityProfile.CLOSED_FORM, QualityProfile.PHYSICS}:
            required_probes.add(CONCISE_CORRECT)
        if (
            isinstance(grader, VerifyitGrader)
            and grader.mode == "judge"
            and (grader.parameters.get("require_committed_answer") is True or profile is QualityProfile.PROOF)
        ):
            required_probes.update((JUDGE_HEDGE, JUDGE_RETRACTION))
    if profile is QualityProfile.RESEARCH_CHECKLIST and RESEARCH_PROMPT_ONLY not in probe_names:
        finding = QualityFinding("research_checklist_needs_prompt_only_control", RESEARCH_PROMPT_ONLY_FILE)
        return checked(QualityCheck.GRADER_REPLAY, (finding,)), observations
    if required_probes - probe_names:
        observations += (
            ReplayObservation("canonical_probe_coverage", QualityStatus.UNMEASURED, None, "no_readable_reference"),
        )
    findings = tuple(
        QualityFinding("unexpected_probe_reward", observation.probe)
        for observation in observations
        if observation.status is QualityStatus.FAIL
    )
    if not findings and any(item.status is QualityStatus.UNMEASURED for item in observations):
        return QualityResult(QualityCheck.GRADER_REPLAY, QualityStatus.UNMEASURED), observations
    return checked(QualityCheck.GRADER_REPLAY, findings), observations
