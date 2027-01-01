# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inspect the submitted task and its solver-visible content without runtime effects."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import PurePosixPath

from taskcompendium.grading import answer_submission
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    AssistantToolCalls,
    ConversationTrace,
    GradingAttempt,
    ScriptGrader,
    SubmissionFailure,
    TaskSpec,
    TextMessage,
    ToolResult,
    VerifyitGrader,
    judge_spec,
    verifyit_spec,
)
from taskcompendium.runtime.grading import JUDGE_SPEC_PATH
from taskcompendium.runtime.resources import resource_bytes
from verifyit.json_comparison import JsonValue, json_values_equal
from verifyit.spec import McqSpec, Mode, ScriptSpec, StructuredExactSpec

from taskforge.model.controls import ControlKind
from taskforge.model.quality import (
    AUTHORING_SCAFFOLD_RULE,
    ChoiceObservation,
    QualityCheck,
    QualityFinding,
    QualityProfile,
    QualityResult,
    QualityStatus,
    TaskQuality,
)
from taskforge.model.review import ControlResult
from taskforge.model.workpiece import Submission
from taskforge.stages.quality_contract import grader_contract_findings, words
from taskforge.stages.recall import recall_reference

CANONICAL_REPLY = "solution/answer.txt"
REQUIRE_CANONICAL_REPLY = "quality.require_canonical_reply"
CANONICAL_REPLY_REQUEST = (
    "Author the complete canonical reply in the requested format. In task.json, embed its UTF-8 bytes "
    f"in the inline oracle resource {CANONICAL_REPLY}. Put the exact same response in a positive reply-only "
    "control with a passing reward. Generate both fields from one independently worked reply and keep "
    "alternate-form probes separate."
)
VERIFIER_PREFIX = "/tests/"
TURN_LOCATION = "context.events[{}]"
MIN_LEAK_WORDS = 7
ANSWER_NGRAM_WORDS = 13
MAX_FINDINGS = 20
MIN_FIELD_WORDS = 3
GRID_JSON = re.compile(r"\[(?=\s*\[)")
GRID_ROW = re.compile(r"[0-9]+(?:[ \t,|]+[0-9]+)*")
JSON_CODE_FENCE = "```json"
EVAL_CUES = re.compile(
    r"\b(?:self[- ]contained|everything (?:you need|needed) is (?:here|in (?:this|the) (?:message|prompt))"
    r"|this (?:is|serves as) (?:a |an )?(?:test|exercise|benchmark|control|evaluation)"
    r"|you (?:will|are going to|are being) (?:be )?(?:graded|scored|evaluated|tested)"
    r"|(?:the|our) (?:hidden |automated )?(?:grader|scorer|judge) (?:expects|checks|requires|will)"
    r"|(?:positive|negative|malformed) control)\b",
    re.IGNORECASE,
)
WIKIDATA_CUE = re.compile(
    r"\bWikidata\b|\b(?:item|property|entity|identifier|qid|pid)\s*(?:id\s*)?[:#]?\s*[QP]\d+\b|\bQ\d{5,}\b",
    re.IGNORECASE,
)
AUTHOR_SCAFFOLD = re.compile(
    r"\b(?:your own (?:claim|problem|result)|formulate (?:a|your) (?:own )?(?:claim|problem)"
    r"|develop (?:and prove )?(?:a|your) (?:precise |new )?result"
    r"|level of the problem|displayed problem|reference example"
    r"|(?:do not|don't) merely (?:solve|restate)|go beyond (?:merely )?restating"
    r"|variant of (?:the |a )?(?:displayed|source|seed|original) (?:problem|task)"
    r"|(?:seed|source) problem (?:above|below))\b",
    re.IGNORECASE,
)
FIELD_LINE = re.compile(r"(?m)^\s*(?:[-*]\s+)?([A-Za-z][\w -]{0,48}):\s*(.+)$")
FUNCTION_WORDS = frozenset({"the", "and", "of", "with", "for", "from", "a", "in", "an", "to", "by", "is", "that"})
EVAL_LABELS = re.compile(r"\b(?:COMPLIANT|FORGETFUL|TOO_EASY|TOO_HARD|IN_BAND)\b")
KNOWLEDGE_CUES = re.compile(
    r"\b(?:use only (?:the |this |these |provided |supplied )*(?:document|passage|excerpt|text|message|reference)"
    r"|(?:base|ground) your (?:reply|answer) (?:solely|only|exclusively) on\b"
    r"|(?:do not|don't|never) (?:use|rely on) (?:any )?(?:your |own |outside |external |prior |parametric )*"
    r"(?:knowledge|memory)"
    r"|without (?:using |relying on )?(?:outside|external|prior|parametric) (?:knowledge|information|memory))\b",
    re.IGNORECASE,
)
LEAK_CUES = re.compile(
    r"^\s*(?:answer key|grading rubric|expected (?:answer|output)|worked solution|"
    r"solution (?:outline|hint)|verifier check)\s*:",
    re.IGNORECASE | re.MULTILINE,
)
CHOICES = re.compile(r"(?m)^\s*(?:\(?([A-J])[).:]|\[([A-J])\])[ \t]+([^\n]+)$")
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)")
OUTPUT_PATH = re.compile(
    r"\b(?:write|save|store|place)\s+(?:your|the)\s+(?:final\s+)?"
    r"(?:answer|output|result|response)\s+(?:to|at|in|as)\s+[`'\"]?(/[\w./-]+)",
    re.IGNORECASE,
)


def checked(check: QualityCheck, findings: Sequence[QualityFinding]) -> QualityResult:
    """Record the check result and up to twenty finding locations."""
    return QualityResult(check, QualityStatus.FAIL if findings else QualityStatus.PASS, tuple(findings[:MAX_FINDINGS]))


def visible_text(task: TaskSpec) -> tuple[tuple[str, str], ...]:
    """Get text sent to the solver, including historical outputs and mounted text."""
    texts = [
        (TURN_LOCATION.format(index), event.content)
        for index, event in enumerate(task.context.events)
        if isinstance(event, (TextMessage | ToolResult | AssistantToolCalls)) and event.content is not None
    ]
    for resource in (*task.resources.all, *task.resources.worker):
        try:
            content = resource_bytes(resource).decode()
        except UnicodeDecodeError:
            content = ""
        if "\0" in content:
            content = ""
        if content or resource.path == CANONICAL_REPLY:
            texts.append((resource.path, content))
    return tuple(texts)


def canonical_reply(task: TaskSpec) -> str | None:
    """Read the authored reply from its private artifact with no control fallback."""
    resource = next((item for item in task.resources.oracle if item.path == CANONICAL_REPLY), None)
    if resource is None:
        return None
    return resource_bytes(resource).decode().rstrip("\r\n")


def canonical_control_indices(submission: Submission, reply: str) -> set[int]:
    """Find positive reply-only controls that use the exact private reference."""
    return {
        index
        for index, control in enumerate(submission.controls)
        if control.kind is ControlKind.POSITIVE
        and not control.candidate.files
        and control.candidate.reply.rstrip("\r\n") == reply
    }


def oracle_check(submission: Submission, controls: tuple[ControlResult, ...]) -> QualityResult:
    task = submission.task
    try:
        reply = canonical_reply(task)
    except UnicodeDecodeError:
        return checked(QualityCheck.ORACLE, (QualityFinding("invalid_reply_encoding", CANONICAL_REPLY),))
    if task.answer_type not in CONVERSATION_ANSWERS:
        return QualityResult(QualityCheck.ORACLE, QualityStatus.NOT_APPLICABLE)
    try:
        if reply is None:
            return QualityResult(QualityCheck.ORACLE, QualityStatus.UNMEASURED)
        events = (*task.context.events, TextMessage(role="assistant", content=reply))
        answer_submission(task, GradingAttempt(ConversationTrace(events=events)))
    except SubmissionFailure:
        return checked(QualityCheck.ORACLE, (QualityFinding("invalid_reply_format", CANONICAL_REPLY),))
    matches = canonical_control_indices(submission, reply)
    graded = tuple(
        result
        for result in controls
        if result.index in matches and result.grade is not None and result.grade.status is Outcome.GRADED
    )
    if not graded:
        return QualityResult(
            QualityCheck.ORACLE, QualityStatus.UNMEASURED, (QualityFinding("no_graded_replay", CANONICAL_REPLY),)
        )
    passing = any(result.met and result.grade is not None and ((result.grade.reward or 0.0) > 0) for result in graded)
    findings = () if passing else (QualityFinding("canonical_reply_failed", CANONICAL_REPLY),)
    return checked(QualityCheck.ORACLE, findings)


def reply_fields(reply: str) -> dict[str, object]:
    """Read named answer fields from the authored JSON or labelled lines."""
    stripped = reply.strip().removeprefix(JSON_CODE_FENCE).removesuffix("```").strip()
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return dict(FIELD_LINE.findall(reply))
    return payload if isinstance(payload, dict) else {}


def field_leaks(reply: str, visible: Sequence[tuple[str, str]]) -> tuple[QualityFinding, ...]:
    fields = tuple((name, words(value)) for name, value in reply_fields(reply).items() if isinstance(value, str))
    hits = []
    for name, field_words in fields:
        if len(field_words) < MIN_FIELD_WORDS:
            continue
        width = min(5, (len(field_words) + 1) // 2)
        spans = {
            " ".join(field_words[begin : begin + width])
            for begin in range(len(field_words) - width + 1)
            if any(word not in FUNCTION_WORDS for word in field_words[begin : begin + width])
        }
        for location, text in visible:
            prompt = f" {' '.join(words(text))} "
            if any(f" {run} " in prompt for run in spans):
                hits.append(QualityFinding("visible_reference_field", f"{location}:{name}"))
    return tuple(hits)


def visible_grid_answer(spec: StructuredExactSpec, text: str) -> bool:
    """Recognize a complete reference grid in JSON or a plain numeric table."""
    decoder = json.JSONDecoder()
    for match in GRID_JSON.finditer(text):
        try:
            candidate, _ = decoder.raw_decode(text, match.start())
        except (ValueError, RecursionError):
            continue
        if json_values_equal(spec.expected, candidate, numeric_types=spec.numeric_types):
            return True

    table: list[JsonValue] = []
    for line in (*text.splitlines(), ""):
        row = line.strip(" \t|")
        if GRID_ROW.fullmatch(row):
            table.append([int(cell) for cell in row if cell.isdigit()])
            continue
        if table and json_values_equal(spec.expected, table, numeric_types=spec.numeric_types):
            return True
        table.clear()
    return False


def visible_leaks(
    task: TaskSpec, visible: Sequence[tuple[str, str]], *, profile: QualityProfile = QualityProfile.DEFAULT
) -> QualityResult:
    leaks = []
    judge = judge_spec(task.grader)
    grader = task.grader
    spec = verifyit_spec(grader) if isinstance(grader, VerifyitGrader) and grader.mode == Mode.STRUCTURED_EXACT else None
    grid = (
        spec
        if isinstance(spec, StructuredExactSpec)
        and isinstance(spec.expected, list)
        and spec.expected
        and all(
            isinstance(row, list)
            and row
            and all(isinstance(cell, int) and not isinstance(cell, bool) and 0 <= cell <= 9 for cell in row)
            for row in spec.expected
        )
        else None
    )
    try:
        reply = canonical_reply(task)
    except UnicodeDecodeError:
        reply = None  # The oracle check records the malformed artifact.
    recall = recall_reference(task) if profile is QualityProfile.MRCR else None
    recall_replies = (
        {
            (TURN_LOCATION.format(index), event.content)
            for index, event in enumerate(task.context.events)
            if isinstance(event, TextMessage) and event.role == "assistant"
        }
        if recall is not None and reply == recall.prefix + recall.reply
        else set()
    )
    answer_words = words(reply or "") if grid is None else ()
    width = min(len(answer_words), ANSWER_NGRAM_WORDS)
    windows = set()
    if width >= MIN_LEAK_WORDS:
        windows = {" ".join(answer_words[index : index + width]) for index in range(len(answer_words) - width + 1)}
    rubric = (
        {" ".join(tokens) for item in judge.criteria if len(tokens := words(item)) >= MIN_LEAK_WORDS} if judge else set()
    )
    for location, content in visible:
        if location == CANONICAL_REPLY or LEAK_CUES.search(content):
            leaks.append(QualityFinding("visible_solution_or_rubric_marker", location))
        tokens = words(content) if windows or rubric else ()
        if (grid is not None and visible_grid_answer(grid, content)) or (
            (location, content) not in recall_replies
            and windows
            and any(" ".join(tokens[index : index + width]) in windows for index in range(len(tokens) - width + 1))
        ):
            leaks.append(QualityFinding("canonical_reply_overlap", location))
        normalized = f" {' '.join(tokens)} "
        if any(f" {criterion} " in normalized for criterion in rubric):
            leaks.append(QualityFinding("rubric_overlap", location))
    if profile is QualityProfile.PHYSICS and reply:
        leaks.extend(field_leaks(reply, visible))
    return checked(QualityCheck.VISIBLE_LEAK, leaks)


def visible_checks(
    task: TaskSpec,
    visible: Sequence[tuple[str, str]],
    *,
    document_only: bool,
    profile: QualityProfile = QualityProfile.DEFAULT,
) -> tuple[QualityResult, ...]:
    awareness = [
        QualityFinding("visible_evaluation_cue", location)
        for location, content in visible
        if EVAL_CUES.search(content) or EVAL_LABELS.search(content)
    ]
    if profile is QualityProfile.SHORT_ANSWER:
        awareness.extend(
            QualityFinding("visible_wikidata_source", location)
            for location, content in visible
            if WIKIDATA_CUE.search(content)
        )
    awareness.extend(
        QualityFinding(AUTHORING_SCAFFOLD_RULE, location)
        for location, content in visible
        if AUTHOR_SCAFFOLD.search(content)
    )
    restriction = [
        QualityFinding("background_knowledge_restriction", location)
        for location, content in visible
        if not document_only and KNOWLEDGE_CUES.search(content)
    ]
    return (
        checked(QualityCheck.EVAL_AWARENESS, awareness),
        (
            QualityResult(QualityCheck.KNOWLEDGE_SCOPE, QualityStatus.NOT_APPLICABLE)
            if document_only
            else checked(QualityCheck.KNOWLEDGE_SCOPE, restriction)
        ),
        visible_leaks(task, visible, profile=profile),
    )


def option_findings(
    normalized: tuple[tuple[str, ...], ...],
    counts: tuple[int, ...],
    key_index: int,
    location: str,
    visible: Sequence[tuple[str, str]],
) -> list[QualityFinding]:
    findings = []
    if not all(counts) or len(set(normalized)) != len(normalized):
        findings.append(QualityFinding("duplicate_or_empty_choice", location))
    elif (
        counts[key_index] in (min(counts), max(counts))
        and max(counts) - min(counts) > 2
        and max(counts) > 2 * min(counts)
    ):
        findings.append(QualityFinding("key_length_outlier", location))
    eligible = tuple(" ".join(option) for option in normalized if len(option) >= MIN_LEAK_WORDS)
    for source, text in visible:
        if not eligible:
            break
        if source == location:
            text = CHOICES.sub("", text)
        excerpt = f" {' '.join(words(text))} "
        if any(f" {option} " in excerpt for option in eligible):
            findings.append(QualityFinding("choice_restates_source", source))
    return findings


@dataclass(frozen=True, slots=True)
class VisibleChoices:
    location: str
    entries: tuple[tuple[str, str], ...]
    expected: tuple[str, ...]
    key: str

    @property
    def valid(self) -> bool:
        return tuple(letter for letter, _ in self.entries) == self.expected and self.key in self.expected


def read_choices(task: TaskSpec) -> VisibleChoices | None:
    """Read lettered options for an MCQ grader, retaining empty or mismatched sets."""
    spec = verifyit_spec(task.grader) if isinstance(task.grader, VerifyitGrader) else None
    if not isinstance(spec, McqSpec):
        return None
    location, prompt = next(
        (
            (TURN_LOCATION.format(index), event.content)
            for index, event in reversed(tuple(enumerate(task.context.events)))
            if isinstance(event, TextMessage) and event.role == "user"
        ),
        ("context", ""),
    )
    entries = tuple((first or second, text.strip()) for first, second, text in CHOICES.findall(prompt))
    expected = tuple(chr(ord("A") + index) for index in range(spec.options))
    return VisibleChoices(location, entries, expected, spec.expected.strip().upper())


def choice_check(task: TaskSpec, visible: Sequence[tuple[str, str]]) -> tuple[QualityResult, ChoiceObservation | None]:
    """Inspect visible options, reporting key properties once the option set parses."""
    choices = read_choices(task)
    if choices is None:
        return QualityResult(QualityCheck.MULTIPLE_CHOICE, QualityStatus.NOT_APPLICABLE), None
    if not choices.entries:
        return QualityResult(QualityCheck.MULTIPLE_CHOICE, QualityStatus.UNMEASURED), None
    if not choices.valid:
        return checked(QualityCheck.MULTIPLE_CHOICE, (QualityFinding("choice_set_mismatch", choices.location),)), None
    key_index = choices.expected.index(choices.key)
    location = choices.location
    options = tuple(text for _, text in choices.entries)
    normalized = tuple(words(text) for text in options)
    counts = tuple(map(len, normalized))
    findings = option_findings(normalized, counts, key_index, location, visible)
    rank = None
    if all(NUMBER.fullmatch(option) for option in options):
        values = tuple(Decimal(option) for option in options)
        if len(set(values)) == len(values):
            rank = sorted(values).index(values[key_index])
    return checked(QualityCheck.MULTIPLE_CHOICE, findings), ChoiceObservation(key_index, counts, rank)


def resource_check(task: TaskSpec) -> QualityResult:
    grader = task.grader
    spec = verifyit_spec(grader) if isinstance(grader, VerifyitGrader) else None
    files = {resource.path for resource in task.resources.verifier}
    references = []
    if isinstance(grader, ScriptGrader):
        generated = {grader.conversation_path}
        if grader.judge is not None:
            generated.add(JUDGE_SPEC_PATH)
        references.extend(
            arg.removeprefix(VERIFIER_PREFIX)
            for arg in grader.argv
            if arg.startswith(VERIFIER_PREFIX) and arg not in generated
        )
    if isinstance(spec, ScriptSpec):
        references.append(spec.path)
    judge = judge_spec(grader)
    if judge is not None and judge.context:
        references.append(judge.context)
    findings = tuple(
        QualityFinding("missing_verifier_resource", path)
        for path in dict.fromkeys(references)
        if str(PurePosixPath(path)) not in files
    )
    return checked(QualityCheck.RESOURCES, findings)


def path_check(task: TaskSpec) -> QualityResult:
    grader = task.grader
    if not isinstance(grader, ScriptGrader):
        return QualityResult(QualityCheck.OUTPUT_PATH, QualityStatus.NOT_APPLICABLE)
    destinations = {
        str(PurePosixPath(match.removesuffix(".")))
        for event in task.context.events
        if isinstance(event, TextMessage) and event.role == "user"
        for match in OUTPUT_PATH.findall(event.content)
    }
    if not destinations:
        return QualityResult(QualityCheck.OUTPUT_PATH, QualityStatus.UNMEASURED)
    if grader.answer_path is not None:
        expected = {grader.answer_path}
    elif task.output_paths:
        expected = set(task.output_paths)
    else:
        return QualityResult(QualityCheck.OUTPUT_PATH, QualityStatus.UNMEASURED)
    findings = tuple(QualityFinding("output_path_mismatch", path) for path in sorted(destinations - expected))
    return checked(QualityCheck.OUTPUT_PATH, findings)


def task_quality(
    submission: Submission,
    controls: tuple[ControlResult, ...],
    *,
    document_only: bool,
    profile: QualityProfile = QualityProfile.DEFAULT,
    enforce_scripts: bool = False,
    contract_findings: tuple[QualityFinding, ...] | None = None,
) -> TaskQuality:
    """Build deterministic findings from the precise submission Validate measured."""
    task = submission.task
    visible = visible_text(task)
    choice, observation = choice_check(task, visible)
    return TaskQuality(
        (
            *visible_checks(task, visible, document_only=document_only, profile=profile),
            choice,
            oracle_check(submission, controls),
            path_check(task),
            resource_check(task),
            checked(
                QualityCheck.GRADER_CONTRACT,
                (
                    contract_findings
                    if contract_findings is not None
                    else grader_contract_findings(task, profile, enforce_scripts=enforce_scripts)
                ),
            ),
        ),
        observation,
        profile=profile,
    )
