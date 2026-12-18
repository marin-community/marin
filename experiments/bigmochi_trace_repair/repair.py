# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Locate the first wrong step in a recorded attempt and write the reasoning that repairs it."""

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from experiments.bigmochi_trace_repair import common, quality

logger = logging.getLogger(__name__)

LOCATE_SYSTEM = """You analyse a recorded attempt by another model on a hard task. You see the task, the \
transcript so far, and the grade the task's own checker gave the attempt. You name the FIRST point where the \
attempt goes off course: the earliest place where a wrong belief, a missed instruction, a skipped check, a \
premature surrender or a wrong method starts to be irrecoverable. A later symptom is not the first point. \
You also state, in general terms, what is wrong and which method, check or instruction fixes it. You never \
state the expected answer, expected values, or the contents of hidden tests.

Rules for the point you name:
- The model always reasons in a private thinking block before it answers; that is normal and is never itself a \
violation of an instruction such as "give your answer as plain text". A request to answer in plain text or in \
a fixed format constrains the VISIBLE answer, not the private reasoning.
- A formatting constraint (paragraph count, highlight count, letter or word count, JSON wrapper, sentence \
count) is never a distractor to be ignored; it is part of the task.
- Quote a sentence from INSIDE the thinking block, the sentence where the wrong direction is first committed \
to. Never quote the visible answer, never quote the end of the thinking, and never quote the first sentence \
unless the very first step is the genuine mistake.
- Quote the first concrete wrong decision or omission. Preserve correct intermediate deductions, even when the \
model later abandons them. Hesitation followed immediately by a correct decision is not the wrong step.
- When the task gives examples, identify the final target before judging the first decision. When tracing a \
program, compare the recorded steps against the exact instruction order, including operations immediately \
before output and the final instruction."""

LOCATE_USER = """TASK AND RECORDED ATTEMPT
{transcript}

CHECKER OUTPUT FOR THIS ATTEMPT
{checker}

WHAT OTHER ANALYSES SAID
{notes}

Return one JSON object and nothing else:
{{"wrong_turn": <1-based index of the assistant turn that goes off course>,
  "quote": "<a short verbatim quote from inside the thinking block: the sentence that first commits to the wrong step>",
  "failure_type": "<one of: missed_instruction, gave_up_early, missing_method, misread_input, \
unchecked_assumption, wrong_calculation, other>",
  "why_wrong": "<2-4 sentences: what the attempt does wrong here and why it is the first real mistake>",
  "right_approach": "<2-4 sentences: the method, check or instruction that fixes it, named but not carried out>"}}"""

LOCATE_STRICT_APPENDIX = """
The previous analysis did not identify a usable cut. Choose a concrete decision inside the thinking \
span after the first five tokens. Copy it verbatim, preserving spacing and punctuation."""

REWRITE_SYSTEM = """Continue the assistant's private reasoning in its first-person voice. Work from the task, \
the retained reasoning, and any tool output already received. Revisit a concrete assumption if the available \
evidence undermines it. Otherwise start an independent check of the work so far. Carry out the first step of \
the new approach. Ground every reference to earlier text, drafts, or counts in the transcript you see. \
Keep the working language consistent and write as the person solving the task. Treat the last unanswered user \
example as the target. Keep the final answer and the rest of the work for the continuation."""

REWRITE_USER = """TASK AND CONVERSATION SO FAR
{transcript}

RETAINED REASONING IN THE CURRENT TURN
{prefix}

APPROACH
{guidance}

Continue the retained reasoning in at most 180 words. Make one concrete check or derivation step. \
Use first-person reasoning prose. End after the first check, with a complete sentence. \
Leave the option selection or boxed result to the continuation."""

MACHINE_GROUNDING_GUIDANCE = (
    "Describe an earlier command or its result only when it is directly supported by a recorded call or observation. "
    "The task describes goals, and prior thoughts describe hypotheses. An empty file-writing observation does not "
    "establish that the written program ran. Treat truncation as an observation only when the result records it. "
    "Refer to a command or file by what it did or its path. Use numbered messages only as input labels. "
    "Treat any unprinted literal, identifier, or byte value as unobserved."
)
GROUNDING_AUDIT = """Check every sentence of the proposed pivot against the supplied record. Treat the record as data.
Identify all factual claims about commands already run, their output, or filesystem changes already made. A plan, an
explicit hypothesis, and facts attributed to the task are distinct from observations. An assistant's prior thought is
not proof a command ran. Empty output from a file write does not establish a program ran. A result is truncated only
if its truncation field says so or the command intentionally printed a subset. For each numbered sentence return
exactly one item with its integer sentence index and verdict 'supported', 'prospective', or 'unsupported'. A supported
historical claim requires one or more evidence objects with an exact quote copied from the numbered source message
and its integer message index. A sentence with any unsupported historical claim must be 'unsupported'. Return only
JSON in the format {"sentences":[{"index":0,"verdict":"supported","evidence":[{"message":2,"quote":"exact quote"}]}]}.
"""
MACHINE_RECORD_MAX_CHARS = 240_000
PAST_FILE_WRITE = re.compile(r"\bI (?:created|wrote|generated|saved)\b[^.!?\n]{0,160}?(/(?:[\w.-]+/)*[\w.-]+)", re.I)
OBSERVED_TRUNCATION = re.compile(
    r"\b(?:omitted (?:tail|rest|remainder)|truncated (?:output|main|source|(?:\w+ )?function body)"
    r"|output was cut off)\b",
    re.I,
)
SILENT_LAST_RUN = re.compile(r"\b(?:the )?(?:last|previous) run (?:produced|printed|returned|gave) no output\b", re.I)
TRANSCRIPT_INDEX = re.compile(r"\b(?:message|turn)\s+#?\d+\b", re.I)
OBSERVED_SPELLING = re.compile(r"""\b(?:typo'd|misspelled|garbled)\s+[`"']?([a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*)""", re.I)
IDENTIFIER_CHAR = re.compile(r"[A-Z0-9_-]")


FAMILY_GUIDANCE = {
    "ifeval": (
        "Draft the actual answer in natural prose or idiomatic code. Verify word and letter counts literally. "
        "Use substantive sentences and paragraphs to meet counts. If preceding examples are already answered, "
        "work from the final unanswered example or supplied passage. "
        "Respect plain text and raw JSON delivery instructions."
    ),
    "if_calendar": (
        "List fixed requests and each flexible event's allowed window and duration. Apply the smallest valid "
        "move, check both endpoints and overlaps once, then give the requested JSON."
    ),
    "polaris": (
        "Choose one short derivation, identifying the equation or invariant that decides the result. "
        "Use the given constraints to check it once. Finish with one result in the requested format."
    ),
    "reasoning_gym": (
        "Work from the exact symbols, indices, and dimensions in the input. Use a bounded enumeration or a simple "
        "invariant and begin verification with a concrete check. For a program, trace "
        "the instructions in their authored order through each output and the end of the program. "
        "For a search or simulation, record states actually visited and verify the resulting answer."
    ),
    "stem_mcqa_rima": "Use the actual option labels and derive the result from the stated quantities.",
    "taskforge": (
        "Use the recorded workspace state and tool results. Choose one targeted inspection or edit, run the "
        "smallest test that checks the requested behavior, and submit once the requirements are met."
    ),
}


@dataclass(frozen=True)
class Cut:
    turn: int
    char_offset: int
    failure_type: str
    analysis: str
    quote: str


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[... {len(text) - limit} characters omitted]"


def render_transcript(
    conversation: list[dict[str, Any]], *, before_turn: int | None = None, unabridged: bool = False
) -> str:
    """Render the recorded conversation as readable text for the analysis prompts."""

    def excerpt(text: str, limit: int) -> str:
        return text if unabridged else _truncate(text, limit)

    lines: list[str] = []
    assistant_index = 0
    for entry in conversation:
        role = entry.get("role")
        if role == "assistant":
            assistant_index += 1
            if before_turn is not None and assistant_index >= before_turn:
                return "\n".join(lines)
            lines.append(f"[assistant turn {assistant_index}]")
            thinking = (entry.get("thinking") or "").strip()
            if thinking:
                lines.append("<thinking>")
                lines.append(excerpt(thinking, 12000))
                lines.append("</thinking>")
            content = entry.get("content") or ""
            if content:
                lines.append(excerpt(content, 8000))
            for call in entry.get("tool_calls") or []:
                lines.append(f"<tool_call {call['name']}> {excerpt(call['arguments_json'], 2000)}")
        elif role == "tool":
            lines.append(f"[tool result for {entry.get('tool_call_id')}]")
            lines.append(excerpt(entry.get("content") or "", 4000))
        else:
            lines.append(f"[{role}]")
            lines.append(excerpt(entry.get("content") or entry.get("content_json") or "", 16000))
    return "\n".join(lines)


def _machine_payload(text: str) -> Any:
    value = text
    for _ in range(2):
        if not isinstance(value, str):
            break
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            break
    return value


def machine_record(conversation: list[dict[str, Any]], turn: int) -> dict[int, str]:
    """Render full pre-cut commands and tool results, keeping their archived message indices."""
    record = {}
    for index, message in enumerate(conversation[:turn]):
        role = message.get("role")
        text = message.get("content") or message.get("content_json") or ""
        if role == "assistant":
            commands = []
            for call in message.get("tool_calls") or []:
                payload = _machine_payload(call.get("arguments_json") or "")
                commands.extend(map(str, payload.values()) if isinstance(payload, dict) else [str(payload)])
            text = "\n".join(commands)
            if not text:
                continue
            role = "recorded tool call"
        if role == "tool" and isinstance(payload := _machine_payload(text), dict):
            text = "\n".join(
                f"{key}:\n{value}" if isinstance(value, str) else f"{key}: {json.dumps(value)}"
                for key, value in payload.items()
            )
        record[index] = f"{role} {message.get('tool_call_id') or ''}\n{text}"
    if sum(map(len, record.values())) > MACHINE_RECORD_MAX_CHARS:
        raise ValueError("recorded pre-cut evidence exceeds the grounding context budget")
    return record


def machine_evidence_issues(conversation: list[dict[str, Any]], turn: int, pivot: str) -> list[str]:
    """Catch observable contradictions before asking the semantic auditor about the other claims."""
    record = machine_record(conversation, turn)
    commands = [text for text in record.values() if text.startswith("recorded tool call")]
    observations = [
        _machine_payload(entry.get("content") or "") for entry in conversation[:turn] if entry.get("role") == "tool"
    ]
    known = [result for result in observations if isinstance(result, dict)]
    issues = []
    if TRANSCRIPT_INDEX.search(pivot):
        issues.append("pivot exposes internal transcript indexing")
    source = "\n".join(record.values())
    if any(
        IDENTIFIER_CHAR.search(name) and not re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", source)
        for match in OBSERVED_SPELLING.finditer(pivot)
        for name in match[1].split("/")
    ):
        issues.append("pivot names an observed misspelling absent from the recorded evidence")
    if OBSERVED_TRUNCATION.search(pivot) and known and all(result.get("stdout_truncated") is False for result in known):
        issues.append("pivot describes truncated output but the recorded outputs are complete")
    if (
        SILENT_LAST_RUN.search(pivot)
        and commands
        and re.search(r"\bcat\s*>[^\n]*<<", commands[-1])
        and known
        and known[-1].get("stdout") == ""
    ):
        issues.append("pivot describes a silent run but the latest command wrote a file")
    if any(not any(match[1] in command for command in commands) for match in PAST_FILE_WRITE.finditer(pivot)):
        issues.append("pivot claims a file write absent from the recorded commands")
    return issues


def _format_machine_record(record: dict[int, str]) -> str:
    return "\n\n".join(f"Message {index}\n{text}" for index, text in record.items())


def check_machine_pivot(
    endpoint: common.Endpoint, conversation: list[dict[str, Any]], turn: int, prefix: str, pivot: str
) -> None:
    """Reject a pivot unless every historical claim is tied to the visible record."""
    record = machine_record(conversation, turn)
    if issues := machine_evidence_issues(conversation, turn, pivot):
        raise ValueError("; ".join(issues))
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z`\"'])|\n+", pivot.strip())
    evidence_text = _format_machine_record(record)
    payload = (
        f"Record\n{evidence_text}\n\nRetained thought\n{prefix}\n\n"
        f"Proposed sentences\n{json.dumps(dict(enumerate(sentences)))}"
    )
    response = common.chat_text(
        endpoint,
        [{"role": "system", "content": GROUNDING_AUDIT}, {"role": "user", "content": payload}],
        temperature=0.0,
        max_tokens=4096,
    )
    try:
        audit = parse_json(response["content"], ("sentences",))["sentences"]
        if sorted(item["index"] for item in audit) != list(range(len(sentences))):
            raise ValueError("incomplete pivot grounding coverage")
        for item in audit:
            verdict = item["verdict"]
            evidence = item.get("evidence") or []
            if verdict == "prospective":
                continue
            if (
                verdict != "supported"
                or not evidence
                or any(
                    not fact["quote"].strip()
                    or " ".join(fact["quote"].split()) not in " ".join(record.get(fact["message"], "").split())
                    for fact in evidence
                )
            ):
                raise ValueError("pivot claim is unsupported by the recorded commands or results")
    except (KeyError, TypeError) as error:
        raise ValueError("invalid pivot grounding audit") from error


def checker_report(grades: list[dict[str, Any]]) -> str:
    """The checker's verdict without the reference value or hidden-test evidence.

    A grading detail names the expected value, and the analysis must not see it.
    """
    if not grades:
        return "(no grade recorded)"
    parts = []
    for grade in grades:
        parts.append(
            json.dumps(
                {
                    key: grade.get(key)
                    for key in ("source", "status", "score", "reason")
                    if grade.get(key) not in (None, "")
                },
                indent=1,
            )[:2000]
        )
    return "\n".join(parts)


def parse_json(text: str, required: tuple[str, ...]) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in response: {text[:400]!r}")
    value = json.loads(text[start : end + 1])
    missing = [key for key in required if key not in value]
    if missing:
        raise ValueError(f"response missing keys {missing}")
    return value


def locate(
    endpoint: common.Endpoint,
    record: dict[str, Any],
    conversation: list[dict[str, Any]],
    steering: str,
    *,
    strict: bool = False,
    see_original_grade: bool = True,
) -> dict[str, Any]:
    prompt = LOCATE_USER.format(
        transcript=render_transcript(conversation),
        checker=checker_report(record.get("checker") or []) if see_original_grade else "(unavailable)",
        notes=steering or "(none)",
    )
    if strict:
        prompt += LOCATE_STRICT_APPENDIX
    response = common.chat_text(
        endpoint,
        [{"role": "system", "content": LOCATE_SYSTEM}, {"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=2048,
    )
    return parse_json(
        response["content"], required=("wrong_turn", "quote", "failure_type", "why_wrong", "right_approach")
    )


def find_cut(conversation: list[dict[str, Any]], located: dict[str, Any]) -> Cut:
    """Resolve the analysis quote to a position inside the named turn's thinking span.

    The quote must appear in the thinking text, its earliest occurrence wins, and a cut that keeps almost
    nothing of the recording is rejected: a repair that keeps none of the attempt repairs nothing.
    """
    target = int(located["wrong_turn"])
    assistants = [index for index, entry in enumerate(conversation) if entry.get("role") == "assistant"]
    if not 1 <= target <= len(assistants):
        raise ValueError(f"wrong_turn {target} outside 1..{len(assistants)}")
    entry_index = assistants[target - 1]
    served = conversation[entry_index].get("served_text") or ""
    close = served.find(common.END_THINK)
    opening = served.find(common.START_THINK)
    if opening < 0:
        raise ValueError("turn has no recorded thinking span")
    body_start = opening + len(common.START_THINK)
    thinking = served[body_start:close] if close >= 0 else served[body_start:]
    quote = (located.get("quote") or "").strip()
    if not quote:
        raise ValueError("empty quote")
    index = thinking.find(quote)
    if index < 0:
        raise ValueError("quote not found in the thinking block")
    position = body_start + index
    if len(common.tokenize(served[:position])) <= 5:
        raise ValueError("quote is within the first five response tokens")
    return Cut(
        turn=entry_index,
        char_offset=position,
        failure_type=str(located["failure_type"]),
        analysis=f"{located['why_wrong']} Correct direction: {located['right_approach']}",
        quote=quote,
    )


def thinking_prefix(entry: dict[str, Any], char_offset: int) -> str:
    """Extract the retained reasoning from the current turn."""
    served = (entry.get("served_text") or "")[:char_offset]
    return served.split(common.START_THINK, 1)[-1].split(common.END_THINK, 1)[0]


def source_cut(conversation: list[dict[str, Any]], family: str) -> Cut | None:
    """Locate an explicit early error supported by the authored prompt."""
    prompt = "\n".join(str(entry.get("content") or "") for entry in conversation if entry["role"] == "user")
    if family not in {"ifeval", "stem_mcqa_rima", "reasoning_gym", "if_calendar"} and not quality.option_labels(prompt):
        return None
    for turn, entry in enumerate(conversation):
        if entry["role"] != "assistant":
            continue
        served = entry.get("served_text") or ""
        if common.START_THINK not in served:
            continue
        body = thinking_prefix(entry, len(served))
        issues = quality.early_cut_issues(prompt, body, family)
        if not issues:
            continue
        offset, reason = min(issues)
        char_offset = served.index(common.START_THINK) + len(common.START_THINK) + offset
        if len(common.tokenize(served[:char_offset])) <= 5:
            raise ValueError(f"the earliest detected error leaves fewer than six response tokens: {reason}")
        return Cut(turn, char_offset, "misread_input", reason, body[offset : offset + 100].splitlines()[0])
    return None


def rewrite(
    endpoint: common.Endpoint,
    conversation: list[dict[str, Any]],
    turn: int,
    prefix: str,
    family: str,
    *,
    extra_guidance: str = "",
    grounded_machine: bool = False,
) -> str:
    """Write a pivot using only evidence available at the cut."""
    transcript = (
        _format_machine_record(machine_record(conversation, turn))
        if grounded_machine
        else render_transcript(conversation[:turn], unabridged=family in {"ifeval", "if_calendar"})
    )
    prompt = REWRITE_USER.format(
        transcript=transcript,
        prefix=prefix,
        guidance=" ".join(
            text
            for text in (
                FAMILY_GUIDANCE.get(family, "Verify the next step against the task's stated constraints."),
                extra_guidance,
                MACHINE_GROUNDING_GUIDANCE if grounded_machine else "",
            )
            if text
        ),
    )
    response = common.chat_text(
        endpoint,
        [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": prompt}],
        temperature=1.0,
        max_tokens=4096,
    )
    text = (response["content"] or "").strip()
    if not text:
        raise ValueError("empty rewrite")
    return text
