# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair the published alea-web-svg cohort: restore dropped prompts and state the answer contracts.

The published #155 cohort keeps a chat-framed upstream row's system preamble and drops the user
turn that follows it, so 951 tasks ask nothing while their grader still holds a private reference.
The pinned upstream rows carry those prompts, so reading a cohort row back with :func:`read_task`
rebuilds the conversation from them by task id, keeping the system preamble and the user question
and never the upstream assistant turn, which is a reference answer.

Two graders demanded an answer form the cohort never stated. The numeric grader reads the sole
numeric literal on the reply's final line, so a numeric task's answer format now says so. The
structured reference holds SVG path data with a space between every command and coordinate, so a
structured task compares a ``"d"`` value by its commands and coordinates rather than by its
spelling, and its prompt says how to write one. One judge's reference contradicts rounded-rect
geometry and is corrected to the answer the drawing supports.
"""

import re
from functools import lru_cache

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from taskcompendium.models import (
    ConversationEvent,
    ConversationInput,
    PlainText,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)
from verifyit.json_comparison import StringPolicy

UPSTREAM_REPO = "alea-institute/alea-web-svg"
UPSTREAM_PIN = "f09291b2fc865ffaab910faa1ca96d64dbd18d4d"
UPSTREAM_FILE = "data/train-00000-of-00001.parquet"
SOURCE_PREFIX = "alea_institute_alea_web_svg:"
TURN = re.compile(
    r"<\|(?P<role>system|user|assistant)\|>\n?(?P<content>.*?)(?=<\|(?:eot|system|user|assistant)\|>|\Z)",
    re.DOTALL,
)
FRAMED = "<|start|>"
NUMERIC_ANSWER_INSTRUCTION = "End your reply with a final line that holds only the number."
PATH_ANSWER_INSTRUCTION = (
    'Write every "d" value with a space between each command letter and each number, as in "M 33 59 L 274 29 Z".'
)
CORRECTED_JUDGE_REFERENCE = (
    "No closed shape contains (97, 86): the point falls outside the rounded corner of the second "
    "<rect> in the translated group, and every other closed shape lies elsewhere on the canvas."
)
JUDGE_REFERENCE_REPAIRS = {"alea_institute_alea_web_svg:web_svg-fa0978fb18c7b26d": (CORRECTED_JUDGE_REFERENCE,)}
NUMERIC = "numeric"
STRUCTURED_EXACT = "structured_exact"


def chat_turns(text: str) -> tuple[tuple[str, str], ...]:
    """The chat turns an upstream row carries; an unframed row is one user turn."""
    if FRAMED not in text:
        return (("user", text),)
    return tuple((match.group("role"), match.group("content").strip()) for match in TURN.finditer(text))


def dropped_prompt(events: tuple[ConversationEvent, ...]) -> bool:
    """Whether a published conversation is only the chat framing of a preamble."""
    return (
        len(events) == 1
        and isinstance(events[0], TextMessage)
        and events[0].role == "user"
        and events[0].content.startswith(FRAMED)
        and "<|user|>" not in events[0].content
    )


def prompt_events(turns: tuple[tuple[str, str], ...]) -> tuple[TextMessage, ...]:
    """The model-visible turns of an upstream row: its preamble and its question, never its reply."""
    events = tuple(TextMessage(role=role, content=content) for role, content in turns if role in ("system", "user"))
    events = tuple(event for event in events if event.content.strip())
    if not any(event.role == "user" for event in events):
        raise ValueError("an upstream row without a user turn cannot supply a prompt")
    return events


@lru_cache(maxsize=1)
def upstream_turns() -> dict[str, tuple[tuple[str, str], ...]]:
    """The pinned upstream rows' chat turns, keyed by upstream id."""
    local = hf_hub_download(repo_id=UPSTREAM_REPO, repo_type="dataset", filename=UPSTREAM_FILE, revision=UPSTREAM_PIN)
    table = pq.read_table(local, columns=["id", "text"])
    return {row["id"]: chat_turns(row["text"]) for row in table.to_pylist()}


def with_path_instruction(events: tuple[ConversationEvent, ...]) -> tuple[ConversationEvent, ...]:
    """Append the path-data rule to a structured task's question once."""
    last = events[-1]
    if not isinstance(last, TextMessage) or PATH_ANSWER_INSTRUCTION in last.content:
        return events
    return (*events[:-1], TextMessage(role=last.role, content=f"{last.content}\n\n{PATH_ANSWER_INSTRUCTION}"))


def repaired_task(task: TaskSpec, upstream: tuple[tuple[str, str], ...] | None) -> TaskSpec:
    """Apply the prompt, answer-form and comparison repairs one published cohort row needs."""
    dropped = dropped_prompt(task.context.events)
    if dropped and upstream is None:
        raise ValueError(f"{task.id}: the pinned upstream row that holds this task's prompt is missing")
    events = prompt_events(upstream) if dropped and upstream is not None else task.context.events
    grader = task.grader
    answer_format = task.answer_format
    if isinstance(grader, VerifyitGrader) and grader.mode == NUMERIC:
        answer_format = PlainText(instruction=NUMERIC_ANSWER_INSTRUCTION)
    if isinstance(grader, VerifyitGrader) and grader.mode == STRUCTURED_EXACT:
        grader = VerifyitGrader(
            mode=grader.mode,
            parameters={**grader.parameters, "string_policy": StringPolicy.SVG_PATH.value},
            placement=grader.placement,
        )
        events = with_path_instruction(events)
    if task.id in JUDGE_REFERENCE_REPAIRS:
        if not isinstance(grader, VerifyitGrader) or grader.mode != "judge":
            raise ValueError(f"{task.id}: the corrected reference belongs to a judge task")
        grader = VerifyitGrader(
            mode=grader.mode,
            parameters={**grader.parameters, "references": list(JUDGE_REFERENCE_REPAIRS[task.id])},
            placement=grader.placement,
        )
    return task.model_copy(
        update={"context": ConversationInput(events=events), "answer_format": answer_format, "grader": grader}
    )


def read_task(spec_text: str) -> TaskSpec:
    """Read one published alea-web-svg task and repair it."""
    task = TaskSpec.model_validate_json(spec_text)
    if not dropped_prompt(task.context.events):
        return repaired_task(task, None)
    return repaired_task(task, upstream_turns().get(task.id.removeprefix(SOURCE_PREFIX)))
