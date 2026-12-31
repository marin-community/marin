# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair the published alea-web-svg cohort: restore dropped prompts and state the answer contracts.

The published #155 cohort keeps a chat-framed upstream row's system preamble and drops the user
turn that follows it, so 1,858 tasks ask nothing while their grader still holds a private
reference. The pinned upstream rows carry those prompts, so reading a cohort row back with
:func:`read_task` rebuilds the conversation from them by task id, keeping the system preamble and
the user question and never the upstream assistant turn, which is a reference answer.

Two graders demanded an answer form the cohort never stated. The numeric grader reads the sole
numeric literal on the reply's final line, so a numeric task's answer format now says so. A
structured task's reference holds SVG path data with a space between every command and coordinate,
so the task compares a ``"d"`` value as letter and number runs rather than as its spelling, and its
prompt says how to write one. One judge's reference contradicts rounded-rect geometry and is
corrected to the answer the drawing supports.
"""

import re
from functools import lru_cache

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from taskcompendium.models import (
    AnswerFormat,
    ConversationEvent,
    ConversationInput,
    Grader,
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
PATH_KEYS = ("d",)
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
CORRECTED_JUDGE_REFERENCE_TASK = f"{SOURCE_PREFIX}web_svg-fa0978fb18c7b26d"
NUMERIC = "numeric"
STRUCTURED_EXACT = "structured_exact"
JUDGE = "judge"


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


def restored_events(task: TaskSpec, upstream: tuple[tuple[str, str], ...] | None) -> tuple[ConversationEvent, ...]:
    """A task's published conversation, rebuilt from its upstream row when the publish dropped it."""
    if not dropped_prompt(task.context.events):
        return task.context.events
    if upstream is None:
        raise ValueError(f"{task.id}: the pinned upstream row that holds this task's prompt is missing")
    return prompt_events(upstream)


def with_path_instruction(events: tuple[ConversationEvent, ...]) -> tuple[ConversationEvent, ...]:
    """Append the path-data rule to a structured task's question once."""
    last = events[-1]
    if not isinstance(last, TextMessage) or PATH_ANSWER_INSTRUCTION in last.content:
        return events
    return (*events[:-1], TextMessage(role=last.role, content=f"{last.content}\n\n{PATH_ANSWER_INSTRUCTION}"))


def repaired_answer_format(grader: Grader, answer_format: AnswerFormat) -> AnswerFormat:
    """State the final-line form an in-process numeric grader reads."""
    if isinstance(grader, VerifyitGrader) and grader.mode == NUMERIC:
        return PlainText(instruction=NUMERIC_ANSWER_INSTRUCTION)
    return answer_format


def repaired_grader(grader: Grader, task_id: str) -> Grader:
    """Compare a structured task's path data as tokens and correct the one contradicted reference."""
    if not isinstance(grader, VerifyitGrader):
        return grader
    if grader.mode == STRUCTURED_EXACT:
        return VerifyitGrader(
            mode=grader.mode,
            parameters={
                **grader.parameters,
                "string_policy": StringPolicy.TOKEN_SPELLING.value,
                "string_policy_keys": list(PATH_KEYS),
            },
            placement=grader.placement,
        )
    if task_id == CORRECTED_JUDGE_REFERENCE_TASK:
        if grader.mode != JUDGE:
            raise ValueError(f"{task_id}: the corrected reference belongs to a judge task")
        return VerifyitGrader(
            mode=grader.mode,
            parameters={**grader.parameters, "references": [CORRECTED_JUDGE_REFERENCE]},
            placement=grader.placement,
        )
    return grader


def repaired_task(task: TaskSpec, upstream: tuple[tuple[str, str], ...] | None) -> TaskSpec:
    """Apply the prompt, answer-form and comparison repairs one published cohort row needs."""
    events = restored_events(task, upstream)
    grader = repaired_grader(task.grader, task.id)
    if isinstance(grader, VerifyitGrader) and grader.mode == STRUCTURED_EXACT:
        events = with_path_instruction(events)
    return task.model_copy(
        update={
            "context": ConversationInput(events=events),
            "answer_format": repaired_answer_format(task.grader, task.answer_format),
            "grader": grader,
        }
    )


def read_task(spec_text: str) -> TaskSpec:
    """Read one published alea-web-svg task and repair it."""
    task = TaskSpec.model_validate_json(spec_text)
    if not dropped_prompt(task.context.events):
        return repaired_task(task, None)
    return repaired_task(task, upstream_turns().get(task.id.removeprefix(SOURCE_PREFIX)))
