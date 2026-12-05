# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert rebuilt PivotRL teacher trajectories into Datakit chat SFT sources.

The pivot reconstruction stores one row per assistant turn, in the Responses-API layout (SWE and
tool-call sources) or the Terminus-2 layout (terminal source). For each trajectory and branch this
keeps the row with the longest history, appends that row's teacher action, and emits one OpenAI-style
conversation through Datakit's chat path: ``checked_openai_chat_document``, then
``normalize_chat_step`` and ``render_chat_step``. Terminal turns first go through
``terminus_protocol_messages``, as the Terminus sources in the SFT mix do.

A trajectory is dropped when any of its turns is defective, because a defective turn stays in the
context of every later turn:

- Terminus-2 turns that are empty, hold no JSON object, hold unparseable JSON, or send no
  non-whitespace keystrokes without setting ``task_complete``;
- tool-call turns that call an unadvertised tool, pass arguments that are not a JSON object, or
  consist only of an empty message.

Datakit also quarantines conversations whose text holds chat control or reasoning tokens.

Build the three rendered sources::

    python -m experiments.post_training.pivot_sft.convert
"""

import collections
import dataclasses
import io
import json
import logging
from collections.abc import Iterator
from enum import StrEnum
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard
from marin.datakit.chat_normalize import CHAT_SCHEMA, normalize_chat_step
from marin.datakit.chat_render import render_chat_step
from marin.datakit.download.rollout_transforms import checked_openai_chat_document
from marin.datakit.download.terminus import TerminusParseMode, ThinkTokens, terminus_protocol_messages
from marin.execution.step_runner import StepRunner
from marin.execution.step_spec import StepSpec
from rigging.filesystem.storage_path import StoragePath
from rigging.log_setup import configure_logging

logger = logging.getLogger(__name__)

RECONSTRUCTION = "s3://marin-us-east-02a/experiments/pivot-reconstruction/2026-12-03"
# GLM-5.1, the Terminus-2 teacher, delimits reasoning like the Terminus sources already in the mix.
TERMINUS_THINK_TOKENS = ThinkTokens("<think>", "</think>")


class Source(StrEnum):
    SWE = "swe"
    TERMINAL = "terminal"
    TOOLCALL = "toolcall"


@dataclasses.dataclass(frozen=True)
class SourceSpec:
    dataset: str
    shards: str


SOURCES = {
    Source.SWE: SourceSpec("nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1", "swe_pivot_v1/swe_pivot_v1"),
    Source.TERMINAL: SourceSpec("nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1", "terminal_pivot_v1/terminal_pivot_v1"),
    Source.TOOLCALL: SourceSpec(
        "nvidia/Nemotron-RL-Ultra-Training-Blends",
        "ultra_blends/ultra_sft_step3200_toolcall_schema",
    ),
}


# ``None`` is a plain role message (system or user).
RESPONSES_ITEM_TYPES = frozenset({None, "message", "reasoning", "function_call", "function_call_output"})


class Defect(StrEnum):
    EMPTY = "empty_turn"
    NO_JSON = "no_json"
    UNPARSEABLE_JSON = "unparseable_json"
    WAIT_ONLY = "wait_only"
    BAD_TOOL_CALL = "bad_tool_call"


def read_rows(directory: StoragePath) -> Iterator[dict[str, Any]]:
    for shard in sorted((directory / "candidates-*.jsonl.zst").glob(), key=str):
        with shard.open("rb") as raw:
            for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8"):
                yield json.loads(line)


def longest_histories(rows: Iterator[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the row with the most turns for each trajectory and branch."""
    longest: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        provenance = row["pivot_reconstruction"]
        key = (provenance["trajectory_key"], provenance["history_index"])
        if key not in longest or provenance["turn_index"] > longest[key]["pivot_reconstruction"]["turn_index"]:
            longest[key] = row
    return [longest[key] for key in sorted(longest)]


def terminus_defect(content: str) -> Defect | None:
    """Classify a Terminus-2 assistant turn; ``None`` means usable."""
    if not content.strip():
        return Defect.EMPTY
    start = content.find("{")
    if start < 0:
        return Defect.NO_JSON
    try:
        action, _ = json.JSONDecoder().raw_decode(content, start)
    except json.JSONDecodeError:
        return Defect.UNPARSEABLE_JSON
    if not isinstance(action, dict):
        return Defect.UNPARSEABLE_JSON
    if action.get("task_complete") is True:
        return None
    commands = action.get("commands") or []
    if not isinstance(commands, list):
        return Defect.UNPARSEABLE_JSON
    # Whitespace-only keystrokes (a bare Enter) also only wait for the terminal.
    if not any(isinstance(command, dict) and str(command.get("keystrokes") or "").strip() for command in commands):
        return Defect.WAIT_ONLY
    return None


@dataclasses.dataclass(frozen=True)
class Conversation:
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    defects: list[Defect]


def terminal_conversation(row: dict[str, Any]) -> Conversation:
    messages = [{"role": item["role"], "content": item["content"]} for item in row["responses_create_params"]["input"]]
    messages.append({"role": "assistant", "content": row["expected_answer"]})
    defects = [
        defect
        for message in messages
        if message["role"] == "assistant" and (defect := terminus_defect(message["content"])) is not None
    ]
    return Conversation(messages, [], defects)


def _message_text(item: dict[str, Any]) -> str:
    content = item["content"]
    if isinstance(content, str):
        return content
    return "".join(part["text"] for part in content)


def _tool_call(item: dict[str, Any]) -> dict[str, Any]:
    call = {"type": "function", "function": {"name": item["name"], "arguments": item["arguments"]}}
    if item.get("call_id"):
        call["id"] = item["call_id"]
    return call


def _bad_call(call: dict[str, Any], tool_names: set[str]) -> bool:
    function = call["function"]
    if function["name"] not in tool_names:
        return True
    try:
        return not isinstance(json.loads(function["arguments"]), dict)
    except json.JSONDecodeError:
        return True


def _tool_definitions(params: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool["parameters"],
            },
        }
        for tool in params.get("tools") or []
    ]


def _fold_turns(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold Responses-API items into chat messages, one assistant message per turn."""
    messages: list[dict[str, Any]] = []
    turn: dict[str, Any] | None = None
    for item in items:
        kind = item.get("type")
        if kind not in RESPONSES_ITEM_TYPES:
            raise ValueError(f"Unexpected Responses item type {kind!r}")
        # Assistant messages sometimes omit their role; system and user turns are untyped role messages.
        is_assistant = kind in ("reasoning", "function_call") or (
            kind == "message" and item.get("role", "assistant") == "assistant"
        )
        if not is_assistant:
            turn = None
            if kind == "function_call_output":
                messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]})
            else:
                messages.append({"role": item["role"], "content": _message_text(item)})
            continue
        # Reasoning or text after text or calls starts the next turn; calls extend the open turn.
        if turn is None or (kind != "function_call" and (turn["content"] or turn["tool_calls"])):
            turn = {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": []}
            messages.append(turn)
        if kind == "reasoning":
            turn["reasoning_content"] += "".join(part["text"] for part in item.get("summary") or [])
        elif kind == "function_call":
            turn["tool_calls"].append(_tool_call(item))
        else:
            turn["content"] += _message_text(item)
    return messages


def _tool_turn_defects(messages: list[dict[str, Any]], tool_names: set[str]) -> list[Defect]:
    defects = []
    for message in messages:
        if message["role"] != "assistant":
            continue
        if any(_bad_call(call, tool_names) for call in message["tool_calls"]):
            defects.append(Defect.BAD_TOOL_CALL)
        elif not message["tool_calls"] and not message["content"].strip():
            defects.append(Defect.EMPTY)
    return defects


def responses_conversation(row: dict[str, Any]) -> Conversation:
    params = row["responses_create_params"]
    tools = _tool_definitions(params)
    # Every history ends on a user message or tool output, so the teacher action is its own turn.
    messages = _fold_turns([*params["input"], row["expected_action"]])
    return Conversation(messages, tools, _tool_turn_defects(messages, {tool["function"]["name"] for tool in tools}))


@dataclasses.dataclass(frozen=True)
class ConversionStats:
    source: str
    histories: int
    dropped: int
    defective_turns_in_dropped: dict[str, int]
    terminus_unparsed: int
    quarantined: int
    kept: int


def chat_documents(source: Source, rows: Iterator[dict[str, Any]]) -> tuple[list[dict[str, Any]], ConversionStats]:
    """Convert reconstruction rows into Datakit chat documents, one per trajectory and branch."""
    build = terminal_conversation if source == Source.TERMINAL else responses_conversation
    documents: list[dict[str, Any]] = []
    defect_turns: collections.Counter[str] = collections.Counter()
    histories = dropped = unparsed = quarantined = 0
    for row in longest_histories(rows):
        histories += 1
        conversation = build(row)
        if conversation.defects:
            dropped += 1
            defect_turns.update(conversation.defects)
            continue
        messages = conversation.messages
        if source == Source.TERMINAL:
            messages = terminus_protocol_messages(messages, TERMINUS_THINK_TOKENS, mode=TerminusParseMode.STRICT)
            if messages is None:
                unparsed += 1
                continue
        provenance = row["pivot_reconstruction"]
        metadata: dict[str, Any] = {
            "source_id": f"{provenance['component']}/{provenance['trajectory_key']}/{provenance['history_index']}"
        }
        if conversation.tools:
            metadata["chat_template_kwargs"] = {"tools": conversation.tools}
        converted = checked_openai_chat_document(
            messages, SOURCES[source].dataset, counter_prefix=f"pivot_sft/{source}", **metadata
        )
        quarantined += not converted
        documents.extend(converted)
    stats = ConversionStats(
        source=source.value,
        histories=histories,
        dropped=dropped,
        defective_turns_in_dropped=dict(defect_turns),
        terminus_unparsed=unparsed,
        quarantined=quarantined,
        kept=len(documents),
    )
    return documents, stats


def transform_chat(source: Source, input_path: str, output_path: str) -> None:
    documents, stats = chat_documents(source, read_rows(StoragePath(input_path)))
    logger.info("%s", stats)
    with (StoragePath(output_path) / "data-00000-of-00001.parquet").open("wb") as handle:
        pq.write_table(pa.Table.from_pylist(documents, schema=CHAT_SCHEMA), handle)


def pivot_sft_steps(source: Source) -> tuple[StepSpec, StepSpec, StepSpec]:
    """Return the processed, normalized and rendered chat steps for one pivot source."""
    input_path = f"{RECONSTRUCTION}/{SOURCES[source].shards}"
    processed = StepSpec(
        name=f"processed-chat/pivot-sft/{source}",
        fn=lambda output_path: transform_chat(source, input_path, output_path),
        hash_attrs={"version": "2026.12.05", "input_path": input_path, "think_tokens": TERMINUS_THINK_TOKENS},
    )
    normalized = normalize_chat_step(
        name=f"normalized-chat/pivot-sft/{source}", download=processed, file_extensions=(".parquet",)
    )
    return processed, normalized, render_chat_step(name=f"rendered/sft/pivot-sft/{source}", chat=normalized)


if __name__ == "__main__":
    configure_logging(logging.INFO)
    StepRunner().run([steps[-1] for steps in map(pivot_sft_steps, Source)])
