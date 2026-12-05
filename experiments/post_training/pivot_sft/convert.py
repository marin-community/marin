# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert rebuilt PivotRL teacher trajectories into chat SFT documents.

The pivot reconstruction stores one row per assistant turn, in the Responses-API layout (SWE and
tool-call sources) or the Terminus-2 layout (terminal source). This script keeps, for
each trajectory and branch, the row with the longest history, appends that row's teacher action,
and writes one document with canonical OpenAI ``messages``, the tool definitions as
``chat_template_kwargs``, and ``text``: the conversation rendered with the Marin chat template, as
the Datakit SFT stores hold it.

A trajectory is dropped when any of its turns is defective, because a defective turn stays in the
context of every later turn:

- Terminus-2 turns that are empty, hold no JSON object, hold unparseable JSON, or send no
  non-whitespace keystrokes without setting ``task_complete``;
- tool-call turns that call an unadvertised tool, pass arguments that are not a JSON object, or
  consist only of an empty message.

Run locally against a directory of ``candidates-*.jsonl.zst`` shards::

    python -m experiments.post_training.pivot_sft.convert \
        --source terminal --input <shards dir> --output <dir or s3 prefix>
"""

import argparse
import collections
import dataclasses
import io
import json
import logging
from collections.abc import Iterator
from enum import StrEnum
from typing import Any

import zstandard
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE
from transformers.utils.chat_template_utils import render_jinja_template
from zephyr.writers import write_jsonl_file

logger = logging.getLogger(__name__)

ROWS_PER_SHARD = 500


class Source(StrEnum):
    SWE = "swe"
    TERMINAL = "terminal"
    TOOLCALL = "toolcall"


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


def terminal_document(row: dict[str, Any]) -> tuple[dict[str, Any], list[Defect]]:
    messages = [{"role": item["role"], "content": item["content"]} for item in row["responses_create_params"]["input"]]
    messages.append({"role": "assistant", "content": row["expected_answer"]})
    defects = [
        defect
        for message in messages
        if message["role"] == "assistant" and (defect := terminus_defect(message["content"])) is not None
    ]
    return {"messages": messages, "chat_template_kwargs": {"enable_thinking": False}}, defects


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
        is_assistant = kind in ("reasoning", "function_call") or (kind == "message" and item.get("role") != "user")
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
    for message in messages:
        if message["role"] == "assistant" and not message["reasoning_content"]:
            del message["reasoning_content"]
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


def responses_document(row: dict[str, Any]) -> tuple[dict[str, Any], list[Defect]]:
    params = row["responses_create_params"]
    tools = _tool_definitions(params)
    # Every history ends on a user message or tool output, so the teacher action is its own turn.
    messages = _fold_turns([*params["input"], row["expected_action"]])
    defects = _tool_turn_defects(messages, {tool["function"]["name"] for tool in tools})
    enable_thinking = any(message.get("reasoning_content") for message in messages)
    return {"messages": messages, "chat_template_kwargs": {"tools": tools, "enable_thinking": enable_thinking}}, defects


def render_text(document: dict[str, Any]) -> str:
    """Render a document as Marin chat text without BOS, the form the Datakit SFT stores tokenize."""
    rendered, _ = render_jinja_template(
        conversations=[document["messages"]],
        chat_template=MARIN_CHAT_TEMPLATE,
        bos_token="",
        **document["chat_template_kwargs"],
    )
    return rendered[0]


@dataclasses.dataclass(frozen=True)
class ConversionStats:
    source: str
    histories: int
    dropped: int
    kept: int
    defective_turns_in_dropped: dict[str, int]
    assistant_turns_kept: int


def convert(source: Source, rows: Iterator[dict[str, Any]]) -> tuple[list[dict[str, Any]], ConversionStats]:
    """Return the kept documents and counts of histories, drops, and defective turns."""
    build = terminal_document if source == Source.TERMINAL else responses_document
    documents: list[dict[str, Any]] = []
    defect_turns: collections.Counter[str] = collections.Counter()
    histories = dropped = 0
    for row in longest_histories(rows):
        histories += 1
        document, defects = build(row)
        if defects:
            dropped += 1
            defect_turns.update(defects)
            continue
        provenance = row["pivot_reconstruction"]
        document["id"] = f"{provenance['component']}/{provenance['trajectory_key']}/{provenance['history_index']}"
        document["text"] = render_text(document)
        documents.append(document)
    stats = ConversionStats(
        source=source.value,
        histories=histories,
        dropped=dropped,
        kept=len(documents),
        defective_turns_in_dropped=dict(defect_turns),
        assistant_turns_kept=sum(
            message["role"] == "assistant" for document in documents for message in document["messages"]
        ),
    )
    return documents, stats


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Source, choices=list(Source), required=True)
    parser.add_argument("--input", required=True, help="Directory of candidates-*.jsonl.zst shards.")
    parser.add_argument("--output", required=True, help="Directory or object-store prefix for this source.")
    args = parser.parse_args()

    documents, stats = convert(args.source, read_rows(StoragePath(args.input)))
    output = StoragePath(args.output)
    output.mkdirs()
    for shard, start in enumerate(range(0, len(documents), ROWS_PER_SHARD)):
        write_jsonl_file(documents[start : start + ROWS_PER_SHARD], str(output / f"train-{shard:05d}.jsonl.gz"))
    (output / "stats.json").write_text(json.dumps(dataclasses.asdict(stats), indent=2, sort_keys=True) + "\n")
    logger.info("%s", stats)


if __name__ == "__main__":
    main()
