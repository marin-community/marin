# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert the teacher rollouts into Datakit's structured chat form, and check how Mochi renders them.

The conversion is the same one rollout sources use: an OpenAI-style conversation becomes canonical
Harmony messages (reasoning in the analysis channel, tool calls in the commentary channel), which is
what ``marin.datakit.chat_normalize`` consumes. Nothing here trains a model or changes a mix.
"""

import argparse
import json
import logging
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import jinja2
import pyarrow as pa
import pyarrow.parquet as pq
from marin.datakit.chat_normalize import CHAT_SCHEMA
from marin.datakit.download.rollout_transforms import openai_chat_document
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE

from experiments.mathtir_teacher_rollouts import assemble, common, records

logger = logging.getLogger(__name__)

SOURCE_NAME = "mathtir-teacher-rollouts-20261217"
COPY_BLOCK = 8 << 20
# The template marks trainable spans with a transformers-only tag, which renders no text.
RENDER_TEMPLATE = MARIN_CHAT_TEMPLATE.replace("{% generation %}", "").replace("{% endgeneration %}", "")
SOURCE_CHAT_SCHEMA = pa.schema(
    [
        *CHAT_SCHEMA,
        pa.field("teacher", pa.string()),
        pa.field("task_source", pa.string()),
        pa.field("task_id", pa.string()),
        pa.field("attempt", pa.int32()),
        pa.field("outcome", pa.string()),
        pa.field("stop_reason", pa.string()),
        pa.field("ended_on_length", pa.bool_()),
        pa.field("has_length_turn", pa.bool_()),
        pa.field("turns", pa.int32()),
        pa.field("tool_calls", pa.int32()),
        pa.field("completion_tokens", pa.int64()),
    ]
)


def graded_conversation(record: records.RolloutRecord) -> list[dict[str, Any]]:
    """The chat the grader read: the last conversation of the attempt that produced a turn."""
    conversations = [item for item in record.conversations if item["steps"]]
    if not conversations:
        raise ValueError("the attempt has no model turn")
    return list(conversations[-1]["messages"])


def outcome(record: records.RolloutRecord) -> str:
    if record.solved:
        return "solved"
    if record.grade_status == "graded":
        return "unsolved"
    return f"unverified:{record.grade_status}"


def chat_row(record: records.RolloutRecord) -> dict[str, Any]:
    """One rollout as a Harmony chat document with its provenance."""
    document = openai_chat_document(
        graded_conversation(record),
        SOURCE_NAME,
        source_id=f"{record.task_id}:{record.attempt}",
        teacher=common.MODEL_LOCATION,
        task_source=f"{common.SOURCE_REPO}@{common.SOURCE_REVISION}",
        task_id=record.task_id,
        attempt=record.attempt,
        outcome=outcome(record),
        stop_reason=record.stop_reason,
        ended_on_length=record.stop_reason in assemble.LENGTH_STOPS,
        has_length_turn=bool(assemble.LENGTH_STOPS & set(record.finish_reasons)),
        turns=record.turns,
        tool_calls=record.tool_calls,
        completion_tokens=record.completion_tokens,
        chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "max"},
    )
    assert document["source_id"] == f"{record.task_id}:{record.attempt}"
    return document


def openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rebuild the template's input from Harmony messages, so a render check reads the stored form."""
    rebuilt: list[dict[str, Any]] = []
    pending: list[str] = []
    calls = 0
    for message in messages:
        role = str(getattr(message["role"], "value", message["role"]))
        text = "".join(part["text"] for part in message.get("content") or [])
        channel = str(getattr(message.get("channel"), "value", message.get("channel")))
        recipient = str(message.get("recipient") or "")
        if role == "assistant" and channel == "analysis":
            rebuilt.append({"role": "assistant", "content": "", "reasoning_content": text})
        elif role == "assistant" and recipient.startswith("functions."):
            call = {
                "id": f"call_{calls}",
                "type": "function",
                "function": {"name": recipient.removeprefix("functions."), "arguments": text},
            }
            calls += 1
            pending.append(call["id"])
            if rebuilt and rebuilt[-1]["role"] == "assistant":
                rebuilt[-1].setdefault("tool_calls", []).append(call)
            else:
                rebuilt.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif role == "assistant":
            if rebuilt and rebuilt[-1]["role"] == "assistant" and not rebuilt[-1]["content"]:
                rebuilt[-1]["content"] = text
            else:
                rebuilt.append({"role": "assistant", "content": text})
        elif role == "tool":
            rebuilt.append({"role": "tool", "tool_call_id": pending.pop(0), "content": text})
        else:
            rebuilt.append({"role": role, "content": text})
    return rebuilt


def render_check(record: records.RolloutRecord) -> dict[str, Any]:
    """Render the converted chat through Mochi's template and report what reached the prompt."""
    document = chat_row(record)
    rendered = (
        jinja2.Template(RENDER_TEMPLATE)
        .render(
            messages=openai_messages(document["messages"]),
            tools=record.tool_definitions,
            bos_token="<|begin_of_text|>",
            add_generation_prompt=False,
        )
        .strip()
    )
    return {
        "task_id": record.task_id,
        "attempt": record.attempt,
        "chars": len(rendered),
        "reasoning": "<|start_think|>" in rendered and "<|end_think|>" in rendered,
        "tool_call": "<tool_call>" in rendered,
        "tool_response": "<tool_response" in rendered,
        "rendered": rendered,
    }


def convert(root: str, output: str | None, verify: int) -> dict[str, Any]:
    """Stream the rollouts through the Harmony conversion, writing the release in batches."""
    rejected: Counter = Counter()
    stray: list[records.RolloutRecord] = []
    checks: list[dict[str, Any]] = []
    url = None if output is None else f"{output.rstrip('/')}/chat/rollouts.parquet"
    writer: pq.ParquetWriter | None = None
    local: Path | None = None
    directory = tempfile.TemporaryDirectory(prefix="mathtir-convert-")
    rows = index = converted = 0
    try:
        if url is not None:
            local = Path(directory.name) / "chat.parquet"
        for record in assemble.iter_best(root):
            if not record.turns:
                continue
            try:
                document = chat_row(record)
            except (ValueError, UnicodeError) as error:
                rejected[f"{type(error).__name__}: {error}"] += 1
                continue
            converted += 1
            if verify and index % 137 == 0 and len(stray) < verify:
                stray.append(record)
            index += 1
            if url is None:
                continue
            table = pa.Table.from_pylist([document], schema=SOURCE_CHAT_SCHEMA)
            if writer is None:
                assert local is not None
                writer = pq.ParquetWriter(local, SOURCE_CHAT_SCHEMA, compression="zstd")
            writer.write_table(table)
            rows += 1
        if writer is not None:
            writer.close()
        size = 0
        if url is not None and local is not None:
            with local.open("rb") as handle, StoragePath(url).open("wb") as target:
                while block := handle.read(COPY_BLOCK):
                    target.write(block)
            size = local.stat().st_size
            logger.info("%s holds %d rows in %d bytes", url, rows, size)
    finally:
        directory.cleanup()
    for record in stray:
        checks.append(render_check(record))
    return {
        "converted": converted,
        "rejected": dict(rejected.most_common(5)),
        "rejected_total": sum(rejected.values()),
        "parquet": url,
        "parquet_rows": rows,
        "parquet_bytes": size,
        "rendered": [
            {key: value for key, value in check.items() if key != "rendered"} | {"head": check["rendered"][:400]}
            for check in checks
        ],
        "render_totals": {
            "samples": len(checks),
            "reasoning": sum(check["reasoning"] for check in checks),
            "tool_call": sum(check["tool_call"] for check in checks),
            "tool_response": sum(check["tool_response"] for check in checks),
        },
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[convert] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--tries-root", default=common.TRIES)
    parser.add_argument("--output", default=common.OUTPUT)
    parser.add_argument("--verify", type=int, default=0, help="Render this many samples through Mochi's template.")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--totals", action="store_true", help="Print the conversion summary, on one line.")
    args = parser.parse_args()
    result = convert(args.tries_root, args.output if args.write else None, args.verify)
    logger.info(
        "%d converted, %d rejected; render %s",
        result["converted"],
        result["rejected_total"],
        json.dumps(result["render_totals"], sort_keys=True),
    )
    if args.totals:
        print(
            json.dumps(
                {key: result[key] for key in ("converted", "rejected_total", "parquet_rows", "parquet_bytes")},
                sort_keys=True,
            ),
            flush=True,
        )
        return
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
