# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print a reading digest of finished rollouts, for checking what the teacher actually did."""

import argparse
import json
import logging
import re
from typing import Any

from experiments.mathtir_teacher_rollouts import assemble, common, records

logger = logging.getLogger(__name__)

CONTROL_TOKEN = re.compile(r"<\|[a-z_]+\|>|<\|[a-z_]+▁|</?s>|</?tool_call|```json")
BOXED = re.compile(r"\\boxed\{")
ARGUMENT_EXCERPT = 300
RESULT_EXCERPT = 400
REASONING_EXCERPT = 400


def assistant_turns(record: records.RolloutRecord) -> list[dict[str, Any]]:
    return [
        message
        for conversation in record.conversations
        for message in conversation["messages"]
        if message.get("role") == "assistant"
    ]


def tool_results(record: records.RolloutRecord) -> list[dict[str, Any]]:
    return [
        message
        for conversation in record.conversations
        for message in conversation["messages"]
        if message.get("role") == "tool"
    ]


def leaks(record: records.RolloutRecord) -> list[str]:
    """Control tokens or template markup that should never appear in a served reply."""
    found: list[str] = []
    for message in assistant_turns(record) + tool_results(record):
        text = (message.get("content") or "") + (message.get("reasoning_content") or "")
        for match in CONTROL_TOKEN.finditer(text):
            found.append(match.group(0))
    return sorted(set(found))


def answered(record: records.RolloutRecord) -> bool:
    turns = assistant_turns(record)
    return bool(turns) and bool(BOXED.search(turns[-1].get("content") or ""))


def checks(record: records.RolloutRecord) -> dict[str, Any]:
    turns = assistant_turns(record)
    reasoning = [len(message.get("reasoning_content") or "") for message in turns]
    return {
        "reasoning_present": any(length > 0 for length in reasoning),
        "reasoning_chars": reasoning,
        "tool_results": len(tool_results(record)),
        "boxed_answer_in_final_turn": answered(record),
        "leaked_control_tokens": leaks(record),
        "solved_has_boxed_answer": (not record.solved) or answered(record),
    }


def _excerpt(text: str, full: bool, limit: int) -> str:
    """One log line of a possibly multi-line message."""
    return (text if full else text[:limit]).replace("\n", "\\n")


def digest(record: records.RolloutRecord, *, full: bool) -> str:
    lines = [
        f"=== {record.task_id} attempt {record.attempt} try {record.try_index}",
        f"status={record.status} grade={record.grade_status} reward={record.grade_reward} "
        f"stop={record.stop_reason} turns={record.turns} tools={record.tool_calls} "
        f"tokens={record.prompt_tokens}+{record.completion_tokens} seconds={record.duration_seconds:.0f}",
        f"checks={json.dumps(checks(record), sort_keys=True)}",
        f"sampling={json.dumps(record.sampling, sort_keys=True)}",
        f"server={json.dumps(record.server, sort_keys=True)}",
    ]
    for index, message in enumerate(record.conversations[0]["messages"] if record.conversations else []):
        role = message.get("role")
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        if role == "assistant":
            calls = message.get("tool_calls") or []
            lines.append(f"-- [{index}] assistant reasoning={len(reasoning)} chars content={len(content)} chars")
            lines.append(f"   reasoning: {_excerpt(reasoning, full, REASONING_EXCERPT)}")
            lines.append(f"   content: {_excerpt(content, full, REASONING_EXCERPT)}")
            for call in calls:
                function = call.get("function") or {}
                arguments = str(function.get("arguments") or "")
                lines.append(f"   call {function.get('name')}: {arguments if full else arguments[:ARGUMENT_EXCERPT]}")
        else:
            body = _excerpt(content, full, RESULT_EXCERPT)
            lines.append(f"-- [{index}] {role} ({len(content)} chars): {body}")
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[review] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--tries-root", default=common.TRIES)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--full", type=int, default=3)
    parser.add_argument("--length-stops", action="store_true", help="Read the attempts that hit a length stop.")
    args = parser.parse_args()
    chosen = assemble.selected_records(assemble.read_tries(args.tries_root))
    ended = [record for record in chosen if record.turns or record.grade_status != "unavailable"]
    if args.length_stops:
        ended = [
            record for record in ended if assemble.LENGTH_STOPS & (set(record.finish_reasons) | {record.stop_reason})
        ]
    ended.sort(key=lambda record: record.started_at)
    sample = ended[: args.count]
    logger.info("%d finished rollouts, reading %d (%d in full)", len(ended), len(sample), args.full)
    for index, record in enumerate(sample):
        print(digest(record, full=index < args.full), flush=True)


if __name__ == "__main__":
    main()
