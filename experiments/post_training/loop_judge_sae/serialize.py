# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Serialization of archived Mochi-policy traces into open-model text.

The archive rows carry a fully-rendered Llama-3 prompt (``input_prompt``),
the recorded conversation (``messages_json``), and the final-turn generation
(``output_response``, including its reasoning markers). The SAE pipeline
re-serializes each episode as plain conversation text for an open model
(gemma-4 / Qwen3.6), independent of the policy's own tokenizer.

Local CPU only; no model is run here.
"""

import json
from dataclasses import dataclass

THINK_OPEN = "<|start_think|>"
THINK_CLOSE = "<|end_think|>"
EOT = "<|eot_id|>"
# Cap per trace before tokenization downstream; full traces are 3-5x larger
# than stripped ones. Extraction samples windows, so this bounds memory only.
MAX_TRACE_CHARS = 480_000


@dataclass(frozen=True)
class TraceText:
    """One serialized episode: the conversation the policy actually ran."""

    trace_id: str
    task: str
    turns: tuple[str, ...]  # alternating "USER:"/"ASSISTANT:" blocks, verbatim
    final_response: str  # the final generation, verbatim (incl. think markers)

    def full_text(self) -> str:
        return "\n\n".join((*self.turns, self.final_response))


def _strip_policy_markers(text: str) -> str:
    return text.replace(EOT, "")


def serialize_trace(row: dict) -> TraceText:
    """Convert one archive row (parquet or 737 JSONL shape) to TraceText.

    Rows without recorded messages (the 737 JSONL shape) contribute the
    rendered prompt body and the final response only.
    """
    trace_id = f"{row.get('dump') or row.get('source_file') or 'trace'}:{row['uid']}"
    task = str(row.get("input_prompt") or "")
    messages = row.get("messages_json")
    turns: list[str] = []
    if messages:
        parsed = json.loads(messages) if isinstance(messages, str) else messages
        for message in parsed:
            role = str(message.get("role", "user")).upper()
            content = str(message.get("content", ""))
            turns.append(f"{role}: {content}")
    response = _strip_policy_markers(str(row.get("output_response") or ""))
    return TraceText(trace_id=trace_id, task=task, turns=tuple(turns),
                     final_response=response[:MAX_TRACE_CHARS])
