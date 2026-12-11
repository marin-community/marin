# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Render recorded model tokens and tool observations without eliding content."""

import hashlib
import json
from bisect import bisect_right
from dataclasses import dataclass
from itertools import groupby
from typing import Protocol

EMPTY_RESPONSE_TOKEN_ID = 0


class Decoder(Protocol):
    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str: ...


@dataclass(frozen=True)
class TraceInput:
    text: str
    generated_tokens: int
    complete: bool
    assistant_texts: tuple[str, ...]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


def native_trace(conversations: list[dict], decoder: Decoder, *, stop_reason: str) -> TraceInput:
    """Restore assistant reasoning from each native generation's own token IDs."""
    parts = []
    assistant_texts = []
    tokens = 0
    complete = True
    for conversation in sorted(conversations, key=lambda row: row["conversation_index"]):
        parts.append(f"=== CONVERSATION {conversation['conversation_index']} ===")
        entries = conversation["messages"]
        first = next((i for i, entry in enumerate(entries) if entry.get("generation")), None)
        if first is None:
            complete = False
            continue
        generation = entries[first]["generation"]
        prompt_ids = generation["prompt_token_ids"]
        if not prompt_ids:
            complete = False
        parts.append("=== INITIAL MODEL INPUT ===\n" + decoder.decode(prompt_ids, skip_special_tokens=False))
        for entry in entries[first:]:
            message = entry.get("message")
            if message is None:
                complete = False
                parts.append(entry.get("invalid_message_json") or "[missing message]")
                continue
            generation = entry.get("generation")
            if generation is not None:
                ids = generation["response_token_ids"]
                text = decoder.decode(ids, skip_special_tokens=False)
                assistant_texts.append(text)
                tokens += len(ids)
                parts.append("[assistant sampled tokens]\n" + text)
            else:
                parts.append(f"[{message['role']}]\n" + (message.get("content") or message.get("content_json") or ""))
            if message.get("tool_calls"):
                parts.append(
                    "[tool-call metadata for preceding message]\n"
                    + json.dumps(message["tool_calls"], ensure_ascii=False)
                )
        if conversation.get("unanswered_request"):
            parts.append("[episode ended with an unanswered model request]")
    parts.append("=== EPISODE STOP ===\n" + stop_reason)
    return TraceInput("\n\n".join(parts), tokens, complete and tokens > 0, tuple(assistant_texts))


def retained_trace(record: dict, decoder: Decoder) -> TraceInput:
    """Render a schema-v7 retained episode, preserving per-turn reasoning and tools."""
    response = record["response"]
    prompt_ids = record["prompt"]["token_ids"]
    ids = response["token_ids"]
    mask = response["loss_mask"]
    if len(mask) != len(ids) or any(value not in (0, 1) for value in mask):
        return TraceInput("", 0, False, ())
    messages = response.get("messages") or []
    assistant_positions = [i for i, message in enumerate(messages) if message.get("role") == "assistant"]
    boundaries = response["step_boundaries"]
    starts = sorted(boundary["token_start"] for boundary in boundaries)
    # A retained training row can contain an entire episode, including masked tool observations.
    texts = [
        decoder.decode([ids[index] for index in indices], skip_special_tokens=False)
        for (active, _), indices in groupby(
            range(len(ids)), key=lambda index: (mask[index], bisect_right(starts, index))
        )
        if active
    ]
    generated_tokens = sum(mask)
    # Training filters erase loss eligibility even when a complete single assistant output survives.
    if (
        generated_tokens == 0
        and ids
        and ids != [EMPTY_RESPONSE_TOKEN_ID]
        and assistant_positions == [len(messages) - 1]
        and all(message["role"] in ("system", "user") for message in messages[:-1])
        and len(boundaries) == 1
        and (boundaries[0]["token_start"], boundaries[0]["token_end"]) == (0, len(ids))
        and boundaries[0]["prompt_token_ids"] == prompt_ids
    ):
        texts = [decoder.decode(ids, skip_special_tokens=False)]
        generated_tokens = len(ids)
    parts = ["=== INITIAL MODEL INPUT ===\n" + decoder.decode(prompt_ids, skip_special_tokens=False)]
    complete = bool(prompt_ids and ids)
    if messages:
        if len(assistant_positions) < len(texts):
            complete = False
        restored = dict(zip(assistant_positions[-len(texts) :], texts, strict=False))
        first = assistant_positions[0] if assistant_positions else len(messages)
        for i in range(first, len(messages)):
            message = messages[i]
            if message.get("role") == "assistant" and i not in restored:
                complete = False
            parts.append(
                f"[{message.get('role', '?')}]\n" + (restored.get(i) or json.dumps(message, ensure_ascii=False))
            )
            if message.get("tool_calls"):
                parts.append("[tool-call metadata for preceding message]\n" + json.dumps(message["tool_calls"]))
    else:
        parts.extend("[assistant sampled tokens]\n" + text for text in texts)
        if len(texts) > 1:
            complete = False
    parts.append("=== EPISODE STOP ===\n" + str(response.get("stop_reason")))
    return TraceInput("\n\n".join(parts), generated_tokens, complete and bool(texts), tuple(texts))
