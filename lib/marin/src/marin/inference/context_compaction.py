# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Automatic server-side conversation compaction for chat completion proxies.

When a ``/v1/chat/completions`` request's conversation history plus requested
output budget (defaulting to 32,768 tokens) would exceed the served context
window (``max_model_len``), this module preserves leading system prompts, recent
turns, and the current turn verbatim while summarizing or trimming older turns
so long voice and reasoning sessions never fail with context-length errors.

Compaction threshold:
    ``prompt_tokens > max_model_len - requested_max_tokens - COMPACTION_SAFETY_MARGIN_TOKENS``

    With ``max_model_len = 131,072``, ``max_tokens = 32,768``, and
    ``COMPACTION_SAFETY_MARGIN_TOKENS = 512``, compaction triggers once rendered
    conversation history exceeds ``97,792`` tokens. Fast character estimation
    triggers exact upstream ``/tokenize`` checks once history exceeds 75% of the
    prompt budget so short conversations add zero extra latency.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_CHAT_MAX_TOKENS = 32768
COMPACTION_SAFETY_MARGIN_TOKENS = 512
MIN_OUTPUT_TOKENS = 256
RECENT_VERBATIM_TURNS = 2
SUMMARY_MAX_TOKENS = 512
SUMMARY_BUDGET_RESERVE_TOKENS = 768
SUMMARY_TIMEOUT_SECONDS = 15.0
FAST_CHECK_RATIO = 0.75

_SYSTEM_ROLES = frozenset({"system", "developer"})
_SUMMARY_PREFIX = "[Earlier conversation summary]"
_TRIM_PREFIX = "[Earlier conversation trimmed]"


@dataclass(frozen=True)
class CompactionResult:
    """Outcome of checking and optionally compacting a chat completion payload."""

    payload: dict[str, Any]
    compacted: bool
    mode: str | None
    dropped_messages: int
    prompt_budget: int | None
    original_tokens: int | None
    compacted_tokens: int | None
    clamped_max_tokens: int | None = None

    def response_headers(self) -> dict[str, str]:
        if not self.compacted:
            return {}
        headers = {
            "X-Marin-Context-Compacted": "true",
            "X-Marin-Context-Dropped-Messages": str(self.dropped_messages),
        }
        if self.mode:
            headers["X-Marin-Context-Compaction-Mode"] = self.mode
        if self.prompt_budget is not None:
            headers["X-Marin-Context-Prompt-Budget"] = str(self.prompt_budget)
        if self.original_tokens is not None:
            headers["X-Marin-Context-Original-Tokens"] = str(self.original_tokens)
        if self.compacted_tokens is not None:
            headers["X-Marin-Context-Compacted-Tokens"] = str(self.compacted_tokens)
        if self.clamped_max_tokens is not None:
            headers["X-Marin-Context-Clamped-Max-Tokens"] = str(self.clamped_max_tokens)
        return headers


def compaction_policy_info(max_model_len: int | None) -> dict[str, object]:
    """Return documented compaction threshold metadata for ``/info``."""
    if not max_model_len or max_model_len <= 0:
        return {
            "enabled": False,
            "default_max_tokens": DEFAULT_CHAT_MAX_TOKENS,
            "safety_margin_tokens": COMPACTION_SAFETY_MARGIN_TOKENS,
            "recent_verbatim_turns": RECENT_VERBATIM_TURNS,
            "prompt_budget_at_default_max_tokens": None,
        }
    budget = max(0, max_model_len - DEFAULT_CHAT_MAX_TOKENS - COMPACTION_SAFETY_MARGIN_TOKENS)
    return {
        "enabled": True,
        "max_model_len": max_model_len,
        "default_max_tokens": DEFAULT_CHAT_MAX_TOKENS,
        "safety_margin_tokens": COMPACTION_SAFETY_MARGIN_TOKENS,
        "recent_verbatim_turns": RECENT_VERBATIM_TURNS,
        "prompt_budget_at_default_max_tokens": budget,
    }


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        parts = [content]
    elif isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
    else:
        parts = []
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        parts.append(reasoning)
    tool_calls = message.get("tool_calls")
    if tool_calls:
        parts.append(str(tool_calls))
    return "\n".join(parts)


def _has_nonempty_content(content: Any) -> bool:
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                if item.get("type") != "text" or str(item.get("text") or "").strip():
                    return True
            elif isinstance(item, str) and item.strip():
                return True
        return False
    return content is not None


def sanitize_chat_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Drop empty-content assistant turns (no visible text or tool calls) and merge adjacent user turns.

    Chat templates such as Marin's render ``{"role": "assistant", "content": ""}`` as a bare
    ``<|start_header_id|>assistant<|end_header_id|>\\n<|eot_id|>`` turn, which biases later turns
    toward premature ``<|eot_id|>`` stops and verbatim repetition.
    """
    sanitized: list[dict[str, Any]] = []
    changed = False
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and not _has_nonempty_content(msg.get("content")) and not msg.get("tool_calls"):
            changed = True
            continue
        if (
            role == "user"
            and sanitized
            and sanitized[-1].get("role") == "user"
            and isinstance(sanitized[-1].get("content"), str)
            and isinstance(msg.get("content"), str)
        ):
            merged = dict(sanitized[-1])
            prev_text = merged["content"].strip()
            next_text = msg["content"].strip()
            merged["content"] = f"{prev_text}\n\n{next_text}" if (prev_text and next_text) else (prev_text or next_text)
            sanitized[-1] = merged
            changed = True
            continue
        sanitized.append(msg)
    return sanitized, changed


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Conservative upper-bound token estimate (~3 chars/token + per-message framing)."""
    total = 16
    for msg in messages:
        text = _message_text(msg)
        total += math.ceil(len(text) / 3) + 12
    return total


async def count_messages_tokens(
    client: httpx.AsyncClient,
    model_id: str,
    messages: list[dict[str, Any]],
) -> int:
    """Count exact rendered tokens via upstream ``/tokenize``, falling back to heuristic."""
    try:
        resp = await client.post(
            "/tokenize",
            json={"model": model_id, "messages": messages},
            timeout=5.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            count = data.get("count")
            if isinstance(count, int) and count > 0:
                return count
            tokens = data.get("tokens")
            if isinstance(tokens, list) and tokens:
                return len(tokens)
    except (httpx.HTTPError, ValueError):
        logger.debug("Upstream /tokenize unavailable during compaction; using conservative token estimate")
    return estimate_messages_tokens(messages)


def partition_conversation_turns(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Split messages into (leading_system, older_turns, current_turn).

    Each turn begins at a ``user`` message and groups any immediately following
    ``assistant`` and ``tool`` messages so tool-call exchanges stay atomic.
    """
    idx = 0
    leading_system: list[dict[str, Any]] = []
    while idx < len(messages) and messages[idx].get("role") in _SYSTEM_ROLES:
        leading_system.append(messages[idx])
        idx += 1

    rest = messages[idx:]
    if not rest:
        return leading_system, [], []

    turns: list[list[dict[str, Any]]] = []
    current_group: list[dict[str, Any]] = []
    for msg in rest:
        role = msg.get("role")
        if role == "user" and current_group:
            turns.append(current_group)
            current_group = [msg]
        else:
            current_group.append(msg)
    if current_group:
        turns.append(current_group)

    if len(turns) == 1:
        return leading_system, [], turns[0]
    return leading_system, turns[:-1], turns[-1]


def _render_turns_for_summary(turns: list[list[dict[str, Any]]], *, max_chars: int = 24000) -> str:
    lines: list[str] = []
    for turn in turns:
        for msg in turn:
            role = str(msg.get("role", "unknown")).upper()
            text = _message_text(msg).strip()
            if not text:
                continue
            if len(text) > 1500:
                text = text[:1500] + "…"
            lines.append(f"{role}: {text}")
    transcript = "\n".join(lines)
    if len(transcript) > max_chars:
        transcript = transcript[:max_chars] + "\n[earlier transcript truncated for summarization]"
    return transcript


async def _summarize_turns(
    client: httpx.AsyncClient,
    model_id: str,
    dropped_turns: list[list[dict[str, Any]]],
) -> str | None:
    transcript = _render_turns_for_summary(dropped_turns)
    if not transcript.strip():
        return None
    prompt = (
        "Summarize the earlier conversation turns below into concise bullet points preserving key user facts, "
        "preferences, decisions, names, and unresolved tasks. Omit filler. Keep under 250 words.\n\n"
        f"{transcript}"
    )
    body = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "You produce brief, accurate conversation memory summaries."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": SUMMARY_MAX_TOKENS,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        resp = await client.post("/v1/chat/completions", json=body, timeout=SUMMARY_TIMEOUT_SECONDS)
        if resp.status_code != 200:
            logger.warning("Compaction summary request returned HTTP %d; falling back to trim", resp.status_code)
            return None
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return None
        message = choices[0].get("message") or {}
        summary = str(message.get("content") or "").strip()
        return summary or None
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Compaction summary request failed (%s); falling back to trim", exc)
        return None


def _requested_max_tokens(payload: dict[str, Any]) -> int:
    for key in ("max_completion_tokens", "max_tokens"):
        val = payload.get(key)
        if isinstance(val, int) and val > 0:
            return val
    return DEFAULT_CHAT_MAX_TOKENS


async def compact_chat_request(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
    *,
    model_id: str,
    max_model_len: int | None,
    safety_margin: int = COMPACTION_SAFETY_MARGIN_TOKENS,
    recent_verbatim_turns: int = RECENT_VERBATIM_TURNS,
) -> CompactionResult:
    """Compact older conversation turns when history + output tokens exceed ``max_model_len``."""
    messages = payload.get("messages")
    if not max_model_len or max_model_len <= 0 or not isinstance(messages, list) or not messages:
        return CompactionResult(
            payload=payload,
            compacted=False,
            mode=None,
            dropped_messages=0,
            prompt_budget=None,
            original_tokens=None,
            compacted_tokens=None,
        )

    requested_output = _requested_max_tokens(payload)
    prompt_budget = max(0, max_model_len - requested_output - safety_margin)

    # Fast path: short conversations skip upstream /tokenize completely.
    fast_estimate = estimate_messages_tokens(messages)
    if prompt_budget > 0 and fast_estimate <= int(prompt_budget * FAST_CHECK_RATIO):
        return CompactionResult(
            payload=payload,
            compacted=False,
            mode=None,
            dropped_messages=0,
            prompt_budget=prompt_budget,
            original_tokens=fast_estimate,
            compacted_tokens=fast_estimate,
        )

    original_tokens = await count_messages_tokens(client, model_id, messages)
    if original_tokens <= prompt_budget:
        return CompactionResult(
            payload=payload,
            compacted=False,
            mode=None,
            dropped_messages=0,
            prompt_budget=prompt_budget,
            original_tokens=original_tokens,
            compacted_tokens=original_tokens,
        )

    leading_system, older_turns, current_turn = partition_conversation_turns(messages)

    # Select the largest suffix of older_turns that fits alongside leading_system + current_turn
    # while leaving room for a compact summary of the dropped older turns.
    base_tokens = estimate_messages_tokens(leading_system + current_turn)
    kept_recent: list[list[dict[str, Any]]] = []
    dropped_turns: list[list[dict[str, Any]]] = list(older_turns)

    if older_turns:
        # Reserve space for a summary when we have older turns to summarize.
        recent_budget = max(0, prompt_budget - base_tokens - SUMMARY_BUDGET_RESERVE_TOKENS)
        used_recent = 0
        kept_from_end: list[list[dict[str, Any]]] = []
        for turn in reversed(older_turns):
            turn_tokens = estimate_messages_tokens(turn)
            if used_recent + turn_tokens <= recent_budget:
                kept_from_end.append(turn)
                used_recent += turn_tokens
            else:
                break
        kept_recent = list(reversed(kept_from_end))
        dropped_count = len(older_turns) - len(kept_recent)
        dropped_turns = older_turns[:dropped_count]

    dropped_messages = sum(len(turn) for turn in dropped_turns)
    mode = "trim"
    summary_msg: dict[str, Any] | None = None

    if dropped_turns and base_tokens + SUMMARY_BUDGET_RESERVE_TOKENS <= prompt_budget:
        summary_text = await _summarize_turns(client, model_id, dropped_turns)
        if summary_text:
            summary_msg = {
                "role": "system",
                "content": f"{_SUMMARY_PREFIX}\n{summary_text}",
            }
            mode = "summarize"
        else:
            summary_msg = {
                "role": "system",
                "content": f"{_TRIM_PREFIX} Dropped {dropped_messages} earlier messages to fit the context window.",
            }

    def _assemble(recent: list[list[dict[str, Any]]], note: dict[str, Any] | None) -> list[dict[str, Any]]:
        out = list(leading_system)
        if note is not None:
            out.append(note)
        for turn in recent:
            out.extend(turn)
        out.extend(current_turn)
        return out

    compacted_messages = _assemble(kept_recent, summary_msg)
    compacted_tokens = await count_messages_tokens(client, model_id, compacted_messages)

    # If still over budget after exact tokenization, drop oldest kept recent turns first,
    # then drop the summary note if needed — never drop leading_system or current_turn.
    while compacted_tokens > prompt_budget and kept_recent:
        evicted = kept_recent.pop(0)
        dropped_messages += len(evicted)
        compacted_messages = _assemble(kept_recent, summary_msg)
        compacted_tokens = await count_messages_tokens(client, model_id, compacted_messages)

    if compacted_tokens > prompt_budget and summary_msg is not None:
        summary_msg = None
        mode = "trim"
        compacted_messages = _assemble(kept_recent, None)
        compacted_tokens = await count_messages_tokens(client, model_id, compacted_messages)

    updated_payload = dict(payload)
    updated_payload["messages"] = compacted_messages

    clamped_max_tokens: int | None = None
    max_allowed_output = max_model_len - compacted_tokens - 64
    if max_allowed_output < requested_output:
        clamped_max_tokens = max(MIN_OUTPUT_TOKENS, max_allowed_output)
        if "max_completion_tokens" in updated_payload:
            updated_payload["max_completion_tokens"] = clamped_max_tokens
        else:
            updated_payload["max_tokens"] = clamped_max_tokens

    logger.info(
        "Compacted chat request (%s): original_tokens=%d compacted_tokens=%d budget=%d "
        "dropped_messages=%d kept_recent_turns=%d clamped_max_tokens=%s",
        mode,
        original_tokens,
        compacted_tokens,
        prompt_budget,
        dropped_messages,
        len(kept_recent),
        clamped_max_tokens,
    )
    return CompactionResult(
        payload=updated_payload,
        compacted=True,
        mode=mode,
        dropped_messages=dropped_messages,
        prompt_budget=prompt_budget,
        original_tokens=original_tokens,
        compacted_tokens=compacted_tokens,
        clamped_max_tokens=clamped_max_tokens,
    )
