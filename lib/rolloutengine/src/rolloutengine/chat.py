# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A rollout model over an OpenAI-compatible chat endpoint, such as a vLLM, SGLang, or GLM server."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import openai
from openai.types.chat import ChatCompletion

from rolloutengine.models import ContextRejected, ModelRequest, ModelResponseError, ModelTurn, TokenUsage

SESSION_ID_HEADER = "X-Session-ID"
RESERVED_OPTIONS = frozenset({"model", "messages", "stream", "n"})
"""Request fields that the adapter sets itself. A prompt option or ``extra_body`` key with one of these names fails."""

CONTEXT_LENGTH_CODE = "context_length_exceeded"
CONTEXT_LENGTH_PHRASES = (
    "context length exceeded",
    "maximum context length",
    "model's context length",
    "prompt is too long",
    "input is too long for requested model",
)
"""Lowercase phrases of context-length rejections: vLLM's, and those of proxies for other providers."""


def _rejects_context_length(error: openai.BadRequestError) -> bool:
    return error.code == CONTEXT_LENGTH_CODE or any(phrase in str(error).lower() for phrase in CONTEXT_LENGTH_PHRASES)


def session_headers(options: Mapping[str, Any], session_id: str | None) -> dict[str, str] | None:
    """Merge ``X-Session-ID`` into ``options['extra_headers']`` without overriding a caller-supplied value."""
    if session_id is None:
        return None
    extra_headers = dict(options.get("extra_headers") or {})
    if not any(key.lower() == SESSION_ID_HEADER.lower() for key in extra_headers):
        extra_headers[SESSION_ID_HEADER] = session_id
    return extra_headers


@dataclass(frozen=True)
class ChatModel:
    """Serve each ``ModelRequest`` with one chat completion, for a ``TraceMode.MESSAGES`` rollout.

    The endpoint renders the messages itself, so a turn has no token IDs, and the token budget counts the
    ``usage`` that the endpoint reports. A ``max_tokens`` of ``None`` sends no output limit. The prompt options go
    into the request: they can set ``max_tokens`` and other sampling parameters, and their ``extra_body`` keys
    replace the keys of ``extra_body``. With a ``context_window``, a ``tool_calls`` reply whose prompt and
    completion tokens fill the window is a ``"length"`` stop, since the next request could not be served. A 400
    response that reports an exceeded context length raises ``ContextRejected``, so a harness that recovers from
    context rejections can send a shorter request. Another failed request, or a response with no usage, is a
    model failure of the attempt. When vLLM names the stop token ID or stop string that ended a reply, the turn
    metadata keeps it as ``matched_stop``, which tells an EOS apart from another stop token. The client is async,
    so the session can cancel a request at its deadline. The caller owns the client and closes it.
    """

    client: openai.AsyncOpenAI
    model: str
    max_tokens: int | None
    extra_body: Mapping[str, Any] = field(default_factory=dict)
    context_window: int | None = None

    async def __call__(self, request: ModelRequest) -> ModelTurn:
        if request.continuation is not None or request.prompt_token_ids is not None:
            raise ValueError("A chat endpoint serves messages only, so the rollout must use TraceMode.MESSAGES")
        options = dict(request.options)
        extra_body = {**self.extra_body, **options.pop("extra_body", {})}
        reserved = sorted(RESERVED_OPTIONS.intersection(options.keys() | extra_body.keys()))
        if reserved:
            raise ValueError(f"The chat model sets these request fields itself: {reserved}")
        arguments: dict[str, Any] = {
            **({} if self.max_tokens is None else {"max_tokens": self.max_tokens}),
            **options,
            "model": self.model,
            "messages": list(request.messages),
            "extra_body": extra_body,
        }
        if (extra_headers := session_headers(options, request.session_id)) is not None:
            arguments["extra_headers"] = extra_headers
        try:
            response = await self.client.chat.completions.create(stream=False, **arguments)
        except openai.BadRequestError as error:
            if _rejects_context_length(error):
                raise ContextRejected(error, str(error)) from error
            raise
        assert isinstance(response, ChatCompletion)  # The adapter rejects `stream`, so the response is one completion.
        usage = response.usage
        if usage is None:
            raise ModelResponseError(
                "The chat endpoint reported no token usage", response=response.model_dump(mode="json")
            )
        if len(response.choices) != 1:
            raise ModelResponseError(
                "The chat endpoint must return one choice", response=response.model_dump(mode="json")
            )
        (choice,) = response.choices
        served = choice.message.model_dump(exclude_none=True)
        # The next request sends the message back, so it keeps only the fields that a chat server accepts.
        message: dict[str, Any] = {"role": "assistant", "content": served.get("content") or ""}
        if served.get("tool_calls"):
            message["tool_calls"] = served["tool_calls"]
        if served.get("reasoning_content"):
            message["reasoning_content"] = served["reasoning_content"]
        metadata: dict[str, Any] = {"response_id": response.id}
        if served.get("reasoning"):
            metadata["reasoning"] = served["reasoning"]
        if served.get("refusal"):
            metadata["refusal"] = served["refusal"]
        # vLLM names the stop token ID or stop string that ended the turn, and None for the tokenizer's own EOS.
        matched_stop = (choice.model_extra or {}).get("stop_reason")
        if matched_stop is not None:
            metadata["matched_stop"] = matched_stop
        stop_reason = choice.finish_reason
        if (
            stop_reason == "tool_calls"
            and self.context_window is not None
            and usage.prompt_tokens + usage.completion_tokens >= self.context_window
        ):
            stop_reason = "length"
        return ModelTurn(
            message,
            prompt_token_ids=(),
            response_token_ids=(),
            logprobs=None,
            stop_reason=stop_reason,
            text=message["content"],
            metadata=metadata,
            usage=TokenUsage(usage.prompt_tokens, usage.completion_tokens),
        )
