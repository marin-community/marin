"""Carry native chat candidates through the public engine interface."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Iterator, Sequence
from contextlib import aclosing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Protocol, Self

from skyrl_train.inference_engines.chat_continuation import EXACT_PROMPT_TOKEN_IDS_KEY
from skyrl_train.inference_engines.response_topk import (
    CHAT_TOPK_WIDTH_KEY,
    CHOICE_TOPK_KEY,
    FlatResponseLogprobs,
    ResponseTopK,
    select_flat_response_topk,
)


CHAT_COMPLETIONS_ENDPOINT = "/chat/completions"


def chat_capture_width(payload: dict, endpoint: str) -> int | None:
    """Validate the private option before vLLM parses the public OpenAI body."""
    width = payload.get(CHAT_TOPK_WIDTH_KEY)
    if width is None:
        return None
    body = payload["json"]
    if (
        isinstance(width, bool)
        or not isinstance(width, int)
        or width <= 0
        or endpoint != CHAT_COMPLETIONS_ENDPOINT
        or body.get(EXACT_PROMPT_TOKEN_IDS_KEY) is None
        or body.get("stream")
        or body.get("use_beam_search")
        or body.get("n", 1) != 1
        or body.get("logprobs")
        or body.get("top_logprobs")
        or body.get("logprob_token_ids")
    ):
        raise ValueError("Candidate capture requires one exact-token chat response without display logprobs")
    return width


class ChatSamplingParams(Protocol):
    logprobs: int | None
    flat_logprobs: bool

    def clone(self) -> Self: ...


class Completion(Protocol):
    token_ids: Sequence[int]
    logprobs: FlatResponseLogprobs | None


class ChatOutput(Protocol):
    finished: bool
    outputs: Sequence[Completion]


class ChatEngine(Protocol):
    def generate(
        self, prompt: Any, sampling_params: ChatSamplingParams, request_id: str, **kwargs: Any
    ) -> AsyncGenerator[ChatOutput, None]: ...


@dataclass
class ChatTopKCapture:
    top_k: int
    response: tuple[list[int], ResponseTopK] | None = None

    def attach(self, response: dict) -> None:
        """Match the final engine tokens to the parsed chat response before transport."""
        (choice,) = response["choices"]
        if self.response is None or self.response[0] != choice.get("token_ids"):
            raise ValueError("Chat candidates do not match the served response token IDs")
        choice[CHOICE_TOPK_KEY] = self.response[1]


# Upstream packed_top_k_logprobs proposals target /inference/v1/generate:
# https://github.com/vllm-project/vllm/pull/60915 (Python)
# https://github.com/vllm-project/vllm/pull/60916 (Rust).
# Reconsider removal once an upstream numeric path preserves native chat and
# exact prompt behavior, sampled-token logprobs and the sampler's natural
# top-K token IDs/logprobs, alignment of evidence with response tokens, prompt
# prefixes and policy versions, and abort/continuation behavior.
class CompactChatEngineClient:
    """Compose vLLM chat serving with numeric logprobs from its engine API.

    Chat rendering, sampling options, parsing and abort handling stay with
    vLLM. Only an internal, nonstreaming request enters a capture scope.
    Its serving request omits display logprobs; its engine request collects
    flat numeric rows. Other requests pass through unchanged.
    """

    def __init__(self, engine: ChatEngine):
        # Forward vLLM's wider client surface without importing its optional CUDA
        # stack on CPU. Chat serving also consumes attributes through __getattr__.
        self._engine = engine
        self._capture: ContextVar[ChatTopKCapture | None] = ContextVar("chat_topk_capture", default=None)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)

    @contextmanager
    def capture(self, top_k: int) -> Iterator[ChatTopKCapture]:
        """Collect one chat's numeric evidence while its serving await runs.

        The caller must consume generate() inside this scope. The yielded
        capture retains the numeric evidence after the scope exits.
        """
        capture = ChatTopKCapture(top_k)
        token = self._capture.set(capture)
        try:
            yield capture
        finally:
            self._capture.reset(token)

    async def generate(
        self, prompt: Any, sampling_params: ChatSamplingParams, request_id: str, **kwargs: Any
    ) -> AsyncGenerator[ChatOutput, None]:
        capture = self._capture.get()
        if capture is not None:
            sampling_params = sampling_params.clone()
            sampling_params.logprobs = capture.top_k
            sampling_params.flat_logprobs = True
        async with aclosing(self._engine.generate(prompt, sampling_params, request_id, **kwargs)) as outputs:
            async for output in outputs:
                if capture is not None and output.finished:
                    (response,) = output.outputs
                    ids = list(response.token_ids)
                    capture.response = ids, select_flat_response_topk(response.logprobs, ids, capture.top_k)
                yield output
