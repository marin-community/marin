# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-mode token bookkeeping for the recorder."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

from rolloutengine.context_storage import SharedTokens
from rolloutengine.models import ModelTurn, RolloutContractError, TraceMode


class _TokenTrace(Protocol):
    """Token fields of the current training record and the prefix for the next request."""

    @property
    def prefix(self) -> Sequence[int]: ...

    @property
    def prompt(self) -> Sequence[int]: ...

    @property
    def response(self) -> Sequence[int]: ...

    @property
    def loss_mask(self) -> tuple[int, ...]: ...

    @property
    def logprobs(self) -> tuple[float, ...] | None: ...

    @property
    def response_end(self) -> int: ...

    def append(self, turn: ModelTurn) -> ModelTurn: ...

    def pin(self, tokens: Sequence[int]) -> Sequence[int]: ...


class _ExactTokenTrace:
    """Enforce the exact-token contract and accumulate served tokens, loss masks, and log probabilities.

    Masks and log probabilities grow by each turn's new tokens; the tuples are built only when read.
    """

    def __init__(self, context: SharedTokens | None = None) -> None:
        self.started = False
        self.prompt: Sequence[int] = ()
        self.prefix: Sequence[int] = ()
        self.context = context if context is not None else SharedTokens()
        self._loss_mask: list[int] = []
        self._logprobs: list[float] | None = []

    @property
    def response(self) -> Sequence[int]:
        return self.prefix[len(self.prompt) :]

    @property
    def loss_mask(self) -> tuple[int, ...]:
        return tuple(self._loss_mask)

    @property
    def logprobs(self) -> tuple[float, ...] | None:
        return None if self._logprobs is None else tuple(self._logprobs)

    @property
    def response_end(self) -> int:
        return len(self.prefix) - len(self.prompt) - 1

    def pin(self, tokens: Sequence[int]) -> Sequence[int]:
        return self.context.pin(tokens)

    def append(self, turn: ModelTurn) -> ModelTurn:
        if turn.logprobs is not None and len(turn.logprobs) != len(turn.response_token_ids):
            raise RolloutContractError("Model logprobs must align with response tokens")
        if not turn.response_token_ids:
            raise RolloutContractError("Model response contains no token evidence")
        if self.started and turn.prompt_token_ids[: len(self.prefix)] != self.prefix:
            raise RolloutContractError("Model transport changed the served token prefix")
        observation_count = len(turn.prompt_token_ids) - len(self.prefix) if self.started else 0
        prompt, response = self.context.append(turn.prompt_token_ids, turn.response_token_ids)
        if not self.started:
            self.started = True
            self.prompt = prompt
        self._loss_mask += [0] * observation_count + [1] * len(turn.response_token_ids)
        if turn.logprobs is None:
            self._logprobs = None
        elif self._logprobs is not None:
            self._logprobs += [0.0] * observation_count + list(turn.logprobs)
        self.prefix = prompt + response
        return replace(turn, prompt_token_ids=prompt, response_token_ids=response)


class _MessageTrace:
    """Keep the token IDs a model reports, if any, without checking them or making them trainable.

    A chat endpoint re-tokenizes the conversation for every request, so a later prompt need not extend
    the earlier sequence. The recorded response is the last served sequence after the first prompt; its
    loss mask is all zeros, one per response token, and there are no log probabilities. A model that
    reports no token IDs leaves every token field empty.
    """

    prefix: tuple[int, ...] = ()
    logprobs: tuple[float, ...] | None = None

    def __init__(self, context: SharedTokens | None = None) -> None:
        self.started = False
        self.prompt: Sequence[int] = ()
        self.tokens: Sequence[int] = ()
        self.context = context if context is not None else SharedTokens()

    @property
    def response(self) -> Sequence[int]:
        return self.tokens[len(self.prompt) :]

    @property
    def loss_mask(self) -> tuple[int, ...]:
        return (0,) * len(self.response)

    @property
    def response_end(self) -> int:
        return len(self.tokens) - len(self.prompt) - 1

    def pin(self, tokens: Sequence[int]) -> Sequence[int]:
        return self.context.pin(tokens)

    def append(self, turn: ModelTurn) -> ModelTurn:
        prompt, response = self.context.append(turn.prompt_token_ids, turn.response_token_ids)
        if not self.started:
            self.started = True
            self.prompt = prompt
        self.tokens = prompt + response
        return replace(turn, prompt_token_ids=prompt, response_token_ids=response)


def _token_trace(mode: TraceMode, context: SharedTokens | None = None) -> _TokenTrace:
    match mode:
        case TraceMode.EXACT_TOKENS:
            return _ExactTokenTrace(context)
        case TraceMode.MESSAGES:
            return _MessageTrace(context)
