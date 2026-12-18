# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Continue a partial DeepSeek reasoning span using the serving tokenizer."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from runpy import run_path
from time import monotonic
from typing import Any

from huggingface_hub import hf_hub_download

from experiments.bigmochi_trace_repair.common import Endpoint, post_json

THINK_OPEN = 128821
THINK_CLOSE = 128822
BEGIN_OF_SENTENCE = 0
END_OF_SENTENCE = 1
ASSISTANT = 128804
BOUNDARY_IDS = frozenset({BEGIN_OF_SENTENCE, END_OF_SENTENCE, ASSISTANT, THINK_OPEN, THINK_CLOSE})
RESPONSE_LIMIT = 49_152
CONTINUATION_LIMIT = 16_384
MIN_REASONING_CHARS = 40
BLOCK1_MIN_REASONING_CHARS = 500
LONG_CONTINUATION_LIMIT = 65_536
LONG_RESPONSE_LIMIT = RESPONSE_LIMIT + LONG_CONTINUATION_LIMIT
DEEPSEEK_PARSER_REVISIONS = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": "08c8657f02291e11b6f6b63e0e16014f8e748518",
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "1589ebaad349c28fa53ee02584ff0b48c1728522",
}


class UnclosedContinuation(ValueError):
    """A completion reached its stop without closing the reasoning span."""

    def __init__(self, finish_reason: str, generated_tokens: int, elapsed: float):
        super().__init__(
            f"continuation ended without closing reasoning (finish={finish_reason}, generated_tokens={generated_tokens})"
        )
        self.finish_reason = finish_reason
        self.generated_tokens = generated_tokens
        self.elapsed = elapsed


class InvalidContinuation(ValueError):
    """The model emitted control tokens inside the generated turn."""


class ContextFull(ValueError):
    """The request has exhausted the serving context window."""


def split_completion(token_ids: list[int]) -> tuple[list[int], list[int]]:
    """Split at the first reasoning close, keeping the visible answer up to EOS."""
    if THINK_CLOSE not in token_ids:
        raise ValueError("continuation reached the response boundary without closing reasoning")
    close = token_ids.index(THINK_CLOSE)
    end = token_ids.index(END_OF_SENTENCE, close + 1) if END_OF_SENTENCE in token_ids[close + 1 :] else len(token_ids)
    return token_ids[:close], token_ids[close + 1 : end]


@dataclass(frozen=True)
class Continuation:
    reasoning: str
    text: str
    finish_reason: str
    prompt_tail_ids: tuple[int, ...]
    prefill_tokens: int
    generated_tokens: int
    reasoning_tokens: int = 0
    elapsed: float = 0.0


def complete(
    endpoint: Endpoint,
    messages: Sequence[dict[str, Any]],
    prefill: str,
    *,
    tools: Sequence[dict[str, Any]] = (),
    temperature: float = 1.0,
    seed: int | None = None,
    max_tokens: int = CONTINUATION_LIMIT,
    response_limit: int = RESPONSE_LIMIT,
    context_limit: int | None = None,
    deadline: float | None = None,
) -> Continuation:
    """Render native thinking context and continue within the requested response budget."""
    api = endpoint.base_url.rstrip("/")
    root = api.removesuffix("/v1")
    request: dict[str, Any] = {
        "model": endpoint.model,
        "messages": list(messages),
        "add_generation_prompt": True,
        "chat_template_kwargs": {"enable_thinking": True, "drop_thinking": False},
    }
    if tools:
        request["tools"] = list(tools)
    timing = {"deadline": deadline} if deadline is not None else {}
    prefix = post_json(endpoint, f"{root}/tokenize", request, **timing)["tokens"]
    if not prefix or prefix[-1] != THINK_OPEN:
        prefix.append(THINK_OPEN)
    body = post_json(
        endpoint,
        f"{root}/tokenize",
        {
            "model": endpoint.model,
            "prompt": prefill,
            "add_special_tokens": False,
        },
        **timing,
    )["tokens"]
    remaining = response_limit - len(body) - 1
    if remaining <= 0:
        raise ValueError("reasoning prefill exhausts the response token budget")
    context_room = None if context_limit is None else context_limit - len(prefix) - len(body)
    if context_room is not None and context_room <= 0:
        raise ContextFull("the archived and generated history fills the context window")
    allowance = min(remaining, max_tokens)
    if context_room is not None:
        allowance = min(allowance, context_room)
    start = monotonic()
    response = post_json(
        endpoint,
        f"{api}/completions",
        {
            "model": endpoint.model,
            "prompt": prefix + body,
            "max_tokens": allowance,
            "temperature": temperature,
            **({"seed": seed} if seed is not None else {}),
            "skip_special_tokens": False,
            "return_token_ids": True,
        },
        **timing,
    )
    choice = response["choices"][0]
    output = choice["token_ids"]
    elapsed = monotonic() - start
    if choice["finish_reason"] == "length" and allowance == context_room:
        raise ContextFull("the unfinished turn reached the context window")
    if THINK_CLOSE not in output:
        raise UnclosedContinuation(choice["finish_reason"], len(output), elapsed)
    reasoning, answer = split_completion(output)
    if BOUNDARY_IDS.intersection(reasoning) or BOUNDARY_IDS.intersection(answer):
        raise InvalidContinuation("unexpected special token inside the continuation")

    def decode(tokens: list[int]) -> str:
        if not tokens:
            return ""
        return post_json(endpoint, f"{root}/detokenize", {"model": endpoint.model, "tokens": tokens}, **timing)["prompt"]

    return Continuation(
        reasoning=decode(reasoning),
        text=decode(answer),
        finish_reason=choice["finish_reason"],
        prompt_tail_ids=tuple(prefix[-4:]),
        prefill_tokens=len(body),
        generated_tokens=len(output),
        reasoning_tokens=len(reasoning),
        elapsed=elapsed,
    )


@lru_cache(maxsize=2)
def reference_encoding(repo: str) -> dict[str, Any]:
    """Load the official parser from the selected model's serving revision."""
    path = hf_hub_download(
        repo,
        "encoding/encoding.py",
        revision=DEEPSEEK_PARSER_REVISIONS[repo],
        token=False,
    )
    return run_path(path)


def parse_tool_answer(text: str, model: str) -> dict[str, Any]:
    """Parse the visible part of a raw completion with DeepSeek's reference parser."""
    for repo in DEEPSEEK_PARSER_REVISIONS:
        if model.rsplit("/", 1)[-1].lower() == repo.rsplit("/", 1)[-1].lower():
            encoding = reference_encoding(repo)
            return encoding["parse_message_from_completion_text"](text + encoding["eos_token"], thinking_mode="chat")
    raise ValueError(f"no pinned tool parser for {model!r}")
