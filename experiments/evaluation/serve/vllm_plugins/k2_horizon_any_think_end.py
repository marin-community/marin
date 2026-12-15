# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""vLLM reasoning-parser plugin accepting any K2 Horizon closing think tag.

vLLM 0.34.0's ``k2_horizon`` reasoning parser only closes reasoning on the end tag matching the
requested ``reasoning_effort`` (``</ifm|think_faster>`` for ``low``, ``</ifm|think_fast>`` for
``medium``). K2 Horizon frequently closes low- and medium-effort blocks with ``</ifm|think>``
instead (vllm-project/vllm#62743), leaking the reasoning trace into ``content``.

Loading this file with ``--reasoning-parser-plugin`` registers ``k2_horizon_any_think_end``,
which ends reasoning on the earliest of ``</ifm|think>``, ``</ifm|think_fast>``, or
``</ifm|think_faster>``. It imports vLLM, so it runs only inside the vLLM server process.
"""

from collections.abc import Iterable, Sequence

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.k2_horizon_reasoning_parser import K2HorizonReasoningParser
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.utils import partial_tag_overlap
from vllm.v1.token_buffer import rfind_tokens

REASONING_PARSER_NAME = "k2_horizon_any_think_end"


class K2HorizonAnyThinkEndReasoningParser(K2HorizonReasoningParser):
    """``K2HorizonReasoningParser`` that ends reasoning on any K2 closing tag."""

    _END_TOKENS: tuple[str, ...] = tuple(end for _, end in K2HorizonReasoningParser._EFFORT_TOKENS.values())

    def __init__(self, tokenizer: TokenizerLike, *args, **kwargs) -> None:
        super().__init__(tokenizer, *args, **kwargs)
        self._end_token_ids: tuple[int, ...] = tuple(
            token_id for token in self._END_TOKENS if (token_id := self.vocab.get(token)) is not None
        )

    def _split_at_boundary(self, text: str) -> tuple[str, str] | None:
        matches = ((pos, tag) for tag in self._END_TOKENS if (pos := text.find(tag)) != -1)
        found = min(matches, key=lambda match: match[0], default=None)
        if found is not None:
            pos, tag = found
            return text[:pos], text[pos + len(tag) :]
        tool_start = text.find(self._TOOL_CALLS_START)
        if tool_start != -1:
            return text[:tool_start], text[tool_start:]
        return None

    def _split_model_output(self, model_output: str) -> tuple[str, str | None]:
        output = self._without_generated_start(model_output)
        split = self._split_at_boundary(output)
        if split is not None:
            reasoning, content = split
            return reasoning, content or None
        return "", output or None

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        count = 0
        depth = 0
        for token_id in token_ids:
            if token_id == self.start_token_id:
                depth += 1
                continue
            if token_id in self._end_token_ids:
                if depth > 0:
                    depth -= 1
                continue
            if depth > 0:
                count += 1
        return count

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        tokens = (self.start_token_id, *self._end_token_ids, self._tool_calls_start_id)
        i = rfind_tokens(input_ids, tokens)
        return i >= 0 and input_ids[i] != self.start_token_id

    def is_reasoning_end_streaming(
        self,
        input_ids: Sequence[int],
        delta_ids: Iterable[int],
    ) -> bool:
        del input_ids
        return self._stream_finished or any(token_id in self._end_token_ids for token_id in delta_ids)

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        end_positions = [input_ids.index(token_id) for token_id in self._end_token_ids if token_id in input_ids]
        if end_positions:
            return input_ids[min(end_positions) + 1 :]
        if self._tool_calls_start_id is not None and self._tool_calls_start_id in input_ids:
            return input_ids[input_ids.index(self._tool_calls_start_id) :]
        return input_ids if self._stream_finished else []

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        del (
            previous_text,
            current_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
        )

        if self._stream_finished:
            return DeltaMessage(content=delta_text) if delta_text else None

        self._stream_buffer += delta_text
        if not self._strip_stream_start():
            return None

        split = self._split_at_boundary(self._stream_buffer)
        if split is not None:
            reasoning, content = split
            self._stream_buffer = ""
            self._stream_finished = True
            return DeltaMessage(reasoning=reasoning, content=content or None)

        overlap = max(
            *(partial_tag_overlap(self._stream_buffer, tag) for tag in self._END_TOKENS),
            partial_tag_overlap(self._stream_buffer, self._TOOL_CALLS_START),
        )
        sendable_end = len(self._stream_buffer) - overlap
        reasoning = self._stream_buffer[:sendable_end]
        self._stream_buffer = self._stream_buffer[sendable_end:]
        return DeltaMessage(reasoning=reasoning) if reasoning else None


ReasoningParserManager.register_module(
    name=REASONING_PARSER_NAME,
    force=True,
    module=K2HorizonAnyThinkEndReasoningParser,
)
