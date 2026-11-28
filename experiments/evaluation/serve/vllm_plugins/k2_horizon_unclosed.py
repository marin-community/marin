# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""vLLM reasoning-parser plugin that keeps K2 Horizon's cut-off reasoning out of the answer.

K2 Horizon's chat template opens a think block in the prompt. vLLM's ``k2_horizon`` reasoning parser
returns a non-streaming reply that has no end marker as all content, so a reply cut off at its token
cap returns its unfinished reasoning as the answer. At reasoning effort ``low`` the model often
closes its ``<ifm|think_faster>`` block with ``</ifm|think>``, which that parser leaves in the answer
together with the reasoning before it.

Loading this file with ``--reasoning-parser-plugin`` registers the reasoning parser
``k2_horizon_unclosed``: the ``k2_horizon`` parser whose non-streaming parse ends reasoning at the
end marker of any effort, and returns a reply with no end marker as all reasoning when the prompt
left reasoning open and generation stopped without K2's stop token. A reply that stops on its own
without an end marker stays content, as K2 often answers that way at effort ``low``. Streaming,
which already keeps an unclosed reply in reasoning, and the engine's structured-output gate are
unchanged. The file imports vLLM, so it runs only inside vLLM server and engine processes.
"""

from collections.abc import Sequence
from typing import Any

from vllm.entrypoints.generate.base.protocol import FunctionCall
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser import ParserManager
from vllm.parser.abstract_parser import DelegatingParser, Parser
from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.k2_horizon_reasoning_parser import K2HorizonReasoningParser
from vllm.tokenizers import TokenizerLike

REASONING_PARSER_NAME = "k2_horizon_unclosed"
# K2 Horizon's generation_config eos_token_id: end of text and the chat template's end of turn.
STOP_TOKENS = ("<|ifm|endoftext|>", "<|ifm|im_end|>")


class UnclosedK2HorizonReasoningParser(K2HorizonReasoningParser):
    """``K2HorizonReasoningParser`` that ends reasoning at any effort's end marker and keeps a
    cut-off reply's open reasoning as reasoning."""

    def __init__(self, tokenizer: TokenizerLike, *args: Any, **kwargs: Any):
        super().__init__(tokenizer, *args, **kwargs)
        self._end_markers = tuple(end for _, end in self._EFFORT_TOKENS.values())
        self._prompt_opens_reasoning = False
        # Set by ``UnclosedK2HorizonParser.parse`` from the generated token IDs.
        self.output_cut_off = False

    def set_prompt_token_ids(self, prompt_token_ids: Sequence[int]) -> None:
        self._prompt_opens_reasoning = self.start_token_id in prompt_token_ids and not self.is_reasoning_end(
            prompt_token_ids
        )

    def _split_model_output(self, model_output: str) -> tuple[str, str | None]:
        output = self._without_generated_start(model_output)
        if self.end_token not in output:
            found = [(i, m) for m in (*self._end_markers, self._TOOL_CALLS_START) if (i := output.find(m)) >= 0]
            if found:
                index, marker = min(found)
                if marker != self._TOOL_CALLS_START:
                    return output[:index], output[index + len(marker) :] or None
            elif self.output_cut_off and (self._prompt_opens_reasoning or model_output.startswith(self.start_token)):
                return output, None
        return super()._split_model_output(model_output)


class UnclosedK2HorizonParser(DelegatingParser):
    """Tell ``UnclosedK2HorizonReasoningParser`` whether a non-streaming reply hit its token cap."""

    def parse(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
        enable_auto_tools: bool = False,
        model_output_token_ids: Sequence[int] = (),
    ) -> tuple[str | None, str | None, list[FunctionCall] | None]:
        reasoning_parser = self._reasoning_parser
        assert isinstance(reasoning_parser, UnclosedK2HorizonReasoningParser)
        # vLLM keeps the stop token in the generated token IDs; a reply cut off at its cap ends without one.
        stop_token_ids = {reasoning_parser.vocab[token] for token in STOP_TOKENS}
        reasoning_parser.output_cut_off = (
            bool(model_output_token_ids) and model_output_token_ids[-1] not in stop_token_ids
        )
        return super().parse(model_output, request, enable_auto_tools, model_output_token_ids)


_previous_get_parser = ParserManager.get_parser


def _get_parser(
    cls,
    tool_parser_name: str | None = None,
    reasoning_parser_name: str | None = None,
    *args,
    **kwargs,
) -> type[Parser] | None:
    """Select ``UnclosedK2HorizonParser`` for ``REASONING_PARSER_NAME`` and pass other names through.

    vLLM composes a generic delegating parser for this name, whose ``parse`` does not hand the
    generated token IDs to the reasoning parser. vLLM can import this file more than once; each import
    wraps the previous selector, which passes every other name through unchanged.
    """
    parser = _previous_get_parser(tool_parser_name, reasoning_parser_name, *args, **kwargs)
    if reasoning_parser_name != REASONING_PARSER_NAME:
        return parser
    assert parser is not None and issubclass(parser, DelegatingParser), parser
    return type(
        UnclosedK2HorizonParser.__name__,
        (UnclosedK2HorizonParser,),
        {
            "reasoning_parser_cls": parser.reasoning_parser_cls,
            "tool_parser_cls": parser.tool_parser_cls,
            "tool_strict_level": parser.tool_strict_level,
        },
    )


ParserManager.get_parser = classmethod(_get_parser)
ReasoningParserManager.register_module(REASONING_PARSER_NAME, module=UnclosedK2HorizonReasoningParser)
