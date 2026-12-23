"""Tool parsers that SkyRL adds to vLLM. Importing this module registers them."""

import re

from verifyit.reasoning_markup import REASONING_DELIMITERS
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import ExtractedToolCallInformation
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser

_THINKING_END = re.compile("|".join(re.escape(end) for _, end in REASONING_DELIMITERS))


@ToolParserManager.register_module("hermes_after_thinking")
class HermesAfterThinkingToolParser(Hermes2ProToolParser):
    """Read Hermes tool calls from the text after a reply's last closing thinking marker.

    ``hermes`` runs none of a reply's calls when any ``<tool_call>`` in it is malformed, so a call drafted in the
    thinking cancels the real one. A reply that never closes its thinking is read whole, as ``hermes`` reads it:
    vLLM's ``grug`` reasoning parser would take all of it for thinking and run none of its calls. Streamed replies
    are parsed as ``hermes`` parses them.
    """

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        start = max((end.end() for end in _THINKING_END.finditer(model_output)), default=0)
        extracted = super().extract_tool_calls(model_output[start:], request)
        content = model_output[:start] + (extracted.content or "")
        return extracted.model_copy(update={"content": content or None})
