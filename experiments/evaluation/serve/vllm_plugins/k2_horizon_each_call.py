# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""vLLM tool-parser plugin that parses each K2 Horizon tool call in a group on its own.

vLLM 0.34.0's ``k2_horizon`` tool parser parses a reply's ``<ifm|tool_calls>`` group as a unit. When one call
names a tool that the request does not define, or has arguments it cannot read, the parser returns the whole
group as content and no calls, so an agent that stops on a reply without tool calls, such as Pi, ends the
episode with the other calls unrun (marin-community/marin#13346).

Loading this file with ``--tool-parser-plugin`` registers ``k2_horizon_each_call``: the same parser, except that a
call that fails to parse is dropped and the other calls of its group are returned. A group in which no call
parses is returned as content, as before. Streaming responses parse each completed group with the same method.
It imports vLLM, so it runs only inside the vLLM server process.
"""

import json

from vllm.entrypoints.generate.base.protocol import ExtractedToolCallInformation, ToolCall
from vllm.logger import init_logger
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.k2_horizon_tool_parser import K2HorizonToolParser, ToolParserRequest

logger = init_logger(__name__)

TOOL_PARSER_NAME = "k2_horizon_each_call"


class K2HorizonEachCallToolParser(K2HorizonToolParser):
    """``K2HorizonToolParser`` whose group parsing drops only the calls that fail to parse."""

    def extract_tool_calls(self, model_output: str, request: ToolParserRequest) -> ExtractedToolCallInformation:
        # vLLM 0.34.0's method, except for the loop over the group's calls.
        tool_format = self._request_tool_format(request)
        if request.tool_choice == "none":
            return self._no_tool_calls(model_output)

        group_start = model_output.find(self._TOOL_CALLS_START)
        if group_start == -1:
            return self._no_tool_calls(model_output)

        body_start = group_start + len(self._TOOL_CALLS_START)
        group_end = model_output.find(self._TOOL_CALLS_END, body_start)
        if group_end == -1:
            return self._no_tool_calls(model_output)

        group_body = model_output[body_start:group_end]
        matches = list(self._TOOL_CALL_RE.finditer(group_body))
        if not matches or self._TOOL_CALL_RE.sub("", group_body).strip():
            logger.warning("Malformed K2 Horizon IFM tool-call group.")
            return self._no_tool_calls(model_output)

        tool_calls: list[ToolCall] = []
        for match in matches:
            try:
                tool_calls.append(self._make_tool_call(*self._parse_call(match.group(1), request, tool_format)))
            except (json.JSONDecodeError, TypeError, ValueError):
                logger.warning("Dropped a K2 Horizon IFM tool call that failed to parse.", exc_info=True)
        if not tool_calls:
            return self._no_tool_calls(model_output)

        suffix = model_output[group_end + len(self._TOOL_CALLS_END) :]
        return ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=tool_calls,
            content=self._content_or_none(model_output[:group_start] + suffix),
        )


ToolParserManager.register_module(TOOL_PARSER_NAME, module=K2HorizonEachCallToolParser)
