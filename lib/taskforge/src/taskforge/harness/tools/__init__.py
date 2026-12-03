# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tool sets composed by experiment wiring."""

from collections.abc import Mapping
from types import MappingProxyType

from taskforge.harness.protocol import Tool
from taskforge.harness.tools.files import ReadFileTool, WriteFileTool
from taskforge.harness.tools.finish import FinishTool
from taskforge.harness.tools.shell import ShellTool
from taskforge.harness.tools.web import WebFetchTool, WebSearchTool
from taskforge.policy import Policy


def standard_tools(policy: Policy) -> Mapping[str, Tool[object]]:
    tools: tuple[Tool[object], ...] = (
        ShellTool(policy.setting("solver.command_timeout", float), policy.setting("solver.tool_timeout", float)),
        ReadFileTool(),
        WriteFileTool(),
        FinishTool(),
        WebSearchTool(),
        WebFetchTool(),
    )
    return MappingProxyType({tool.schema.name: tool for tool in tools})


def adversary_tools(policy: Policy) -> Mapping[str, Tool[object]]:
    tools: tuple[Tool[object], ...] = (
        ShellTool(policy.setting("solver.command_timeout", float), policy.setting("solver.tool_timeout", float)),
        ReadFileTool(),
        FinishTool(),
    )
    return MappingProxyType({tool.schema.name: tool for tool in tools})
