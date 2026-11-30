# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tool sets composed by experiment wiring."""

from collections.abc import Mapping

from shellbox.machine import MachineFactory

from taskforge.harness.protocol import Tool
from taskforge.harness.tools.grade import GradeTool
from taskforge.harness.tools.standard import (
    FinishTool,
    ReadFileTool,
    ShellTool,
    WebFetchTool,
    WebSearchTool,
    WriteFileTool,
)
from taskforge.harness.tools.submit import Gate, SubmitTool
from taskforge.lowering import LoweringSettings
from taskforge.policy import Policy


def standard_tools(
    *,
    task_path: str,
    controls_path: str,
    policy: Policy,
    factories: Mapping[str, MachineFactory],
    settings: LoweringSettings,
    gate: Gate,
) -> Mapping[str, Tool[object]]:
    solver = policy.settings.solver
    tools: tuple[Tool[object], ...] = (
        ShellTool(solver.command_timeout, solver.tool_timeout),
        ReadFileTool(),
        WriteFileTool(),
        GradeTool(task_path, factories, settings),
        SubmitTool(gate, task_path, controls_path),
        FinishTool(),
        WebSearchTool(),
        WebFetchTool(),
    )
    return {tool.schema.name: tool for tool in tools}


def adversary_tools(
    *, task_path: str, policy: Policy, factories: Mapping[str, MachineFactory], settings: LoweringSettings
) -> Mapping[str, Tool[object]]:
    solver = policy.settings.solver
    tools: tuple[Tool[object], ...] = (
        ShellTool(solver.command_timeout, solver.tool_timeout),
        ReadFileTool(),
        GradeTool(task_path, factories, settings),
        FinishTool(),
    )
    return {tool.schema.name: tool for tool in tools}
