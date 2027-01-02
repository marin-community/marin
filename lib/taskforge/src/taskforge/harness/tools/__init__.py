# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tool sets composed by experiment wiring."""

from collections.abc import Mapping
from types import MappingProxyType

from rolloutengine.engine import RolloutEngine
from shellbox.context import ShellboxContext

from taskforge.harness.protocol import Tool
from taskforge.harness.tools.files import ReadFileTool, WriteFileTool
from taskforge.harness.tools.finish import FinishTool
from taskforge.harness.tools.grade import GradeTool
from taskforge.harness.tools.shell import ShellTool
from taskforge.harness.tools.submit import Gate, SubmitTool
from taskforge.harness.tools.web import WebFetchTool, WebSearchTool
from taskforge.lowering import LoweringSettings
from taskforge.policy import Policy


def standard_tools(
    *,
    task_path: str,
    controls_path: str,
    policy: Policy,
    machines: ShellboxContext,
    settings: LoweringSettings,
    gate: Gate,
    engine: RolloutEngine | None = None,
) -> Mapping[str, Tool[object]]:
    tools: tuple[Tool[object], ...] = (
        ShellTool(policy.setting("solver.command_timeout", float), policy.setting("solver.tool_timeout", float)),
        ReadFileTool(),
        WriteFileTool(),
        GradeTool(task_path, machines, settings, engine),
        SubmitTool(gate, task_path, controls_path),
        FinishTool(),
        WebSearchTool(),
        WebFetchTool(),
    )
    return MappingProxyType({tool.schema.name: tool for tool in tools})


def adversary_tools(
    *,
    task_path: str,
    policy: Policy,
    machines: ShellboxContext,
    settings: LoweringSettings,
    engine: RolloutEngine | None = None,
) -> Mapping[str, Tool[object]]:
    tools: tuple[Tool[object], ...] = (
        ShellTool(policy.setting("solver.command_timeout", float), policy.setting("solver.tool_timeout", float)),
        ReadFileTool(),
        GradeTool(task_path, machines, settings, engine),
        FinishTool(),
    )
    return MappingProxyType({tool.schema.name: tool for tool in tools})
