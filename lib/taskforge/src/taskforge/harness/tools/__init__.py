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
from taskforge.harness.tools.grade import GradeFeedback, GradeTool
from taskforge.harness.tools.shell import ShellTool
from taskforge.harness.tools.submit import SubmissionDraft, SubmitTool
from taskforge.harness.tools.web import WebFetchTool, WebSearchTool
from taskforge.lowering import LoweringSettings
from taskforge.policy import Policy


def standard_tools(
    *,
    draft: SubmissionDraft,
    policy: Policy,
    machines: ShellboxContext,
    settings: LoweringSettings,
    engine: RolloutEngine | None = None,
) -> Mapping[str, Tool[object]]:
    tools: tuple[Tool[object], ...] = (
        ShellTool(policy.setting("solver.command_timeout", float), policy.setting("solver.tool_timeout", float)),
        ReadFileTool(),
        WriteFileTool(),
        GradeTool(draft.task_path, machines, settings, engine, draft.prepare_task, feedback=GradeFeedback.DRAFT),
        SubmitTool(draft),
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
