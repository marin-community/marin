# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The built-in shell harness.

This supplies a single shell tool on the task machine as well as specified host tools.
"""

import json
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol

from pydantic import JsonValue
from shellbox.machine import DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES, Machine
from taskcompendium.chat import assistant_message
from taskcompendium.models import (
    ANSWER_CALL_NAME,
    CONVERSATION_ANSWERS,
    TOOL_ARGUMENTS_OBJECT_ERROR,
    AnswerCall,
    AnswerType,
    AssistantToolCalls,
    ConversationToolCall,
    FinalAction,
    FunctionCall,
    FunctionDefinition,
    ImageInput,
    ProviderRequirement,
    TaskSpec,
)
from taskcompendium.runtime.shell import BoundShellTool, ShellToolConfig, resolve_shell_tool, run_shell_call
from taskcompendium.submission import (
    answer_call_tool,
    conversation_messages,
    require_submission_compatibility,
    submission_instruction,
)

from rolloutengine.harness.core import Harness, HarnessContext, ModelSession, UnsupportedTask
from rolloutengine.models import (
    DESKTOP_ACTION_INTERFACE,
    LENGTH_STOP_REASON,
    ContextRecovery,
    EventSink,
    Prompt,
    RolloutLimits,
    ToolCallCompleted,
    Transition,
)
from rolloutengine.tool_stall import ToolAction
from rolloutengine.validation import task_requires_image_observations

UNKNOWN_TOOL_ERROR = "Unknown tool"
DEFAULT_SHELL_TOOL = ShellToolConfig()
WORKSPACE_INSTRUCTION = (
    "Use the {tool_name} tool to inspect and change the workspace. Send a final response when the task is completed."
)
SHELL_COMPLETION_INSTRUCTION = "When you are finished, emit a reply with no tool calls."
_WAIT_COMMANDS = frozenset({"ps", "sleep", "wait"})
_JOBS_LIST_ARGUMENT = re.compile(r"--|-[lnprs]+|%\S*")
_SHELL_SYNTAX = re.compile(r"[;&|<>`$()\\\n\r]")
_QUOTED_SHELL_VARIABLE = re.compile(r'(?<!\S)"\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\})"(?=\s|$)', re.ASCII)


@dataclass(frozen=True)
class ToolContext:
    """The attempt's task machine and the task requirement a provider session serves."""

    machine: Machine | None
    requirement: ProviderRequirement


@dataclass(frozen=True)
class ToolCallResult:
    """A tool observation; ``done`` ends the rollout after this call, and later calls of the turn do not run."""

    content: str
    done: bool = False
    image: ImageInput | None = None
    """An image observation delivered as an OpenAI ``image_url`` block after the tool message."""


class ToolProviderSession(Protocol):
    """One attempt's provider state for one task requirement."""

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult: ...

    async def close(self) -> None: ...


class ToolProvider(Protocol):
    """Host tools for one action interface, served beside the shell tool."""

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        """The functions advertised to the model for one task requirement."""
        ...

    async def open(self, context: ToolContext) -> ToolProviderSession:
        """Start the state of one attempt, typically from ``context.requirement.initial_state``."""
        ...


NO_TOOLS: Mapping[str, ToolProvider] = MappingProxyType({})


def task_prompt(
    task: TaskSpec, shell_tool: BoundShellTool | None, provider_tools: tuple[FunctionDefinition, ...]
) -> Prompt:
    """Render only public task fields, with the answer format's instruction and tools.

    Provider tools that the task already declares as interaction tools are advertised once.
    """
    answer_format = task.answer_format
    messages = conversation_messages(task.context.events)
    options: dict[str, Any] = {}
    tools: list[dict[str, Any]] = [
        {"type": "function", "function": function.model_dump(exclude_none=True)}
        for function in (*task.final_tools, *task.interaction_tools)
    ]
    if task.answer_type in CONVERSATION_ANSWERS:
        require_submission_compatibility(task)
        instruction = submission_instruction(answer_format)
        if instruction:
            messages.append({"role": "user", "content": instruction})
        if isinstance(answer_format, AnswerCall):
            tools.append(answer_call_tool())
            if not task.final_tools:
                options.update(tool_choice="required", parallel_tool_calls=False)
        if isinstance(answer_format, FinalAction):
            if answer_format.require_call:
                options["tool_choice"] = "required"
            if answer_format.max_calls == 1:
                options["parallel_tool_calls"] = False
    if shell_tool is not None:
        if not task.tool_bindings:
            tools.append({"type": "function", "function": shell_tool.definition.model_dump(exclude_none=True)})
        if task.answer_type == AnswerType.WORKSPACE_STATE:
            messages.append(
                {"role": "user", "content": WORKSPACE_INSTRUCTION.format(tool_name=shell_tool.definition.name)}
            )
        elif task.answer_type not in CONVERSATION_ANSWERS:
            messages.append({"role": "user", "content": SHELL_COMPLETION_INSTRUCTION})
    tools.extend(
        {"type": "function", "function": function.model_dump(exclude_none=True)}
        for function in provider_tools
        if function not in task.interaction_tools
    )
    if tools:
        options["tools"] = tools
    return Prompt(tuple(messages), options)


@dataclass(frozen=True)
class _ProviderTool:
    """One advertised function and the provider that serves it for a named task requirement."""

    definition: FunctionDefinition
    provider: ToolProvider
    requirement_name: str
    requirement: ProviderRequirement


def _provider_tools(
    task: TaskSpec, shell_tool: BoundShellTool | None, providers: Mapping[str, ToolProvider]
) -> dict[str, _ProviderTool]:
    """Bind each task provider requirement to a registered provider and reject tool name collisions."""
    reserved = {function.name for function in task.final_tools}
    if isinstance(task.answer_format, AnswerCall):
        reserved.add(ANSWER_CALL_NAME)
    if shell_tool is not None:
        reserved.add(shell_tool.definition.name)
    bound: dict[str, _ProviderTool] = {}
    for name, requirement in task.environment_requirements.tool_providers.items():
        if requirement.action_interface not in providers:
            message = f"No tool provider is registered for action interface {requirement.action_interface!r}"
            if requirement.action_interface == DESKTOP_ACTION_INTERFACE:
                message = (
                    f"Desktop-mode tasks require a registered {DESKTOP_ACTION_INTERFACE!r} tool provider: {message}"
                )
            raise UnsupportedTask(message)
        provider = providers[requirement.action_interface]
        for definition in provider.tools(requirement):
            if definition.name in reserved or definition.name in bound:
                raise UnsupportedTask(f"Provider tool collides with another advertised tool: {definition.name}")
            bound[definition.name] = _ProviderTool(definition, provider, name, requirement)
    return bound


@dataclass(frozen=True, kw_only=True)
class ShellHarness(Harness):
    """Serve a shell tool on the task machine and host tools from registered providers, and end on a final response."""

    context_recovery = ContextRecovery.NEVER

    command_timeout: float | None
    """The limit of each shell command. A timed-out command returns an observation, and the model can continue."""
    output_limit_bytes: int = DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES
    """The most bytes of stdout, and of stderr, that a shell command returns to the model."""
    shell_tool: ShellToolConfig = DEFAULT_SHELL_TOOL
    """The shell interface for tasks that declare the shell capability without binding a tool of their own."""
    tools: Mapping[str, ToolProvider] = NO_TOOLS
    """The provider that serves each ``ProviderRequirement.action_interface``."""

    def __post_init__(self) -> None:
        if self.command_timeout is not None and not (math.isfinite(self.command_timeout) and self.command_timeout > 0):
            raise ValueError(f"The command timeout must be a positive, finite number: {self.command_timeout!r}")
        # Machines treat a negative limit differently, for example ShellSim slices with it and returns most of a stream.
        if self.output_limit_bytes <= 0:
            raise ValueError(f"The output limit must be a positive number of bytes: {self.output_limit_bytes!r}")

    def check(self, task: TaskSpec, limits: RolloutLimits) -> None:
        shell_tool = resolve_shell_tool(task, self.shell_tool)
        turn_limit = limits.tool_turn_timeout
        if self.command_timeout is not None and turn_limit is not None and self.command_timeout >= turn_limit:
            raise ValueError("The command timeout must be less than the tool-turn timeout")
        provider_tools = _provider_tools(task, shell_tool, self.tools)
        desktop_task = task_requires_image_observations(task)
        if desktop_task and DESKTOP_ACTION_INTERFACE not in self.tools:
            raise UnsupportedTask(f"Desktop-mode tasks require a registered {DESKTOP_ACTION_INTERFACE!r} tool provider")
        for tool in task.interaction_tools:
            if shell_tool is not None and tool.name == shell_tool.definition.name:
                continue
            if tool.name not in provider_tools:
                detail = f" (desktop-mode tasks require {DESKTOP_ACTION_INTERFACE!r})" if desktop_task else ""
                raise NotImplementedError(f"No shell binding or registered tool provider serves {tool.name!r}{detail}")
            if tool != provider_tools[tool.name].definition:
                raise UnsupportedTask(f"Interaction tool {tool.name!r} differs from its provider's definition")

    async def run(self, context: HarnessContext, session: ModelSession) -> None:
        task, machine = context.task, context.machine
        shell_tool = resolve_shell_tool(task, self.shell_tool)
        provider_tools = _provider_tools(task, shell_tool, self.tools)
        if shell_tool is not None and machine is None:
            raise ValueError("Shell tools require a task machine")
        sessions: dict[str, ToolProviderSession] = {}
        tools: dict[str, ToolProviderSession] = {}
        if machine is not None and shell_tool is not None:
            tools[shell_tool.definition.name] = _ShellToolSession(
                machine, shell_tool, self.command_timeout, self.output_limit_bytes
            )
        for name, bound in provider_tools.items():
            if bound.requirement_name not in sessions:
                provider_session = await bound.provider.open(ToolContext(machine, bound.requirement))
                context.cleanup.push("tool_provider_close", provider_session.close)
                sessions[bound.requirement_name] = provider_session
            tools[name] = sessions[bound.requirement_name]
        definitions = tuple(tool.definition for tool in provider_tools.values())
        turn = await session.start(task_prompt(task, shell_tool, definitions))
        while True:
            try:
                message = assistant_message(turn.message)
            except (TypeError, ValueError):
                session.record(metrics={"invalid_assistant_message": 1.0})
                return
            if (
                not isinstance(message, AssistantToolCalls)
                or (machine is None and not tools)
                or turn.stop_reason == LENGTH_STOP_REASON
            ):
                session.record()
                return
            transition = await _call_tools(task, tools, context.events, message.calls)
            if transition.done:
                session.record(observations=transition.observations, metrics=transition.metrics)
                return
            actions = (
                tuple(_tool_action(call, shell_tool) for call in message.calls)
                if context.limits.repeat_stall_copies is not None
                else ()
            )
            turn = await session.reply(transition.observations, tool_actions=actions)


class _ShellToolSession:
    """Serve the shell tool as a ``ToolProviderSession`` that runs commands on the task machine."""

    def __init__(self, machine: Machine, tool: BoundShellTool, command_timeout: float | None, output_limit_bytes: int):
        self.machine = machine
        self.tool = tool
        self.command_timeout = command_timeout
        self.output_limit_bytes = output_limit_bytes

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        call = FunctionCall(name=name, arguments=arguments)
        observation = await run_shell_call(
            self.machine, call, self.tool, timeout=self.command_timeout, output_limit_bytes=self.output_limit_bytes
        )
        return ToolCallResult(observation)

    async def close(self) -> None:
        pass


async def _call_tools(
    task: TaskSpec,
    tools: Mapping[str, ToolProviderSession],
    events: EventSink,
    calls: tuple[ConversationToolCall, ...],
) -> Transition:
    """Dispatch one turn's calls in order, stopping at a final tool or answer."""
    observations = []
    images = []
    final_tools = {function.name for function in task.final_tools}
    for call in calls:
        answer_call = isinstance(task.answer_format, AnswerCall) and call.name == ANSWER_CALL_NAME
        if call.name in final_tools or answer_call:
            return Transition(done=True, observations=tuple(observations))
        started = time.monotonic()
        if not isinstance(call.arguments, dict):
            result = ToolCallResult(json.dumps({"error": TOOL_ARGUMENTS_OBJECT_ERROR}))
        elif call.name not in tools:
            result = ToolCallResult(json.dumps({"error": f"{UNKNOWN_TOOL_ERROR}: {call.name}"}))
        else:
            result = await tools[call.name].call(call.name, call.arguments)
        events.emit(
            ToolCallCompleted(
                call.call_id, call.name, len(result.content.encode()), result.done, time.monotonic() - started
            ),
        )
        observations.append(
            {
                "role": "tool",
                "tool_call_id": call.call_id,
                "content": result.content,
            }
        )
        if result.done:
            return Transition(done=True, observations=tuple(observations))
        if result.image is not None:
            images.extend(
                (
                    {"type": "text", "text": f"Image returned by {call.name} ({call.call_id})."},
                    {"type": "image_url", "image_url": {"url": result.image.data_url()}},
                )
            )
    if images:
        observations.append({"role": "user", "content": images})
    return Transition(done=False, observations=tuple(observations))


def _tool_action(call: ConversationToolCall, shell: BoundShellTool | None) -> ToolAction:
    command = (
        call.arguments.get(shell.command_parameter)
        if shell is not None and call.name == shell.definition.name and isinstance(call.arguments, dict)
        else None
    )
    return ToolAction(
        call.name,
        json.dumps(call.arguments, sort_keys=True),
        is_wait=isinstance(command, str) and _is_wait_command(command),
    )


def _is_wait_command(command: str) -> bool:
    """Recognize an empty command, a simple wait, or a process poll."""
    command = command.strip()
    if not command:
        return True
    executable, *arguments = command.split()
    if executable == "jobs":
        is_poll = all(_JOBS_LIST_ARGUMENT.fullmatch(argument) for argument in arguments)
    else:
        is_poll = executable in _WAIT_COMMANDS
    return is_poll and _SHELL_SYNTAX.search(_QUOTED_SHELL_VARIABLE.sub("", command)) is None
