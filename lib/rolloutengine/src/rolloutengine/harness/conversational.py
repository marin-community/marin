# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501

"""Multi-turn conversational tool-use harness for NeMo-Gym's simulation environment.

Mirrors the user simulator, tool-result simulator and turn loop of NVIDIA-NeMo/Gym
``resources_servers/conversational_tool_use_simulation`` at
a1cc480b10fdb7e78c6e009057bf59959b32f613, using the policy endpoint for both simulators.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from taskcompendium.chat import assistant_message
from taskcompendium.models import (
    AssistantToolCalls,
    FunctionDefinition,
    TaskSpec,
)
from taskcompendium.submission import conversation_messages

from rolloutengine.harness.core import Harness, HarnessContext, ModelSession, UnsupportedTask
from rolloutengine.models import ContextRecovery, Prompt, RolloutLimits

CONVERSATIONAL_REQUIREMENT = "conversational_tool_use"
CONVERSATIONAL_ACTION_INTERFACE = "nemo-gym:conversational_tool_use_simulation"
CONVERSATIONAL_HARNESS = "conversational-tool-use"
TRAJECTORY_COMPLETE_INDICATOR = "###STOP###"
AGENT_TRANSFER_INDICATOR = "###TRANSFER###"
DEFAULT_FIRST_USER_MESSAGE = "I need help with my account."
DEFAULT_SIMULATOR_MAX_TOKENS = 8192
DEFAULT_MAX_AGENT_STEPS = 50

USER_SIMULATOR_SYSTEM_MESSAGE_TEMPLATE = """# Instructions
- You are playing the role of a customer contacting a customer service representative.
- The scenario that describes the customer that you are acting as and the tasks that are to be completed is included below between the <scenario> and </scenario> tags.
- Strictly follow the instructions in the scenario description.
- To start a conversation, please make a request to the customer service representative in order to complete the tasks described in the scenario.
- Generate one message at a time, maintaining natural conversation flow.
- Each message should be a message from a customer to the representative.
- The goal is to continue the conversation until the tasks are complete.
- If the tasks have been completed during the previous messages in the interaction with the customer service representative, then instead of generating a message, output just '{complete_indicator}' to indicate that the conversation should end.
- If you are transferred to another agent by the customer service representative in a previous message in the conversation, then instead of generating a message, output just '{transfer_indicator}' to indicate the transfer.

<scenario>
{customer_scenario}
</scenario>

Remember: The goal is to create realistic, natural conversations while strictly adhering to the provided instructions and maintaining character consistency."""

ENVIRONMENT_SIMULATOR_SYSTEM_MESSAGE_TEMPLATE = """# Instructions
- Your task is to generate the result of executing a tool.
- The tool is executed by a customer service representative in the context of a conversation with a customer to retrieve information or accomplish a task.
- The conversation between the customer and the representative is shown between <conversation> and </conversation> tags, with each message sent by the customer appearing between <customer> and </customer> tags, and each message sent by the customer service representative appearing between <representative> and </representative> tags.
- The way that the representative handles customer requests is described below between the <policy> and </policy> tags.
- The scenario that describes the customer and the tasks that they are trying to complete is shown below between the <scenario> and </scenario> tags.
- The definitions of the available tools are provided below between the <tools> and </tools> tags, with each tool definition appearing between <tool> and </tool> tags.

<policy>
{domain_policy}
</policy>

<scenario>
{customer_scenario}
</scenario>

<tools>
{tool_definitions}
</tools>

Please make sure that the tool execution result that you generate is consistent with the definition of the tool being executed, the information about the customer in the scenario, and the previous conversation between the customer and the representative.  Please output only the execution result of the tool that is to be executed."""


def _scenario_string(scenario: dict[str, Any], *, include_domain: bool = False) -> str:
    lines = []
    lines.append("Customer persona:")
    lines.append("\t" + str(scenario.get("customer_persona", "")))
    if include_domain:
        lines.append(f"Domain of representative: {scenario.get('representative_domain')}")
    lines.append("Reason for contacting representative:")
    lines.append("\t" + str(scenario.get("reason_for_contact", "")))
    lines.append("Customer details:")
    lines.append("\t" + str(scenario.get("customer_details", "")))
    if scenario.get("unknown_info") is not None:
        lines.append("Unknown info:")
        lines.append("\t" + str(scenario.get("unknown_info")))
    lines.append("Task instructions:")
    lines.append("\t" + str(scenario.get("task_instructions", "")))
    return "\n".join(lines)


def _tool_definition_text(tool: dict[str, Any]) -> str:
    name = str(tool.get("name", ""))
    description = tool.get("doc") if tool.get("doc") is not None else tool.get("description", "")
    parameters = tool.get("params") if tool.get("params") is not None else tool.get("parameters", {})
    returns = tool.get("returns", {})
    return (
        "<tool>\n"
        f"Name: {name}\n"
        f"Documentation: {description or ''}\n"
        f"Parameters in JSON Schema format: {json.dumps(parameters, ensure_ascii=False)}\n"
        f"Return type in JSON Schema format: {json.dumps(returns, ensure_ascii=False)}\n"
        "</tool>"
    )


ToolAdapter = Callable[[FunctionDefinition], tuple[dict[str, Any], Callable[[dict[str, Any]], bool] | None]]


def _nested_tool(function: FunctionDefinition) -> tuple[dict[str, Any], None]:
    return {"type": "function", "function": function.model_dump(exclude_none=True)}, None


@dataclass(frozen=True)
class ConversationalToolUseHarness(Harness):
    context_recovery = ContextRecovery.NEVER

    client: Any
    model: str
    simulator_max_tokens: int = DEFAULT_SIMULATOR_MAX_TOKENS
    max_agent_steps: int = DEFAULT_MAX_AGENT_STEPS
    tool_adapter: ToolAdapter = _nested_tool

    def check(self, task: TaskSpec, limits: RolloutLimits) -> None:
        requirement = task.environment_requirements.tool_providers.get(CONVERSATIONAL_REQUIREMENT)
        if requirement is None or requirement.action_interface != CONVERSATIONAL_ACTION_INTERFACE:
            raise UnsupportedTask("Conversational tool-use requires its NeMo-Gym simulation requirement")
        if not isinstance(requirement.initial_state, dict):
            raise UnsupportedTask("Conversational simulation requirement needs object initial state")
        if not task.interaction_tools:
            raise UnsupportedTask("Conversational tool-use requires the row's tools")
        if task.tool_bindings:
            raise UnsupportedTask("Conversational tool-use does not use shell tool bindings")

    async def _simulate(self, messages: list[dict[str, Any]], *, temperature: float = 1.0) -> str:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.simulator_max_tokens,
            temperature=temperature,
        )
        choices = getattr(response, "choices", None) or []
        if not choices:
            return ""
        message = choices[0].message
        text = getattr(message, "content", None) or getattr(message, "reasoning_content", None) or ""
        return str(text).strip()

    @staticmethod
    def _requirement_state(task: TaskSpec) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
        requirement = task.environment_requirements.tool_providers[CONVERSATIONAL_REQUIREMENT]
        state = requirement.initial_state
        assert isinstance(state, dict)
        policy = state.get("policy")
        scenario = state.get("customer_scenario")
        tools = state.get("tools")
        if not isinstance(policy, str) or not isinstance(scenario, dict) or not isinstance(tools, list):
            raise UnsupportedTask("Conversational simulation needs policy, customer_scenario and tools")
        return policy, scenario, [tool for tool in tools if isinstance(tool, dict)]

    async def _first_user_message(self, scenario: dict[str, Any]) -> str:
        system = USER_SIMULATOR_SYSTEM_MESSAGE_TEMPLATE.format(
            complete_indicator=TRAJECTORY_COMPLETE_INDICATOR,
            transfer_indicator=AGENT_TRANSFER_INDICATOR,
            customer_scenario=_scenario_string(scenario, include_domain=True),
        )
        try:
            text = await self._simulate(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": "Start the conversation with your request."},
                ]
            )
        except Exception:
            text = ""
        if text.startswith("Customer:"):
            text = text[len("Customer:") :].strip()
        if not text or TRAJECTORY_COMPLETE_INDICATOR in text or AGENT_TRANSFER_INDICATOR in text:
            fallback = str(scenario.get("reason_for_contact") or "").strip()
            if not fallback or TRAJECTORY_COMPLETE_INDICATOR in fallback or AGENT_TRANSFER_INDICATOR in fallback:
                fallback = DEFAULT_FIRST_USER_MESSAGE
            return fallback
        return text

    async def _next_user_message(
        self,
        scenario: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> str:
        system = USER_SIMULATOR_SYSTEM_MESSAGE_TEMPLATE.format(
            complete_indicator=TRAJECTORY_COMPLETE_INDICATOR,
            transfer_indicator=AGENT_TRANSFER_INDICATOR,
            customer_scenario=_scenario_string(scenario, include_domain=True),
        )
        messages = [{"role": "system", "content": system}]
        for message in history:
            role = message.get("role")
            content = message.get("content")
            if role not in {"user", "assistant"} or not isinstance(content, str) or not content.strip():
                continue
            if role == "user":
                messages.append({"role": "assistant", "content": f"Customer: {content}"})
            elif not message.get("tool_calls"):
                messages.append({"role": "user", "content": f"Representative: {content}"})
        if len(messages) == 1:
            messages.append({"role": "user", "content": "Start the conversation with your request."})
        try:
            text = await self._simulate(messages)
        except Exception:
            text = "Thanks. Please continue helping me with this request."
        if text.startswith("Customer:"):
            text = text[len("Customer:") :].strip()
        return text

    async def _tool_result(
        self,
        policy: str,
        scenario: dict[str, Any],
        tool_definitions: str,
        history: list[dict[str, Any]],
        call_name: str,
        arguments: Any,
    ) -> str:
        system = ENVIRONMENT_SIMULATOR_SYSTEM_MESSAGE_TEMPLATE.format(
            domain_policy=policy,
            customer_scenario=_scenario_string(scenario),
            tool_definitions=tool_definitions,
        )
        lines = []
        for message in history:
            role = message.get("role")
            if role == "user" and isinstance(message.get("content"), str):
                lines.append(f"<customer>\n{message['content']}\n</customer>")
            elif role == "assistant" and message.get("content") and not message.get("tool_calls"):
                lines.append(f"<representative>\n{message['content']}\n</representative>")
        conversation = "<conversation>\n" + "\n\n".join(lines) + "\n</conversation>\n\n" if lines else ""
        user_message = (
            f"{conversation}Tool to execute: {call_name}\n"
            f"Arguments for tool execution: {json.dumps(arguments, ensure_ascii=False)}"
        )
        try:
            text = await self._simulate(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_message},
                ]
            )
        except Exception as error:
            return json.dumps({"error": f"tool simulator failed: {error}"})
        if text.startswith("```"):
            parts = text.split("```")
            if len(parts) >= 3:
                text = parts[1].removeprefix("json").strip()
        return text or json.dumps({"output": f"Simulated result for {call_name}."})

    async def run(self, context: HarnessContext, session: ModelSession) -> None:
        task = context.task
        policy, scenario, tool_specs = self._requirement_state(task)
        tool_definitions = "\n".join(_tool_definition_text(tool) for tool in tool_specs)
        tools = {function.name: self.tool_adapter(function) for function in task.interaction_tools}
        first_user = await self._first_user_message(scenario)
        history: list[dict[str, Any]] = list(conversation_messages(task.context.events))
        history.append({"role": "user", "content": first_user})
        prompt = Prompt(
            tuple(history),
            {"tools": [tool for tool, _ in tools.values()]},
        )
        turn = await session.start(prompt)
        steps = 0
        while True:
            steps += 1
            try:
                message = assistant_message(turn.message)
            except (TypeError, ValueError):
                session.record(metrics={"invalid_assistant_message": 1.0})
                return
            history.append(turn.message)
            if isinstance(message, AssistantToolCalls):
                observations = []
                for call in message.calls:
                    if call.name not in tools or not isinstance(call.arguments, dict):
                        content = json.dumps({"error": f"Unknown tool: {call.name}"})
                    elif (validate := tools[call.name][1]) is not None and not validate(call.arguments):
                        content = json.dumps({"error": "Arguments do not match the original tool schema"})
                    else:
                        content = await self._tool_result(
                            policy, scenario, tool_definitions, history, call.name, call.arguments
                        )
                    observation = {"role": "tool", "tool_call_id": call.call_id, "content": content}
                    observations.append(observation)
                    history.append(observation)
                if steps >= self.max_agent_steps:
                    session.record(observations=tuple(observations))
                    return
                turn = await session.reply(tuple(observations), options=None, token_ids=None)
                continue
            if message.role != "assistant":
                session.record()
                return
            if steps >= self.max_agent_steps:
                session.record()
                return
            next_user = await self._next_user_message(scenario, history)
            if (
                not next_user.strip()
                or TRAJECTORY_COMPLETE_INDICATOR in next_user
                or AGENT_TRANSFER_INDICATOR in next_user
            ):
                session.record()
                return
            observation = {"role": "user", "content": next_user}
            history.append(observation)
            turn = await session.reply((observation,), options=None, token_ids=None)
