# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""What the installed agents share: their command errors, the relay that serves their turns, and one run.

Pi and OpenCode both run inside the task machine and reach the policy model through the loopback model relay.
Everything from the relay's setup to the classification of a failed command is the same for both, so it lives
here; an agent module keeps only its command lines and how it bounds a request.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import NoReturn, Protocol

from shellbox import http_service
from shellbox.http_service import HTTP_SERVICE_CAPABILITIES
from shellbox.machine import Machine
from taskcompendium.models import ProviderRequirement, TaskSpec

from rolloutengine.agents.environment import ExecResult, MachineEnvironment
from rolloutengine.agents.model_relay import ModelRelay, PromptTokenizer, serve_model_relay
from rolloutengine.agents.taskcontext import task_instruction
from rolloutengine.harness.core import Harness, HarnessContext, ModelSession
from rolloutengine.harness.external import AgentCompletion, AgentHarness
from rolloutengine.models import ContextRecovery, ModelTurn, Prompt, RolloutLimits

logger = logging.getLogger(__name__)

RELAY_PORT = 8788
"""The task machine's loopback port of the model relay: one port for whichever installed agent runs."""
RELAY_TIMEOUT_MARGIN = 30.0
"""Slack added above the model-turn deadline so RolloutEngine's turn timeout fires before the HTTP relay's 504."""
API_KEY = "EMPTY"
"""The credential an installed agent sends. The relay ignores it; the policy model's credentials stay on the host."""
PROVIDER = "hosted_vllm"
AGENT_LOGS_DIR = "/logs/agent"
"""Where an installed agent writes its output stream, which the task machine collects."""
"""The provider name both agents register for the policy model, Harbor's name for a hosted vLLM endpoint."""
OUTPUT_PREVIEW_CHARACTERS = 1000


class NonZeroAgentExitCodeError(RuntimeError):
    """An installed agent's command exited with a non-zero exit code."""

    def __init__(self, message: str, *, result: ExecResult):
        super().__init__(message)
        self.result = result


class ModelAuthenticationError(NonZeroAgentExitCodeError):
    """The agent could not authenticate to its model endpoint."""


class AgentKilledBySignalError(NonZeroAgentExitCodeError):
    """An agent's command exited with the shell's status for a signal, for example after an out-of-memory kill."""

    def __init__(self, message: str, *, signal_number: int, result: ExecResult):
        super().__init__(message, result=result)
        self.signal_number = signal_number


class ContextLengthExceededError(Exception):
    """The agent ended on a request that exceeded the model's context window."""


class InstalledAgent(Protocol):
    """An agent whose setup and run a task machine hosts."""

    async def setup(self) -> None: ...

    async def run(self, instruction: str) -> None: ...


@dataclass(frozen=True)
class InstalledAgentHarness(Harness):
    """A harness that runs an installed agent the task machine hosts, with the task's MCP servers.

    ``check`` accepts the task's ``mcp:v1`` tool providers, which ``mcp_filter`` maps to the servers the agent's
    own tool extension serves, and otherwise applies ``AgentHarness.check``. The task context must be one user
    instruction.
    """

    required_machine_capabilities = HTTP_SERVICE_CAPABILITIES

    harness: AgentHarness
    name: str
    mcp_filter: Callable[[Mapping[str, ProviderRequirement]], Mapping[str, object]]

    @property
    def context_recovery(self) -> ContextRecovery:
        return self.harness.context_recovery

    def check(self, task: TaskSpec, limits: RolloutLimits) -> None:
        task_instruction(task, agent=self.name)
        requirements = task.environment_requirements
        servers = self.mcp_filter(requirements.tool_providers)
        others = {name: provider for name, provider in requirements.tool_providers.items() if name not in servers}
        self.harness.check(
            task.model_copy(
                update={"environment_requirements": requirements.model_copy(update={"tool_providers": others})}
            ),
            limits,
        )

    async def run(self, context: HarnessContext, session: ModelSession) -> None:
        await self.harness.run(context, session)


class AgentCommands:
    """One installed agent's commands in a task machine: its environment and its error classification."""

    def __init__(
        self, environment: MachineEnvironment, extra_env: Mapping[str, str], *, redactions: Sequence[str] = ()
    ) -> None:
        self.environment = environment
        self.extra_env = dict(extra_env)
        self.redactions = tuple(redactions)

    def truncate_output(self, text: str | None) -> str:
        if not text:
            return "None"
        for secret in self.redactions:
            text = text.replace(secret, "<redacted>")
        if len(text) > OUTPUT_PREVIEW_CHARACTERS:
            return "[truncated] ... " + text[-OUTPUT_PREVIEW_CHARACTERS:]
        return text

    async def exec(self, command: str, *, user: str | None = None, env: Mapping[str, str] | None = None) -> ExecResult:
        """Run ``command`` with the agent environment; raise on a non-zero exit."""
        result = await self.environment.exec(
            command=f"set -o pipefail; {command}", user=user, env={**(env or {}), **self.extra_env}
        )
        if result.return_code == 0:
            return result
        # The output comes before the command, whose instruction can fill a failure record's message.
        message = (
            f"Command failed (exit {result.return_code})\n"
            f"stderr: {self.truncate_output(result.stderr)}\n"
            f"stdout: {self.truncate_output(result.stdout)}\n"
            f"command: {command}"
        )
        # A return code of 128 + N (N in 1..64) is the shell's convention for "terminated by signal N".
        if 128 < result.return_code <= 128 + 64:
            raise AgentKilledBySignalError(message, signal_number=result.return_code - 128, result=result)
        raise NonZeroAgentExitCodeError(message, result=result)

    async def exec_as_root(self, command: str) -> ExecResult:
        return await self.exec(command, user="root")

    async def exec_as_agent(self, command: str, env: Mapping[str, str] | None = None) -> ExecResult:
        return await self.exec(command, env=env)


async def run_agent_setup(name: str, *, setup_timeout: float | None, steps: Callable[[], Awaitable[None]]) -> None:
    """Run an agent's setup steps under its timeout, reporting which agent timed out."""
    try:
        async with asyncio.timeout(setup_timeout):
            await steps()
    except TimeoutError as error:
        raise TimeoutError(f"{name} setup timed out after {setup_timeout} seconds") from error


async def check_agent_version(name: str, commands: "AgentCommands", *, command: str, version: str | None) -> str:
    """Check the agent command's version against its pin and return the version it reports."""
    result = await commands.exec_as_agent(command=command)
    reported = result.stdout.strip().splitlines()[-1].strip()
    if version is not None and reported != version:
        raise RuntimeError(f"Image provides {name} {reported}, but the agent requires {version}")
    return reported


def raise_classified_agent_failure(
    name: str, error: NonZeroAgentExitCodeError, *, authentication_marker: str, context_marker: str
) -> NoReturn:
    """Re-raise a command failure as the agent's authentication or context-length error when its markers name it."""
    error_lines = (error.result.stderr or "").lower().splitlines()
    if authentication_marker.lower() in error_lines:
        raise ModelAuthenticationError(
            f"{name} could not authenticate to its model endpoint", result=error.result
        ) from error
    if context_marker.lower() in error_lines:
        raise ContextLengthExceededError(f"{name} exceeded the model's served context window") from error
    raise error


def relay_request_timeout(limits: RolloutLimits) -> float:
    """Return the relay request timeout, extending past any configured turn deadline so RolloutEngine fires first."""
    budget = limits.model_turn_timeout or limits.total_turn_timeout or limits.attempt_timeout
    if budget is None:
        return http_service.REQUEST_TIMEOUT
    return max(http_service.REQUEST_TIMEOUT, budget + RELAY_TIMEOUT_MARGIN)


async def run_installed_agent(
    name: str,
    *,
    agent: InstalledAgent,
    context: HarnessContext,
    machine: Machine,
    instruction: str,
    complete: AgentCompletion,
    tokenize: PromptTokenizer,
    relay_port: int,
    setup_timeout: float | None,
    connection_marker: str,
) -> None:
    """Run ``agent`` on ``instruction`` through the task machine's model relay.

    Signal kills, authentication errors, and host failures that the relay recorded fail the attempt. A
    context-length exit and an ordinary non-zero exit after a completed turn let the engine grade the agent's
    work. A transport failure before a completed turn raises ``ConnectionError``; any other failure before a
    completed turn propagates.
    """
    completed_turn = False

    async def relayed_complete(prompt: Prompt) -> ModelTurn:
        nonlocal completed_turn
        turn = await complete(prompt)
        completed_turn = True
        return turn

    relay = ModelRelay(relayed_complete, tokenize)
    async with serve_model_relay(machine, relay, port=relay_port, request_timeout=relay_request_timeout(context.limits)):
        await agent.setup()
        if setup_timeout is not None:
            context.begin_turn_budget()
        try:
            await agent.run(instruction)
        except (AgentKilledBySignalError, ModelAuthenticationError):
            raise
        except (NonZeroAgentExitCodeError, ContextLengthExceededError) as error:
            if relay.upstream_failure is not None:
                # The agent stopped after the host failed its request, so the attempt fails with the host's error.
                raise relay.upstream_failure from error
            if not completed_turn and isinstance(error, NonZeroAgentExitCodeError):
                if connection_marker in error.result.stderr.splitlines():
                    raise ConnectionError(f"{name}'s first model turn failed in transport: {error}") from error
                raise
            logger.warning("%s failed in attempt %s; grading its work: %s", name, context.rollout_id, error)
