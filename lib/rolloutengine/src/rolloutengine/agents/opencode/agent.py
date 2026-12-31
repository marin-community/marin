# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Harbor's installed OpenCode agent as a RolloutEngine harness.

The agent keeps Harbor's installed-OpenCode behavior (``harbor.agents.installed.opencode``, Apache-2.0; see
``rolloutengine.agents.opencode``): the OpenAI-compatible provider it registers for the policy model, the
per-model context and output limits it compacts and asks for, its ``opencode run --format=json`` command line,
and its classification of context-window and authentication failures. The task machine replaces Harbor's
environment, and the harness's ``complete`` replaces the host-authenticated endpoint behind Harbor's model
relay, so the rollout records every request OpenCode sends.
"""

import asyncio
import json
import logging
import shlex
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shellbox import http_service
from shellbox.http_service import HTTP_SERVICE_CAPABILITIES
from taskcompendium.models import TaskSpec

from rolloutengine.agents.bundle import NodeBundle, bin_directory, install_bundle
from rolloutengine.agents.environment import ExecResult, MachineEnvironment
from rolloutengine.agents.model_relay import ModelRelay, serve_model_relay
from rolloutengine.agents.taskcontext import mcp_servers, task_instruction
from rolloutengine.harness.core import Harness, HarnessContext, ModelSession
from rolloutengine.harness.external import AgentCompletion, AgentHarness, LengthStopPolicy, ReplyMatch
from rolloutengine.models import ContextRecovery, ModelTurn, Prompt, RolloutLimits

logger = logging.getLogger(__name__)

OPENCODE_HARNESS = "opencode"
PROVIDER = "hosted_vllm"
"""OpenCode's provider name for the policy model, Harbor's name for a hosted vLLM endpoint."""
PROVIDER_DISPLAY_NAME = "Hosted vLLM"
OPENAI_COMPATIBLE_PACKAGE = "@ai-sdk/openai-compatible"
"""The provider package OpenCode installs to call an OpenAI-compatible endpoint with chat completions."""
RELAY_PORT = 8788
"""The task machine's loopback port of the model relay: Harbor's candidate-model relay port."""
RELAY_TIMEOUT_MARGIN = 30.0
"""Slack added above the model-turn deadline so RolloutEngine's turn timeout fires before the HTTP relay's 504."""
API_KEY = "EMPTY"
"""The credential that OpenCode sends. The relay ignores it; the policy model's credentials stay on the host."""
AGENT_LOGS_DIR = "/logs/agent"
INSTALLED_AGENT_DIR = "/opt/harbor-opencode"
"""Where the pinned bundle lands, with its ``bin`` holding OpenCode and Node."""
OUTPUT_FILENAME = "opencode.txt"
CONFIG_RELATIVE_PATH = ".config/opencode/opencode.json"
TITLE_AGENT = "title"
"""OpenCode's session-title agent. It asks the model for a name beside the episode's first request, which the model
relay refuses as an overlapping request, and a run keeps no session to name, so every configuration disables it."""
DISABLED_SUBAGENTS = (TITLE_AGENT, "explore", "general", "summary")
"""OpenCode background/subagent roles that send concurrent model requests; disabled because ModelRelay serves one
request at a time."""
CONFIG_MARGIN_TOKENS = 1024
"""Room left in a model's context limit for the chat template's own tokens, above the prompt OpenCode keeps."""
AUTHENTICATION_FAILURE_MARKER = "HARBOR_OPENCODE_MODEL_AUTHENTICATION_ERROR"
CONTEXT_LENGTH_FAILURE_MARKER = "HARBOR_OPENCODE_CONTEXT_LENGTH_EXCEEDED"
CONNECTION_FAILURE_MARKER = "HARBOR_OPENCODE_MODEL_CONNECTION_ERROR"
ERROR_MESSAGE_PREFIX = "HARBOR_OPENCODE_ERROR"
OUTPUT_PREVIEW_CHARACTERS = 1000
NODE_URL = "https://nodejs.org/dist/v22.24.0/node-v22.24.0-linux-x64.tar.xz"
NODE_SHA256 = "d97f6cf3dcda8aac8401ffc168b0e6b6debb387a10816752e40e4bc88de33fa2"
OPENCODE_INSTALL = NodeBundle(node_url=NODE_URL, node_sha256=NODE_SHA256, package="opencode-ai@1.19.6", version="1.19.6")
"""The pinned OpenCode bundle a task image that ships none receives, as Harbor installs it with npm."""
MCP_OAUTH = False
"""OpenCode's browser OAuth for a remote MCP server, which a benchmark run cannot complete."""
VALIDATE_OUTPUT_SCRIPT = (
    """
const readline = require("readline");
let lastError;
const lines = readline.createInterface({ input: process.stdin });
lines.on("line", (line) => {
  process.stdout.write(line + "\\n");
  try {
    const event = JSON.parse(line);
    if (event.type !== "error") return;
    const error = event.error;
    if (typeof error === "string") {
      lastError = { name: "", message: error };
    } else if (error && typeof error === "object") {
      const data = error.data && typeof error.data === "object" ? error.data : {};
      lastError = {
        name: String(error.name ?? ""),
        message: String(data.message ?? data.responseBody ?? ""),
      };
    } else {
      lastError = { name: "", message: String(error) };
    }
  } catch {
    // OpenCode can mix diagnostics into its JSON stream. Preserve them without
    // treating unstructured text as an error event.
  }
});
lines.on("close", () => {
  if (lastError === undefined) return;
  const haystack = `${lastError.name} ${lastError.message}`.toLowerCase();
  process.stderr.write("__ERROR_PREFIX__: " + `${lastError.name}: ${lastError.message}`.slice(0, 500) + "\\n");
  if (/contextoverflow|maximum context length|context_length_exceeded/.test(haystack)) {
    process.stderr.write("__CONTEXT_LENGTH_FAILURE_MARKER__\\n");
  } else if (/authenticationerror|authentication error|invalid api key|unauthorized/.test(haystack)) {
    process.stderr.write("__AUTHENTICATION_FAILURE_MARKER__\\n");
  } else if (/cannot connect|econn|connection error|fetch failed|request timed out|socket/.test(haystack)) {
    process.stderr.write("__CONNECTION_FAILURE_MARKER__\\n");
  }
  process.exitCode = 1;
});
""".replace(
        "__ERROR_PREFIX__", ERROR_MESSAGE_PREFIX
    )
    .replace("__CONTEXT_LENGTH_FAILURE_MARKER__", CONTEXT_LENGTH_FAILURE_MARKER)
    .replace("__AUTHENTICATION_FAILURE_MARKER__", AUTHENTICATION_FAILURE_MARKER)
    .replace("__CONNECTION_FAILURE_MARKER__", CONNECTION_FAILURE_MARKER)
    .strip()
)
REGISTER_CONFIG_SCRIPT = """
const fs = require("fs");
const path = require("path");
const updates = JSON.parse(process.argv[1]);
const configPath = path.join(process.env.HOME, process.argv[2]);
let config = {};
if (fs.existsSync(configPath)) config = JSON.parse(fs.readFileSync(configPath, "utf8"));
config.provider = { ...config.provider, ...updates.provider };
if (updates.mcp) config.mcp = { ...config.mcp, ...updates.mcp };
for (const [key, value] of Object.entries(updates)) {
  if (key !== "provider" && key !== "mcp") config[key] = value;
}
fs.mkdirSync(path.dirname(configPath), { recursive: true });
fs.writeFileSync(configPath, JSON.stringify(config, null, 2));
""".strip()


@dataclass(frozen=True)
class OpencodeOptions:
    """OpenCode's settings, as Harbor's agent arguments name them.

    ``model`` is the served model name that OpenCode reports; the relay serves every request with the policy
    model. ``max_input_tokens`` is the context window and ``max_output_tokens`` each request's output limit,
    Harbor's ``model_info`` limits: OpenCode compacts its history to fit the first and asks for the second.
    ``version``, when set, must equal the version of the image's or the installed OpenCode. ``install``
    provides OpenCode when the task image ships none. ``setup_timeout`` bounds the version check and the
    install, Harbor's agent setup. ``relay_port`` is the model relay's loopback port in the task machine.
    """

    model: str
    max_input_tokens: int
    max_output_tokens: int
    version: str | None = None
    install: NodeBundle | None = None
    setup_timeout: float | None = None
    relay_port: int = RELAY_PORT

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("OpenCode requires the served model name")
        if min(self.max_input_tokens, self.max_output_tokens) < 1:
            raise ValueError("OpenCode token limits must be positive")
        if self.max_output_tokens > self.max_input_tokens:
            raise ValueError("max_output_tokens must not exceed max_input_tokens")
        if self.install is not None and self.version is not None and self.version != self.install.version:
            raise ValueError(
                f"The pinned OpenCode install provides {self.install.version}, but the options require "
                f"{self.version}"
            )

    @property
    def api_base(self) -> str:
        return f"http://127.0.0.1:{self.relay_port}/v1"

    @property
    def version_pin(self) -> str:
        """The version setup checks: the options' own, or the install's."""
        return self.version or ("" if self.install is None else self.install.version)

    def model_limit(self) -> dict[str, int]:
        """OpenCode's per-model limits: the prompt it compacts to, and the output it reserves in the window.

        OpenCode requests ``limit.output`` tokens per reply and compacts its history to ``limit.context``, so a
        request can never exceed the served window, and the margin leaves room for a chat template's own tokens.
        """
        output = self.max_output_tokens
        margin = min(CONFIG_MARGIN_TOKENS, max(0, self.max_input_tokens - output - 1))
        return {"context": max(1, self.max_input_tokens - output - margin), "output": output}

    def config_document(self, servers: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """OpenCode's configuration: the relay as the model's provider, and the task's MCP servers."""
        document: dict[str, Any] = {
            "$schema": "https://opencode.ai/config.json",
            "agent": {name: {"disable": True} for name in DISABLED_SUBAGENTS},
            "permission": {"task": "deny"},
            "provider": {
                PROVIDER: {
                    "npm": OPENAI_COMPATIBLE_PACKAGE,
                    "name": PROVIDER_DISPLAY_NAME,
                    "options": {
                        "baseURL": self.api_base,
                        "apiKey": API_KEY,
                        "timeout": False,
                        "headerTimeout": False,
                        "chunkTimeout": False,
                    },
                    "models": {self.model: {"name": self.model, "limit": self.model_limit()}},
                }
            },
        }
        if servers:
            document["mcp"] = {
                name: {"type": "remote", "url": server["url"], "oauth": MCP_OAUTH} for name, server in servers.items()
            }
        return document


class NonZeroAgentExitCodeError(RuntimeError):
    """An OpenCode command exited with a non-zero exit code."""

    def __init__(self, message: str, *, result: ExecResult):
        super().__init__(message)
        self.result = result


class ModelAuthenticationError(NonZeroAgentExitCodeError):
    """OpenCode could not authenticate to its model endpoint."""


class AgentKilledBySignalError(NonZeroAgentExitCodeError):
    """An OpenCode command exited with the shell's status for a signal, for example after an out-of-memory kill."""

    def __init__(self, message: str, *, signal_number: int, result: ExecResult):
        super().__init__(message, result=result)
        self.signal_number = signal_number


class ContextLengthExceededError(Exception):
    """OpenCode ended on a request that exceeded the model's context window."""


@dataclass(frozen=True)
class OpencodeHarness(Harness):
    """A harness that runs OpenCode on the task machine, with the task's MCP servers.

    ``check`` accepts the task's ``mcp:v1`` tool providers, which OpenCode serves as remote MCP servers, and
    otherwise applies ``AgentHarness.check``. The task context must be one user instruction.
    """

    required_machine_capabilities = HTTP_SERVICE_CAPABILITIES

    harness: AgentHarness

    @property
    def context_recovery(self) -> ContextRecovery:
        return self.harness.context_recovery

    def check(self, task: TaskSpec, limits: RolloutLimits) -> None:
        task_instruction(task, agent="OpenCode")
        requirements = task.environment_requirements
        servers = mcp_servers(requirements.tool_providers)
        others = {name: provider for name, provider in requirements.tool_providers.items() if name not in servers}
        self.harness.check(
            task.model_copy(
                update={"environment_requirements": requirements.model_copy(update={"tool_providers": others})}
            ),
            limits,
        )

    async def run(self, context: HarnessContext, session: ModelSession) -> None:
        await self.harness.run(context, session)


def opencode_harness(options: OpencodeOptions) -> OpencodeHarness:
    """A harness that runs OpenCode with ``options`` through the model relay.

    OpenCode decides what to do after a reply cut by its output limit, so the harness never ends the attempt
    there: such a request starts a new conversation. It re-serializes its history between turns, so a prompt
    that repeats the conversation continues it after normalization.
    """

    async def run(context: HarnessContext, complete: AgentCompletion) -> None:
        await run_opencode(options, context, complete)

    return OpencodeHarness(
        AgentHarness(run, length_stop=LengthStopPolicy.NEW_CONVERSATION, reply_match=ReplyMatch.NORMALIZED)
    )


def _relay_request_timeout(limits: RolloutLimits) -> float:
    """Return the relay request timeout, extending past any configured turn deadline so RolloutEngine fires first."""
    budget = limits.model_turn_timeout or limits.total_turn_timeout or limits.attempt_timeout
    if budget is None:
        return http_service.REQUEST_TIMEOUT
    return max(http_service.REQUEST_TIMEOUT, budget + RELAY_TIMEOUT_MARGIN)


async def run_opencode(options: OpencodeOptions, context: HarnessContext, complete: AgentCompletion) -> None:
    """Check the image's OpenCode, then run it on the task's instruction with the model relay.

    Signal kills, authentication errors, and host failures that the relay recorded fail the attempt. A
    context-length exit and an ordinary non-zero exit after a completed turn let the engine grade OpenCode's
    work. A transport failure before a completed turn raises ``ConnectionError``.

    Raises:
        UnsupportedTask: The context cannot be represented by one installed-agent instruction.
    """
    instruction = task_instruction(context.task, agent="OpenCode")
    if context.machine is None:
        raise ValueError("OpenCode requires a task machine")
    agent = OpencodeAgent(
        options,
        MachineEnvironment(context.machine, context.rollout_id),
        mcp_servers(context.task.environment_requirements.tool_providers),
    )
    completed_turn = False

    async def relayed_complete(prompt: Prompt) -> ModelTurn:
        nonlocal completed_turn
        turn = await complete(prompt)
        completed_turn = True
        return turn

    relay = ModelRelay(relayed_complete, _no_tokenization, system_instruction=instruction.system)
    async with serve_model_relay(
        context.machine, relay, port=options.relay_port, request_timeout=_relay_request_timeout(context.limits)
    ):
        await agent.setup()
        if options.setup_timeout is not None:
            context.begin_turn_budget()
        try:
            await agent.run(instruction.user)
        except (AgentKilledBySignalError, ModelAuthenticationError):
            raise
        except (NonZeroAgentExitCodeError, ContextLengthExceededError) as error:
            if relay.upstream_failure is not None:
                # OpenCode stopped after the host failed its request, so the attempt fails with the host's error.
                raise relay.upstream_failure from error
            if not completed_turn and isinstance(error, NonZeroAgentExitCodeError):
                if CONNECTION_FAILURE_MARKER in error.result.stderr.splitlines():
                    raise ConnectionError(f"OpenCode's first model turn failed in transport: {error}") from error
                raise
            logger.warning("OpenCode failed in attempt %s; grading its work: %s", context.rollout_id, error)


async def _no_tokenization(payload: dict[str, Any]) -> Any:
    """Refuse a tokenization request: OpenCode bounds its own requests with its configured model limits."""
    raise AssertionError("OpenCode's harness does not tokenize: its model limits bound each request")


class OpencodeAgent:
    """Harbor's OpenCode agent over the task machine: its setup, which checks the version, and its run."""

    def __init__(
        self, options: OpencodeOptions, environment: MachineEnvironment, mcp_servers: dict[str, dict[str, Any]]
    ):
        self.options = options
        self.environment = environment
        self.mcp_servers = mcp_servers
        self.version: str | None = options.version_pin or None
        self.extra_env = {
            "OPENCODE_FAKE_VCS": "git",
            "OPENCODE_DISABLE_FFF": "1",
        }
        if options.install is not None:
            # The bundle's own Node comes before any image copy for a launcher that is a Node script.
            self.extra_env["PATH"] = f"{bin_directory(INSTALLED_AGENT_DIR)}:/usr/local/bin:/usr/bin:/bin"

    async def setup(self) -> None:
        """Create the agent directory, install OpenCode when the options pin one, and check its version."""
        try:
            async with asyncio.timeout(self.options.setup_timeout):
                await self.environment.exec(f"mkdir -p {AGENT_LOGS_DIR} && chmod 777 {AGENT_LOGS_DIR}", user="root")
                if self.options.install is not None:
                    await install_bundle(self.options.install, self.environment, INSTALLED_AGENT_DIR)
                await self.check_version()
        except TimeoutError as error:
            raise TimeoutError(f"OpenCode setup timed out after {self.options.setup_timeout} seconds") from error

    async def check_version(self) -> None:
        """Check that the image's or the installed OpenCode has the pinned version, and record that version."""
        result = await self.exec_as_agent(command="opencode --version")
        installed_version = result.stdout.strip().splitlines()[-1].strip()
        if self.version is not None and installed_version != self.version:
            raise RuntimeError(f"Image provides OpenCode {installed_version}, but the agent requires {self.version}")
        self.version = installed_version

    def _truncate_output(self, text: str | None) -> str:
        if not text:
            return "None"
        text = text.replace(API_KEY, "<redacted>")
        if len(text) > OUTPUT_PREVIEW_CHARACTERS:
            return "[truncated] ... " + text[-OUTPUT_PREVIEW_CHARACTERS:]
        return text

    async def _exec(self, command: str, user: str | None = None, env: dict[str, str] | None = None) -> ExecResult:
        """Run ``command`` with the agent environment; raise on a non-zero exit."""
        result = await self.environment.exec(
            command=f"set -o pipefail; {command}", user=user, env={**(env or {}), **self.extra_env}
        )
        if result.return_code == 0:
            return result
        # The output comes before the command, whose instruction can fill a failure record's message.
        message = (
            f"Command failed (exit {result.return_code})\n"
            f"stderr: {self._truncate_output(result.stderr)}\n"
            f"stdout: {self._truncate_output(result.stdout)}\n"
            f"command: {command}"
        )
        # A return code of 128 + N (N in 1..64) is the shell's convention for "terminated by signal N".
        if 128 < result.return_code <= 128 + 64:
            raise AgentKilledBySignalError(message, signal_number=result.return_code - 128, result=result)
        raise NonZeroAgentExitCodeError(message, result=result)

    async def exec_as_agent(self, command: str, env: dict[str, str] | None = None) -> ExecResult:
        return await self._exec(command, env=env)

    def register_config_command(self) -> str:
        """A shell command that registers the relay as OpenCode's provider of the model."""
        document = self.options.config_document(self.mcp_servers)
        serialized = json.dumps(document, separators=(",", ":"))
        return (
            f"node -e {shlex.quote(REGISTER_CONFIG_SCRIPT)} "
            f"{shlex.quote(serialized)} {shlex.quote(CONFIG_RELATIVE_PATH)}"
        )

    async def _stage_instruction(self, instruction: str) -> str:
        """Upload the raw UTF-8 instruction to a temp file so OpenCode reads it via stdin without CLI quoting."""
        result = await self.exec_as_agent(command="mktemp /tmp/harbor-opencode-prompt.XXXXXXXX")
        target = result.stdout.strip().splitlines()[-1].strip()
        with tempfile.TemporaryDirectory() as temp_dir:
            local_path = Path(temp_dir) / "instruction.txt"
            local_path.write_text(instruction, encoding="utf-8")
            await self.environment.upload_file(local_path, target)
        return target

    async def run(self, instruction: str) -> None:
        """Run OpenCode on ``instruction`` until it exits.

        Raises:
            ModelAuthenticationError: OpenCode could not authenticate to the relay.
            ContextLengthExceededError: OpenCode's last request exceeded the context window.
            AgentKilledBySignalError: A signal ended a command.
            NonZeroAgentExitCodeError: A command, or OpenCode, failed otherwise.
        """
        prompt_path = await self._stage_instruction(instruction)
        quoted_prompt = shlex.quote(prompt_path)
        config_path = f'"$HOME/{CONFIG_RELATIVE_PATH}"'
        runtime_prelude = (
            "set -e; " f"trap 'rm -f {config_path} {quoted_prompt}' EXIT; " f"{self.register_config_command()}; "
        )
        try:
            await self.exec_as_agent(
                command=(
                    f"{runtime_prelude}"
                    f"opencode --model={PROVIDER}/{self.options.model} "
                    f"run --format=json --thinking --auto < {quoted_prompt} "
                    "2>&1 | "
                    f"node -e {shlex.quote(VALIDATE_OUTPUT_SCRIPT)} | "
                    f"stdbuf -oL tee {AGENT_LOGS_DIR}/{OUTPUT_FILENAME}"
                ),
                env={},
            )
        except NonZeroAgentExitCodeError as error:
            error_lines = (error.result.stderr or "").lower().splitlines()
            if AUTHENTICATION_FAILURE_MARKER.lower() in error_lines:
                raise ModelAuthenticationError(
                    "OpenCode could not authenticate to its model endpoint", result=error.result
                ) from error
            if CONTEXT_LENGTH_FAILURE_MARKER.lower() in error_lines:
                raise ContextLengthExceededError("OpenCode exceeded the model's served context window") from error
            raise
