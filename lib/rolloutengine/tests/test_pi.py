# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import re
import shutil
import signal
import socket
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
from rigging.task_errors import RetryDisposition
from shellbox.deployment import ShellboxConfig
from shellbox.http_service import HttpRequest, HttpResponse
from shellbox.machine import (
    Backend,
    Command,
    CommandSemantics,
    ExitReason,
    MachineSpec,
    PackageSpec,
    Result,
    UnsupportedMachineSpec,
)
from shellbox.machine import ProcessMachine as ShellboxProcessMachine
from shellbox.process_session import SubprocessSession
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    ProviderRequirement,
    ScriptGrader,
    TextMessage,
)

from rolloutengine.agents.environment import MachineEnvironment
from rolloutengine.agents.model_relay import ModelRelay, VllmTokenizer, chat_prompt
from rolloutengine.agents.pi import agent as pi_agent
from rolloutengine.agents.pi import install as pi_install
from rolloutengine.agents.pi.agent import (
    CONNECTION_FAILURE_MARKER,
    AgentKilledBySignalError,
    ContextLengthExceededError,
    ModelAuthenticationError,
    NonZeroAgentExitCodeError,
    PiAgent,
    PiOptions,
    PiThinking,
    PiThinkingFormat,
    pi_harness,
    pi_mcp_servers,
)
from rolloutengine.agents.pi.install import PiInstall
from rolloutengine.agents.pi.worker import WORKER_PI_HARNESS, worker_pi_harness
from rolloutengine.agents.taskcontext import MCP_INTERFACE, task_instruction
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.external import AgentHarness, LengthStopPolicy, ReplyMatch
from rolloutengine.models import (
    TOTAL_TURN_TIMEOUT_STOP_REASON,
    ContextRejected,
    ContextWindowExceeded,
    ModelRequest,
    ModelTurn,
    OverlappingModelRequest,
    Prompt,
    RolloutEnded,
    RolloutInterrupted,
    TaskRolloutSpec,
    TokenUsage,
    TraceMode,
)
from rolloutengine.recorder import harness_rollout
from rolloutengine.test_support import (
    REPLAY_MODEL,
    ReplayEndpoint,
    arithmetic_task,
    machine_runtime,
    recorded_requests,
    replay_rollout,
    replay_scenarios,
    rollout_limits,
    rollout_spec,
    tool_call,
)

FIXTURES = Path(__file__).parent / "fixtures" / "pi"
RELAY_REPLAY = replay_scenarios(FIXTURES / "harbor_relay_replay.json")
MODEL = REPLAY_MODEL
INSTALLED_PI_VERSION = "0.87.0"
requires_worker_pi = pytest.mark.skipif(shutil.which("pi") is None, reason="Requires the worker Pi installation")
CONTEXT_REJECTION = (
    "This model's maximum context length is 32768 tokens. However, your request has 40000 input tokens. "
    "Please reduce the length of the input messages."
)


def task(instruction: str = "Say done.", **update):
    return arithmetic_task(context=ConversationInput(events=(TextMessage(role="user", content=instruction),)), **update)


def mcp_provider(transport: str, url: str) -> ProviderRequirement:
    return ProviderRequirement(action_interface=MCP_INTERFACE, initial_state={"transport": transport, "url": url})


@pytest.fixture
def local_pi_environment(tmp_path, monkeypatch):
    class LocalPi:
        async def run(self, command: Command) -> Result:
            result = await asyncio.to_thread(
                subprocess.run,
                command.argv,
                cwd=tmp_path,
                env={
                    **command.env,
                    "HOME": str(tmp_path),
                    "PATH": f"{tmp_path}:{os.environ['PATH']}",
                    "PI_TEST_VERSION": INSTALLED_PI_VERSION,
                },
                capture_output=True,
                timeout=10,
            )
            return Result(result.returncode, result.stdout, result.stderr, False, False, ExitReason.EXITED)

        async def upload(self, source: Path, target: str) -> None:
            shutil.copyfile(source, target)

    pi = tmp_path / "pi"
    pi.write_text(
        """#!/bin/bash
if [[ "$1" == --version ]]; then
  echo "$PI_TEST_VERSION"
  exit
fi
while (( $# )); do
  case "$1" in
    --print|--no-session) shift ;;
    --mode|--provider|--model|--extension) shift 2 ;;
    --thinking) printf '%s' "$2" > thinking.txt; shift 2 ;;
    --) shift; break ;;
    *) exit 2 ;;
  esac
done
[[ $# == 0 ]] || exit 2
cat > instruction.txt
cat pi-events.jsonl
"""
    )
    pi.chmod(0o755)
    monkeypatch.setattr(pi_agent, "AGENT_LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(pi_agent, "INSTALLED_AGENT_DIR", str(tmp_path / "installed-agent"))
    monkeypatch.setattr(pi_agent, "MCP_CONFIGURE_PATH", str(tmp_path / "installed-agent" / "pi_configure_mcp.cjs"))
    monkeypatch.setattr(pi_agent, "STAGING_DIR_TEMPLATE", str(tmp_path / "pi.XXXXXXXX"))
    return MachineEnvironment(LocalPi(), "fixture")


PI_INSTALL = PiInstall(
    node_url="https://example.invalid/node.tar.xz",
    node_sha256="a" * 64,
    package="@mariozechner/pi-coding-agent@9.9.9",
    version=INSTALLED_PI_VERSION,
)


def test_pi_install_rejects_a_bundle_without_a_pin_or_a_version():
    with pytest.raises(ValueError, match="pinned sha256"):
        PiInstall(node_url="https://example.invalid/n.tar.xz", node_sha256="abc", package="pi@1", version="1")
    with pytest.raises(ValueError, match="the version it provides"):
        PiInstall(node_url="https://example.invalid/n.tar.xz", node_sha256="a" * 64, package="pi@1", version="")


def test_pi_options_must_agree_with_the_installs_version():
    with pytest.raises(ValueError, match="pinned install provides"):
        PiOptions(
            model=MODEL,
            thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
            max_input_tokens=32768,
            max_output_tokens=4096,
            version="another-version",
            install=PI_INSTALL,
        )


async def test_pi_installs_its_bundle_before_checking_the_version(tmp_path, monkeypatch):
    commands = []
    uploads = []

    class FakeEnvironment:
        async def exec(self, command, **kwargs):
            commands.append((command, kwargs.get("user"), kwargs.get("env")))
            if command.endswith("--version"):
                return pi_agent.ExecResult(stdout=f"{INSTALLED_PI_VERSION}\n", stderr="", return_code=0)
            return pi_agent.ExecResult(stdout="", stderr="", return_code=0)

        async def upload_file(self, source_path, target_path):
            uploads.append((str(source_path), target_path))

    tarball = tmp_path / "pi-bundle.tar.gz"
    tarball.write_bytes(b"fixture")
    monkeypatch.setattr(pi_install, "bundle_tarball", lambda install: tarball)
    options = PiOptions(
        model=MODEL,
        thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
        max_input_tokens=32768,
        max_output_tokens=4096,
        install=PI_INSTALL,
    )
    agent = PiAgent(options, FakeEnvironment(), {})

    await agent.setup()

    assert uploads == [(str(tarball), "/tmp/pi-bundle.tar.gz")]
    assert commands[-1] == ("set -o pipefail; pi --version", None, commands[-1][2])
    installed = [
        index for index, (command, _, _) in enumerate(commands) if command.startswith("mkdir -p /opt/harbor-pi")
    ]
    version = [index for index, (command, _, _) in enumerate(commands) if command.endswith("--version")]
    assert installed and installed[0] < version[0]
    assert commands[-1][2]["PATH"].startswith("/opt/harbor-pi/bin:")
    assert agent.version == INSTALLED_PI_VERSION


@pytest.mark.skipif(
    shutil.which("node") is None or shutil.which("stdbuf") is None, reason="Pi's launch command needs Node and coreutils"
)
@pytest.mark.parametrize(
    ("error", "failure"),
    [
        pytest.param("Connection error.", NonZeroAgentExitCodeError, id="transport"),
        pytest.param("Authentication required", ModelAuthenticationError, id="authentication"),
        pytest.param("Maximum context length exceeded", ContextLengthExceededError, id="context-length"),
    ],
)
async def test_pi_launch_and_error_classification(local_pi_environment, tmp_path, monkeypatch, error, failure):
    mcp_extension = tmp_path / "mcp-extension.js"
    mcp_extension.touch()
    monkeypatch.setattr(pi_agent, "MCP_EXTENSION_PATH", str(mcp_extension))
    server_url = "http://127.0.0.1:8000/sse"
    servers = pi_mcp_servers({"search": mcp_provider("sse", server_url)})
    settings_path = tmp_path / ".pi" / "agent" / "settings.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(
        json.dumps({"theme": "dark", "compaction": {"enabled": False, "custom": 1}, "httpIdleTimeoutMs": 5})
    )
    options = PiOptions(
        model=MODEL,
        thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
        max_input_tokens=32768,
        max_output_tokens=4096,
        version=INSTALLED_PI_VERSION,
        thinking=PiThinking.HIGH,
    )
    output = {"type": "message_end", "message": {"role": "assistant", "stopReason": "error", "errorMessage": error}}
    (tmp_path / "pi-events.jsonl").write_text(json.dumps(output) + "\n")
    agent = PiAgent(options, local_pi_environment, servers)
    instruction = "- Preserve the 'state dictionary'.\n- Say done."

    await agent.setup()
    with pytest.raises(failure) as failed:
        await agent.run(instruction)

    assert type(failed.value) is failure
    if failure is NonZeroAgentExitCodeError:
        assert failed.value.result.stderr.splitlines() == [CONNECTION_FAILURE_MARKER]
    assert (tmp_path / "instruction.txt").read_text() == instruction
    assert (tmp_path / "thinking.txt").read_text() == "high"
    assert json.loads((settings_path.parent / "mcp.json").read_text()) == {
        "mcpServers": {"search": {"transport": "sse", "lifecycle": "eager", "url": server_url}},
    }
    assert json.loads(settings_path.read_text()) == {
        "extensions": [str(mcp_extension)],
        "theme": "dark",
        "compaction": {
            "enabled": True,
            "custom": 1,
            "reserveTokens": options.reserve_tokens,
            "keepRecentTokens": options.keep_recent_tokens,
        },
        "httpIdleTimeoutMs": 0,
    }


async def test_pi_setup_rejects_a_mismatched_image_version(local_pi_environment):
    options = PiOptions(
        model=MODEL,
        thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
        max_input_tokens=32768,
        max_output_tokens=4096,
        version="0.87.1",
    )
    agent = PiAgent(options, local_pi_environment, {})

    with pytest.raises(RuntimeError, match="Image provides Pi"):
        await agent.setup()


def answer_view(status: int, content_type: str, body: str) -> dict[str, Any]:
    """An answer with its JSON or its events parsed, without creation times.

    ``ChatModel`` keeps a ``null`` assistant content as an empty string, which Pi reads the same way.
    """
    if content_type != "text/event-stream":
        return {"status": status, "content_type": content_type, "body": json.loads(body)}
    events = []
    for line in body.split("\n\n"):
        if not line or line == "data: [DONE]":
            continue
        event = json.loads(line.removeprefix("data: "))
        del event["created"]
        for choice in event["choices"]:
            if choice["delta"].get("content") is None and "content" in choice["delta"]:
                choice["delta"]["content"] = ""
        events.append(event)
    return {"status": status, "content_type": content_type, "events": events}


@pytest.mark.parametrize("scenario", sorted(RELAY_REPLAY))
async def test_relay_serves_pis_requests_as_harbors_relay_does(scenario):
    recorded = RELAY_REPLAY[scenario]
    vllm = ReplayEndpoint(recorded["model"])
    answers: list[HttpResponse] = []

    def relay_harness(client: openai.AsyncOpenAI) -> AgentHarness:
        async def relay_requests(context, complete):
            relay = ModelRelay(complete, VllmTokenizer(client, MODEL))
            for request in recorded["relay_requests"]:
                body = json.dumps(request["body"]).encode()
                answers.append(await relay.handle(HttpRequest(request["method"], request["path"], body)))

        return AgentHarness(relay_requests, length_stop=LengthStopPolicy.NEW_CONVERSATION, reply_match=ReplyMatch.EXACT)

    try:
        await replay_rollout(relay_harness, recorded["instruction"], vllm)
    except RolloutInterrupted as interrupted:
        # A rejected first request leaves no turn, so the rollout stops before its first turn.
        assert not interrupted.rollout.conversations

    assert vllm.requests == recorded_requests(recorded["model"])
    assert [answer_view(answer.status, answer.content_type, answer.body.decode()) for answer in answers] == [
        answer_view(answer["status"], answer["content_type"], answer["body"]) for answer in recorded["answers"]
    ]


def test_chat_prompt_keeps_openai_parameters_and_moves_server_arguments_to_extra_body():
    payload = {
        "model": "pi-model",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "n": 1,
        "max_completion_tokens": 512,
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {}}}],
        "chat_template_kwargs": {"enable_thinking": True},
        "top_k": 20,
    }

    assert chat_prompt(payload) == Prompt(
        ({"role": "user", "content": "hi"},),
        {
            "max_completion_tokens": 512,
            "tools": payload["tools"],
            "extra_body": {"chat_template_kwargs": {"enable_thinking": True}, "top_k": 20},
        },
    )


async def unavailable_tokenizer(payload: dict[str, Any]) -> Any:
    raise AssertionError("This request does not tokenize")


def test_pi_requires_a_machine_that_can_run_its_process_relay():
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=f"example.invalid/pi@sha256:{'1' * 64}"
    )
    spec = TaskRolloutSpec(
        task=task(environment_requirements=environment),
        harness="pi",
        task_machine=machine_runtime(),
        verifier_machine=None,
        limits=rollout_limits(),
    )
    options = PiOptions(
        model=MODEL, thinking_format=PiThinkingFormat.CHAT_TEMPLATE, max_input_tokens=2048, max_output_tokens=256
    )
    harnesses = {"pi": pi_harness(options, unavailable_tokenizer)}
    iris = ShellboxConfig(order=(Backend.IRIS,)).context()
    with pytest.raises(UnsupportedMachineSpec):
        RolloutEngine(iris, harnesses).check(spec)
    docker = ShellboxConfig(order=(Backend.DOCKER,)).context()
    RolloutEngine(docker, harnesses).check(spec)


def turn(message: dict[str, Any], stop_reason: str = "stop", **metadata) -> ModelTurn:
    return ModelTurn(message, (), (), None, stop_reason, metadata=metadata, usage=TokenUsage(7, 3))


@pytest.mark.parametrize(
    ("method", "path", "body", "outcome", "status"),
    [
        ("GET", "/v1/chat/completions", b"{}", None, 404),
        ("POST", "/v1/responses", b"{}", None, 404),
        ("POST", "/v1/chat/completions", b"not json", None, 400),
        ("POST", "/v1/chat/completions", b"[]", None, 400),
        ("POST", "/v1/chat/completions", b'{"messages": [], "n": 2}', None, 400),
        ("POST", "/v1/chat/completions", b'{"messages": []}', ContextWindowExceeded("too long"), 400),
        ("POST", "/v1/chat/completions", b'{"messages": []}', RolloutEnded("ended"), 503),
    ],
)
async def test_relay_rejects_unsupported_requests_and_reports_context_rejections(method, path, body, outcome, status):
    async def complete(prompt: Prompt) -> ModelTurn:
        assert outcome is not None, "The relay must not send this request"
        raise outcome

    response = await ModelRelay(complete, unavailable_tokenizer).handle(HttpRequest(method, path, body))

    assert response.status == status
    if isinstance(outcome, ContextWindowExceeded):
        assert json.loads(response.body)["error"]["code"] == "context_length_exceeded"


async def test_installed_agent_relay_keeps_task_system_text_in_generation_and_tokenization():
    installed = arithmetic_task(
        context=ConversationInput(
            events=(
                TextMessage(role="system", content="Return valid Verilog."),
                TextMessage(role="user", content="Implement a buffer."),
            )
        )
    )
    instruction = task_instruction(installed, agent="Pi")
    observed = []

    async def complete(prompt: Prompt) -> ModelTurn:
        observed.append(prompt.messages)
        return turn({"role": "assistant", "content": "Done."}, "stop")

    async def tokenize(payload):
        observed.append(tuple(payload["messages"]))
        return {"tokens": [1, 2, 3]}

    relay = ModelRelay(complete, tokenize, system_instruction=instruction.system)
    body = json.dumps(
        {"messages": [{"role": "system", "content": "Agent defaults."}, {"role": "user", "content": instruction.user}]}
    ).encode()
    for path in ("/tokenize", "/v1/chat/completions"):
        assert (await relay.handle(HttpRequest("POST", path, body))).status == 200
    expected = (
        {"role": "system", "content": "Agent defaults.\n\nReturn valid Verilog."},
        {"role": "user", "content": "Implement a buffer."},
    )
    assert observed == [expected, expected]


async def test_relay_streams_a_turn_with_its_tool_calls_reasoning_and_usage():
    call = {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}

    async def complete(prompt: Prompt) -> ModelTurn:
        return turn({"role": "assistant", "content": "", "tool_calls": [call]}, "tool_calls", reasoning="Run it.")

    body = json.dumps({"model": "pi-model", "messages": [], "stream": True}).encode()
    response = await ModelRelay(complete, unavailable_tokenizer).handle(
        HttpRequest("POST", "/v1/chat/completions", body)
    )

    view = answer_view(response.status, response.content_type, response.body.decode())
    assert [event["choices"] for event in view["events"]] == [
        [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{**call, "index": 0}],
                    "reasoning": "Run it.",
                },
                "finish_reason": None,
            }
        ],
        [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        [],
    ]
    assert view["events"][-1]["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


@pytest.mark.parametrize(
    ("status", "error", "expected_status", "expected_code"),
    [
        (400, {"message": CONTEXT_REJECTION, "code": 400}, 400, "context_length_exceeded"),
        (401, {"message": "bad key"}, 401, "authentication_error"),
        (500, {"message": "down"}, 502, None),
    ],
)
async def test_relay_hides_tokenizer_errors_but_keeps_their_classification(
    status, error, expected_status, expected_code
):
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": error})

    async with openai.AsyncOpenAI(
        api_key="host-secret",
        base_url="http://vllm.test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    ) as client:
        relay = ModelRelay(lambda prompt: pytest.fail("no chat request"), VllmTokenizer(client, MODEL))
        response = await relay.handle(HttpRequest("POST", "/tokenize", b'{"messages": []}'))

    assert response.status == expected_status
    assert b"host-secret" not in response.body and error["message"].encode() not in response.body
    assert (json.loads(response.body)["error"].get("code") if expected_code else None) == expected_code


def available_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@dataclass
class SimulatedPiMachine(ShellboxProcessMachine):
    """A task machine whose image has Pi 0.87.0, and whose Pi sends one streamed chat request through the relay.

    The relay's guest listener runs as a local process, so the simulated Pi reaches it at the relay port. With
    ``second_tokenize``, Pi counts its next prompt after the first turn, then exits.
    """

    port: int
    exit_code: int
    second_tokenize: bool = False
    answers: list[httpx.Response] = field(default_factory=list)
    processes: list[asyncio.subprocess.Process] = field(default_factory=list)

    async def run(self, command: Command) -> Result:
        script = command.argv[4]
        stdout = b""
        if script.endswith("pi --version"):
            stdout = b"0.87.0\n"
        elif "mktemp -d" in script:
            stdout = b"/tmp/harbor-pi.Fixture1\n"
        elif "pi --print" in script:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{self.port}", timeout=30) as client:
                messages = [{"role": "user", "content": "Say done."}]
                self.answers.append(await client.post("/tokenize", json={"model": MODEL, "messages": messages}))
                self.answers.append(
                    await client.post(
                        "/v1/chat/completions",
                        json={"model": MODEL, "messages": messages, "stream": True, "max_completion_tokens": 64},
                    )
                )
                if self.second_tokenize:
                    messages = [*messages, {"role": "assistant", "content": "Done."}, {"role": "user", "content": "?"}]
                    self.answers.append(await client.post("/tokenize", json={"model": MODEL, "messages": messages}))
        return Result(self.exit_code if "pi --print" in script else 0, stdout, b"", False, False, ExitReason.EXITED)

    async def open_process(self, command: Command) -> SubprocessSession:
        process = await asyncio.create_subprocess_exec(
            *command.argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={"PATH": os.environ["PATH"]},
            start_new_session=True,
        )
        self.processes.append(process)

        async def stop() -> None:
            if process.returncode is None:
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()

        return SubprocessSession(process, stop=stop)

    async def upload(self, source: Path, target: str) -> None:
        pass

    async def download(self, source: str, target: Path) -> None:
        raise NotImplementedError

    async def close(self) -> None:
        pass


@pytest.mark.parametrize("exit_code", [0, 1])
async def test_pi_harness_serves_pi_through_the_relay_and_grades_its_failures(exit_code):
    machine = SimulatedPiMachine(available_port(), exit_code)
    requests: list[ModelRequest] = []
    tokenized: list[dict[str, Any]] = []

    async def model(request: ModelRequest) -> ModelTurn:
        requests.append(request)
        return turn({"role": "assistant", "content": "Done."})

    async def tokenize(payload: dict[str, Any]) -> Any:
        tokenized.append(payload)
        return {"count": 2, "tokens": [1, 2]}

    options = PiOptions(
        model=MODEL,
        thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
        max_input_tokens=32768,
        max_output_tokens=8192,
        version="0.87.0",
        relay_port=machine.port,
    )
    rollout = await harness_rollout(
        pi_harness(options, tokenize),
        task(),
        model,
        limits=rollout_limits(max_turns=None),
        machine=machine,
        trace=TraceMode.MESSAGES,
    )

    assert [request.options for request in requests] == [{"max_completion_tokens": 64}]
    assert [len(conversation.steps) for conversation in rollout.conversations] == [1]
    assert rollout.failure is None
    assert tokenized == [{"model": MODEL, "messages": [{"role": "user", "content": "Say done."}]}]
    tokens, chat = machine.answers
    assert tokens.json() == {"count": 2, "tokens": [1, 2]}
    assert chat.headers["content-type"] == "text/event-stream"
    assert '"content": "Done."' in chat.text
    assert all(process.returncode is not None for process in machine.processes)


async def test_pi_agent_deadline_includes_time_before_its_first_model_request():
    class WaitingPi(SimulatedPiMachine):
        async def run(self, command: Command) -> Result:
            if "pi --print" in command.argv[4]:
                await asyncio.Future()
            return await super().run(command)

    async def unexpected_model(_request):
        raise AssertionError("Pi never reached the model")

    machine = WaitingPi(available_port(), 0)
    options = PiOptions(
        model=MODEL,
        thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
        max_input_tokens=32768,
        max_output_tokens=8192,
        version="0.87.0",
        relay_port=machine.port,
        setup_timeout=5,
    )
    async with asyncio.timeout(5):
        rollout = await harness_rollout(
            pi_harness(options, unavailable_tokenizer),
            task(),
            unexpected_model,
            limits=rollout_limits(total_turn_timeout=0.1),
            machine=machine,
        )

    assert rollout.stop_reason == TOTAL_TURN_TIMEOUT_STOP_REASON
    assert not rollout.conversations
    assert machine.processes and all(process.returncode is not None for process in machine.processes)


async def test_pi_harness_fails_the_attempt_when_a_signal_kills_pi():
    machine = SimulatedPiMachine(available_port(), 137)

    async def model(request: ModelRequest) -> ModelTurn:
        return turn({"role": "assistant", "content": "Done."})

    async def tokenize(payload: dict[str, Any]) -> Any:
        return {"count": 2, "tokens": [1, 2]}

    options = PiOptions(
        model=MODEL,
        thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
        max_input_tokens=32768,
        max_output_tokens=8192,
        relay_port=machine.port,
    )
    with pytest.raises(RolloutInterrupted) as interrupted:
        await harness_rollout(
            pi_harness(options, tokenize),
            task(),
            model,
            limits=rollout_limits(max_turns=None),
            machine=machine,
            trace=TraceMode.MESSAGES,
        )

    assert isinstance(interrupted.value.__cause__, AgentKilledBySignalError)


@pytest.mark.parametrize(
    ("route", "error", "stderr", "failure"),
    [
        (None, "Connection error.", CONNECTION_FAILURE_MARKER, ConnectionError),
        ("/tokenize", "Connection error.", CONNECTION_FAILURE_MARKER, ConnectionError),
        ("/v1/chat/completions", '400 "one completion per request is required"', "", NonZeroAgentExitCodeError),
        (None, "Extension failed to prepare the request", "", NonZeroAgentExitCodeError),
    ],
    ids=["lost-connection", "lost-completion-after-tokenize", "relay-rejection", "local-failure"],
)
async def test_pi_harness_reports_errors_before_first_completion(route, error, stderr, failure):
    class FailingPi(SimulatedPiMachine):
        async def run(self, command: Command) -> Result:
            if "pi --print" not in command.argv[4]:
                return await super().run(command)
            if route is not None:
                async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{self.port}", timeout=10) as client:
                    if route == "/tokenize":
                        response = await client.post(route, json={"model": MODEL, "messages": []})
                        assert response.json() == {"count": 2, "tokens": [1, 2]}
                    else:
                        response = await client.post(route, json={"model": MODEL, "messages": [], "n": 2})
                        assert response.status_code == 400
            output = "\n".join(
                json.dumps(event)
                for event in (
                    {"type": "turn_start"},
                    {"type": "message_start", "message": {"role": "user", "content": "x" * 4000}},
                    {
                        "type": "message_end",
                        "message": {"role": "assistant", "stopReason": "error", "errorMessage": error},
                    },
                )
            )
            return Result(1, output.encode(), stderr.encode(), False, False, ExitReason.EXITED)

    async def unexpected_model(_request):
        raise AssertionError("Pi never reached the model")

    async def tokenize(_payload):
        return {"count": 2, "tokens": [1, 2]}

    machine = FailingPi(available_port(), 1)
    options = PiOptions(
        model=MODEL,
        thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
        max_input_tokens=32768,
        max_output_tokens=8192,
        relay_port=machine.port,
    )
    with pytest.raises(RolloutInterrupted) as interrupted:
        await harness_rollout(
            pi_harness(options, tokenize),
            task("- You are given a task" + " with a long instruction" * 200),
            unexpected_model,
            limits=rollout_limits(max_turns=None),
            machine=machine,
        )

    assert type(interrupted.value.__cause__) is failure
    assert interrupted.value.rollout.failure is not None
    assert json.dumps(error) in interrupted.value.rollout.failure.diagnostics["error"]


async def test_pi_harness_fails_the_attempt_with_the_error_of_a_failed_tokenizer():
    machine = SimulatedPiMachine(available_port(), 1, second_tokenize=True)
    tokenized: list[dict[str, Any]] = []

    async def model(request: ModelRequest) -> ModelTurn:
        return turn({"role": "assistant", "content": "Done."})

    async def tokenize(payload: dict[str, Any]) -> Any:
        tokenized.append(payload)
        if len(tokenized) > 1:
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://vllm.test/tokenize"))
        return {"count": 2, "tokens": [1, 2]}

    options = PiOptions(
        model=MODEL,
        thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
        max_input_tokens=32768,
        max_output_tokens=8192,
        relay_port=machine.port,
    )
    with pytest.raises(RolloutInterrupted) as interrupted:
        await harness_rollout(
            pi_harness(options, tokenize),
            task(),
            model,
            limits=rollout_limits(max_turns=None),
            machine=machine,
            trace=TraceMode.MESSAGES,
        )

    assert isinstance(interrupted.value.__cause__, openai.APIConnectionError)
    assert [len(conversation.steps) for conversation in interrupted.value.rollout.conversations] == [1]
    assert machine.answers[-1].status_code == 502


@pytest.mark.parametrize("recovers", [False, True])
async def test_pi_harness_fails_the_attempt_when_the_host_rejects_pis_last_request(recovers):
    """Pi resends a request that it gave up on while the host still runs it, so the host rejects the second one."""
    running, release = asyncio.Event(), asyncio.Event()

    class ResendingPi(SimulatedPiMachine):
        async def run(self, command: Command) -> Result:
            result = await super().run(command)
            if "pi --print" not in command.argv[4]:
                return result
            messages = [
                {"role": "user", "content": "Say done."},
                {"role": "assistant", "content": "Done."},
                {"role": "user", "content": "?"},
            ]
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{self.port}", timeout=30) as client:

                async def send() -> httpx.Response:
                    return await client.post("/v1/chat/completions", json={"model": MODEL, "messages": messages})

                # An earlier host failure must not hide the rejection, which is the last one.
                self.answers.append(await client.post("/tokenize", json={"model": MODEL, "messages": messages}))
                async with asyncio.TaskGroup() as requests:
                    requests.create_task(send())
                    await running.wait()
                    self.answers.append(await send())
                    # The first request completes after the rejection, and Pi no longer waits for it.
                    release.set()
                if recovers:
                    self.answers.append(await send())
            return result

    async def model(request: ModelRequest) -> ModelTurn:
        if len(request.messages) > 1 and not release.is_set():
            running.set()
            await release.wait()
        return turn({"role": "assistant", "content": "Done."})

    async def tokenize(payload: dict[str, Any]) -> Any:
        if len(payload["messages"]) > 1:
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://vllm.test/tokenize"))
        return {"count": 2, "tokens": [1, 2]}

    machine = ResendingPi(available_port(), 1)
    options = PiOptions(
        model=MODEL,
        thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
        max_input_tokens=32768,
        max_output_tokens=8192,
        relay_port=machine.port,
    )
    attempt = harness_rollout(
        pi_harness(options, tokenize),
        task(),
        model,
        limits=rollout_limits(max_turns=None),
        machine=machine,
        trace=TraceMode.MESSAGES,
    )

    if recovers:
        rollout = await attempt
        assert rollout.failure is None
        assert [answer.status_code for answer in machine.answers[2:]] == [502, 502, 200]
        return
    with pytest.raises(RolloutInterrupted) as interrupted:
        await attempt
    assert interrupted.value.rollout.conversations
    assert isinstance(interrupted.value.__cause__, OverlappingModelRequest)
    assert interrupted.value.rollout.failure.retry_disposition is RetryDisposition.TRANSIENT
    assert machine.answers[-1].status_code == 502


@pytest.mark.parametrize(
    ("providers", "error"),
    [
        ({"search": mcp_provider("sse", "http://search:8000/sse")}, None),
        ({"search": mcp_provider("stdio", "http://search:8000/sse")}, ValueError),
        ({"lookup": ProviderRequirement(action_interface="lookup/v1", initial_state={})}, NotImplementedError),
    ],
)
def test_pi_harness_accepts_only_the_tasks_http_mcp_servers(providers, error):
    harness = pi_harness(
        PiOptions(
            model=MODEL, thinking_format=PiThinkingFormat.CHAT_TEMPLATE, max_input_tokens=32768, max_output_tokens=8192
        ),
        unavailable_tokenizer,
    )
    spec = task()
    spec = spec.model_copy(
        update={
            "environment_requirements": spec.environment_requirements.model_copy(update={"tool_providers": providers})
        }
    )

    if error is None:
        harness.check(spec, rollout_limits())
    else:
        with pytest.raises(error):
            harness.check(spec, rollout_limits())


async def worker_tokenizer(payload: dict[str, Any]) -> dict[str, list[int]]:
    assert payload["model"] == MODEL
    return {"tokens": [1, 2]}


@requires_worker_pi
async def test_worker_pi_edits_only_guest_files(tmp_path):
    host_file = tmp_path / "answer"
    host_file.write_text("worker")
    actions = iter(
        [
            ("write", {"path": str(host_file), "content": "guest"}),
            ("read", {"path": str(host_file)}),
            ("edit", {"path": str(host_file), "oldText": "guest", "newText": "edited"}),
            ("bash", {"command": f"cat {host_file}"}),
        ]
    )
    observations = []

    async def complete(prompt):
        if prompt.messages[-1]["role"] == "tool":
            observations.append(prompt.messages[-1]["content"])
        action = next(actions, None)
        if action is None:
            return turn({"role": "assistant", "content": "done"})
        name, args = action
        call = tool_call(name, args, call_id=f"call_{name}")
        return turn(call, "tool_calls")

    options = PiOptions(
        MODEL, PiThinkingFormat.CHAT_TEMPLATE, 32768, 4096, version=INSTALLED_PI_VERSION, setup_timeout=30
    )
    async with ShellboxConfig(order=(Backend.SHELLSIM,)).context() as context:
        async with context.allocate_machine(MachineSpec(PackageSpec())) as machine:
            rollout = await harness_rollout(
                worker_pi_harness(options, worker_tokenizer),
                task(),
                complete,
                machine=machine,
                limits=rollout_limits(max_turns=6),
                trace=TraceMode.MESSAGES,
            )
            assert rollout.failure is None, rollout.failure
            assert sum(len(chat.steps) for chat in rollout.conversations) == 5
            assert (await machine.run(Command(("cat", str(host_file))))).stdout == b"edited"
    assert host_file.read_text() == "worker"
    assert str(host_file) in observations[0]
    assert observations[1] == "guest"
    assert observations[3] == "edited"


@requires_worker_pi
@pytest.mark.parametrize("stop", ["length", "network_error", "context_limit"])
async def test_worker_pi_grades_saved_work_after_reading_a_truncated_log(stop):
    async def complete(prompt):
        message = prompt.messages[-1]
        if message["role"] == "user":
            return turn(tool_call("bash", {"command": "echo 1 > /tmp/score; seq 1 300000"}, call_id="log"), "tool_calls")
        output = message["content"]
        if "Full output:" in output:
            assert "300000" in output
            match = re.search(r"Full output: (/tmp/pi-bash-[^\]]+)", output)
            assert match, output[-120:]
            return turn(tool_call("read", {"path": match[1], "limit": 1}, call_id="read"), "tool_calls")
        assert output.startswith("1\n")
        if stop == "context_limit":
            raise ContextRejected(ValueError(CONTEXT_REJECTION), CONTEXT_REJECTION)
        return turn({"role": "assistant", "content": "partial"}, stop)

    options = PiOptions(MODEL, PiThinkingFormat.CHAT_TEMPLATE, 32768, 4096, setup_timeout=30)
    spec = rollout_spec(
        task(
            environment_requirements=EnvironmentRequirements(command_semantics=CommandSemantics.SHELL_SIMULATOR),
            answer_type=AnswerType.WORKSPACE_STATE,
            grader=ScriptGrader(placement=AgentMachine(), argv=("cat", "/tmp/score"), answer_path=None),
        ),
        harness=WORKER_PI_HARNESS,
        machine=machine_runtime(),
        max_turns=4,
        trace=TraceMode.MESSAGES,
    )
    async with ShellboxConfig(order=(Backend.SHELLSIM,)).context() as context:
        engine = RolloutEngine(context, {WORKER_PI_HARNESS: worker_pi_harness(options, worker_tokenizer)})
        record = await engine.run_task(spec, complete)
    assert record.grade.reward == 1.0, record.grade
    assert sum(len(chat.steps) for chat in record.rollout.conversations) >= 2


@requires_worker_pi
async def test_worker_pi_reports_provider_diagnostics_on_first_turn_failure():
    async def failed_model(_request):
        return turn({"role": "assistant", "content": ""}, "network_error")

    options = PiOptions(MODEL, PiThinkingFormat.CHAT_TEMPLATE, 32768, 4096, setup_timeout=30)
    async with ShellboxConfig(order=(Backend.SHELLSIM,)).context() as context:
        async with context.allocate_machine(MachineSpec(PackageSpec())) as machine:
            with pytest.raises(RolloutInterrupted) as interrupted:
                await harness_rollout(
                    worker_pi_harness(options, worker_tokenizer),
                    task(),
                    failed_model,
                    machine=machine,
                    limits=rollout_limits(),
                    trace=TraceMode.MESSAGES,
                )
    assert "network_error" in str(interrupted.value.__cause__)


async def test_pi_relay_extends_request_timeout_beyond_default_for_slow_model_turns(monkeypatch):
    monkeypatch.setattr("shellbox.http_service.REQUEST_TIMEOUT", 0.05)
    monkeypatch.setattr("rolloutengine.agents.pi.agent.RELAY_TIMEOUT_MARGIN", 0.5)

    async def tokenize(_payload):
        return {"count": 2, "tokens": [1, 2]}

    # Without an explicit turn limit, the relay keeps its 0.05s default and cuts off a blocked turn.
    release = asyncio.Event()

    async def blocked_model(_request):
        await release.wait()
        return turn({"role": "assistant", "content": "Done."})

    short_machine = SimulatedPiMachine(available_port(), 0)
    short_options = PiOptions(
        model=MODEL,
        thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
        max_input_tokens=32768,
        max_output_tokens=8192,
        relay_port=short_machine.port,
    )
    try:
        with pytest.raises(RolloutInterrupted):
            await harness_rollout(
                pi_harness(short_options, tokenize),
                task(),
                blocked_model,
                limits=rollout_limits(
                    max_turns=None, model_turn_timeout=None, total_turn_timeout=None, attempt_timeout=None
                ),
                machine=short_machine,
                trace=TraceMode.MESSAGES,
            )
    finally:
        release.set()
    assert short_machine.answers[1].status_code in {502, 504}

    # With a 2.0s model_turn_timeout, Pi extends the relay deadline so a 0.2s turn (> 0.05s default) succeeds.
    async def slow_model(_request):
        await asyncio.sleep(0.2)
        return turn({"role": "assistant", "content": "Done."})

    extended_machine = SimulatedPiMachine(available_port(), 0)
    extended_options = PiOptions(
        model=MODEL,
        thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
        max_input_tokens=32768,
        max_output_tokens=8192,
        relay_port=extended_machine.port,
    )
    rollout = await harness_rollout(
        pi_harness(extended_options, tokenize),
        task(),
        slow_model,
        limits=rollout_limits(max_turns=None, model_turn_timeout=2.0),
        machine=extended_machine,
        trace=TraceMode.MESSAGES,
    )
    assert rollout.stop_reason == "stop"
    assert extended_machine.answers[1].status_code == 200
    assert "Done." in extended_machine.answers[1].text


def test_pi_sends_the_thinking_level_in_the_field_the_teachers_tokenizer_reads():
    chat_template = PiOptions(
        model=MODEL,
        thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
        max_input_tokens=32768,
        max_output_tokens=4096,
        thinking=PiThinking.MAX,
    )
    reasoning_effort = PiOptions(
        model=MODEL,
        thinking_format=PiThinkingFormat.REASONING_EFFORT,
        max_input_tokens=32768,
        max_output_tokens=4096,
        thinking=PiThinking.MAX,
    )

    chat_compat = chat_template.provider_document()["providers"]["hosted_vllm"]["compat"]
    effort_compat = reasoning_effort.provider_document()["providers"]["hosted_vllm"]["compat"]

    assert chat_compat["chatTemplateKwargs"] == {"enable_thinking": {"$var": "thinking.enabled"}}
    assert chat_compat["thinkingFormat"] == "chat-template"
    assert "chatTemplateKwargs" not in effort_compat
    assert effort_compat["supportsReasoningEffort"] is True
    assert effort_compat["thinkingFormat"] == "openai"
    assert effort_compat["requiresReasoningContentOnAssistantMessages"] is False
    assert "thinkingLevelMap" not in json.dumps(chat_template.provider_document())
    model = reasoning_effort.provider_document()["providers"]["hosted_vllm"]["models"][0]
    assert model["thinkingLevelMap"] == {"xhigh": "max", "max": "max"}
