# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests of Harbor's installed OpenCode agent as a RolloutEngine harness."""

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, Command, CommandSemantics, ExitReason, Result, UnsupportedMachineSpec
from taskcompendium.models import ConversationInput, EnvironmentRequirements, ProviderRequirement, TextMessage

from rolloutengine.agents import bundle as bundle_module
from rolloutengine.agents.environment import MachineEnvironment
from rolloutengine.agents.opencode import agent as opencode_agent
from rolloutengine.agents.opencode.agent import (
    AUTHENTICATION_FAILURE_MARKER,
    AgentKilledBySignalError,
    ContextLengthExceededError,
    ModelAuthenticationError,
    NonZeroAgentExitCodeError,
    OpencodeAgent,
    OpencodeOptions,
)
from rolloutengine.agents.taskcontext import MCP_INTERFACE
from rolloutengine.engine import RolloutEngine
from rolloutengine.models import TaskRolloutSpec
from rolloutengine.test_support import arithmetic_task, machine_runtime, rollout_limits

MODEL = "teacher-model"
INSTALLED_OPENCODE_VERSION = "1.19.6"
INSTALL = bundle_module.NodeBundle(
    node_url="https://example.invalid/node.tar.xz",
    node_sha256="a" * 64,
    package=f"opencode-ai@{INSTALLED_OPENCODE_VERSION}",
    version=INSTALLED_OPENCODE_VERSION,
)
requires_node_shell = pytest.mark.skipif(
    shutil.which("node") is None or shutil.which("stdbuf") is None,
    reason="OpenCode's launch command needs Node and coreutils",
)


def task(instruction: str = "Say done.", **update):
    return arithmetic_task(context=ConversationInput(events=(TextMessage(role="user", content=instruction),)), **update)


def mcp_provider(transport: str, url: str) -> ProviderRequirement:
    return ProviderRequirement(action_interface=MCP_INTERFACE, initial_state={"transport": transport, "url": url})


def test_opencode_options_reserve_the_reply_inside_the_served_window():
    options = OpencodeOptions(model=MODEL, max_input_tokens=98304, max_output_tokens=12288)
    limit = options.model_limit()

    assert limit["output"] == 12288
    assert limit["context"] + limit["output"] < 98304
    with pytest.raises(ValueError, match="must not exceed max_input_tokens"):
        OpencodeOptions(model=MODEL, max_input_tokens=4096, max_output_tokens=8192)
    with pytest.raises(ValueError, match="positive"):
        OpencodeOptions(model=MODEL, max_input_tokens=0, max_output_tokens=0)
    with pytest.raises(ValueError, match="pinned OpenCode install provides"):
        OpencodeOptions(model=MODEL, max_input_tokens=4096, max_output_tokens=1024, version="1.0.0", install=INSTALL)


def test_opencode_config_registers_the_relay_as_the_models_provider():
    options = OpencodeOptions(model=MODEL, max_input_tokens=32768, max_output_tokens=4096)
    document = options.config_document(
        {"search": {"transport": "sse", "url": "http://127.0.0.1:9000/sse"}},
    )

    provider = document["provider"]["hosted_vllm"]
    assert provider["npm"] == "@ai-sdk/openai-compatible"
    assert provider["options"] == {
        "baseURL": "http://127.0.0.1:8788/v1",
        "apiKey": "EMPTY",
        "timeout": False,
        "headerTimeout": False,
        "chunkTimeout": False,
    }
    assert provider["models"] == {MODEL: {"name": MODEL, "limit": options.model_limit()}}
    assert document["mcp"] == {"search": {"type": "remote", "url": "http://127.0.0.1:9000/sse", "oauth": False}}
    assert document["agent"] == {
        "title": {"disable": True},
        "explore": {"disable": True},
        "general": {"disable": True},
        "summary": {"disable": True},
    }
    assert document["permission"] == {"task": "deny"}
    assert "chat_template_kwargs" not in json.dumps(document)


class RecordingEnvironment:
    """A task machine that records the commands and uploads of an agent's setup."""

    def __init__(self, tmp_path: Path, stdout: str):
        self.commands: list[tuple[str, str | None, dict[str, str] | None]] = []
        self.uploads: list[tuple[str, str]] = []
        self.tmp_path = tmp_path
        self.stdout = stdout

    async def exec(self, command: str, cwd: str | None = None, env: dict[str, str] | None = None, **kwargs):
        self.commands.append((command, kwargs.get("user"), env))
        return opencode_agent.ExecResult(stdout=self.stdout, stderr="", return_code=0)

    async def upload_file(self, source_path: Path, target_path: str) -> None:
        self.uploads.append((str(source_path), target_path))


async def test_opencode_installs_its_bundle_before_checking_the_version(tmp_path, monkeypatch):
    tarball = tmp_path / "bundle.tar.gz"
    tarball.write_bytes(b"fixture")
    monkeypatch.setattr(bundle_module, "bundle_tarball", lambda bundle: tarball)
    environment = RecordingEnvironment(tmp_path, f"{INSTALLED_OPENCODE_VERSION}\n")
    agent = OpencodeAgent(
        OpencodeOptions(model=MODEL, max_input_tokens=32768, max_output_tokens=4096, install=INSTALL),
        environment,
        {},
    )

    await agent.setup()

    assert environment.uploads == [(str(tarball), "/tmp/agent-bundle.tar.gz")]
    commands = [command for command, _, _ in environment.commands]
    installed = next(index for index, command in enumerate(commands) if command.startswith("mkdir -p /opt/"))
    versioned = next(index for index, command in enumerate(commands) if command.endswith("opencode --version"))
    assert installed < versioned
    assert environment.commands[versioned][2]["PATH"].startswith("/opt/harbor-opencode/bin:")
    assert agent.version == INSTALLED_OPENCODE_VERSION


async def test_opencode_setup_rejects_a_mismatched_version(tmp_path):
    environment = RecordingEnvironment(tmp_path, "1.18.0\n")
    agent = OpencodeAgent(
        OpencodeOptions(model=MODEL, max_input_tokens=32768, max_output_tokens=4096, version=INSTALLED_OPENCODE_VERSION),
        environment,
        {},
    )

    with pytest.raises(RuntimeError, match="but the agent requires"):
        await agent.setup()


def fake_opencode(tmp_path: Path, body: str) -> None:
    """An ``opencode`` command that checks its arguments and prints ``body`` as its JSON stream."""
    command = tmp_path / "opencode"
    command.write_text(
        f"""#!/bin/bash
if [[ "$1" == --version ]]; then
  echo "{INSTALLED_OPENCODE_VERSION}"
  exit
fi
while (( $# )); do
  case "$1" in
    --model=*|run|--format=json|--thinking|--auto) shift ;;
    *) exit 2 ;;
  esac
done
[[ $# == 0 ]] || exit 2
cat > instruction.txt
cp opencode.json opencode-config.json
cat opencode-events.jsonl
{body}
"""
    )
    command.chmod(0o755)


class LocalOpencode:
    """A task machine that runs its commands on this host, in ``tmp_path``."""

    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path

    async def run(self, command: Command) -> Result:
        result = await asyncio.to_thread(
            subprocess.run,
            command.argv,
            cwd=self.tmp_path,
            env={**command.env, "HOME": str(self.tmp_path), "PATH": f"{self.tmp_path}:{os.environ['PATH']}"},
            capture_output=True,
            timeout=30,
        )
        return Result(result.returncode, result.stdout, result.stderr, False, False, ExitReason.EXITED)

    async def upload(self, source: Path, target: str) -> None:
        shutil.copyfile(source, target)


@requires_node_shell
@pytest.mark.parametrize(
    ("error", "failure"),
    [
        pytest.param({"name": "APIError", "data": {"message": "Cannot connect to API"}}, NonZeroAgentExitCodeError),
        pytest.param(
            {"name": "APIError", "data": {"message": "AuthenticationError: invalid api key"}}, ModelAuthenticationError
        ),
        pytest.param(
            {"name": "APIError", "data": {"message": "Bad Request: maximum context length is 32768 tokens"}},
            ContextLengthExceededError,
        ),
    ],
)
async def test_opencode_launch_classifies_its_error_events(tmp_path, monkeypatch, error, failure):
    fake_opencode(tmp_path, "")
    (tmp_path / "opencode-events.jsonl").write_text(
        json.dumps({"type": "step_finish", "part": {"reason": "stop"}})
        + "\n"
        + json.dumps({"type": "error", "error": error})
        + "\n"
    )
    monkeypatch.setattr(opencode_agent, "AGENT_LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(opencode_agent, "CONFIG_RELATIVE_PATH", "opencode.json")
    options = OpencodeOptions(model=MODEL, max_input_tokens=32768, max_output_tokens=4096)
    agent = OpencodeAgent(options, MachineEnvironment(LocalOpencode(tmp_path), "fixture"), {})
    instruction = "- Preserve the 'state dictionary'.\n- Say done."

    await agent.setup()
    with pytest.raises(failure) as failed:
        await agent.run(instruction)

    if failure is NonZeroAgentExitCodeError:
        assert AUTHENTICATION_FAILURE_MARKER not in failed.value.result.stderr
    assert (tmp_path / "instruction.txt").read_text() == instruction
    assert json.loads((tmp_path / "opencode-config.json").read_text())["provider"]["hosted_vllm"]["models"][MODEL] == {
        "name": MODEL,
        "limit": options.model_limit(),
    }
    assert not (tmp_path / "opencode.json").exists()


@requires_node_shell
async def test_opencode_succeeds_without_an_error_event(tmp_path, monkeypatch):
    fake_opencode(tmp_path, "")
    (tmp_path / "opencode-events.jsonl").write_text(
        json.dumps({"type": "text", "part": {"type": "text", "text": "done"}}) + "\n"
    )
    monkeypatch.setattr(opencode_agent, "AGENT_LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(opencode_agent, "CONFIG_RELATIVE_PATH", "opencode.json")
    agent = OpencodeAgent(
        OpencodeOptions(model=MODEL, max_input_tokens=32768, max_output_tokens=4096),
        MachineEnvironment(LocalOpencode(tmp_path), "fixture"),
        {},
    )

    await agent.setup()
    await agent.run("Say done.")

    assert (tmp_path / "logs" / "opencode.txt").exists()


@requires_node_shell
async def test_a_signal_kill_is_infrastructure(tmp_path, monkeypatch):
    command = tmp_path / "opencode"
    command.write_text('#!/bin/bash\nif [[ "$1" == --version ]]; then echo 1.19.6; exit; fi\nkill -9 $$\n')
    command.chmod(0o755)
    monkeypatch.setattr(opencode_agent, "AGENT_LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(opencode_agent, "CONFIG_RELATIVE_PATH", "opencode.json")
    agent = OpencodeAgent(
        OpencodeOptions(model=MODEL, max_input_tokens=32768, max_output_tokens=4096),
        MachineEnvironment(LocalOpencode(tmp_path), "fixture"),
        {},
    )

    await agent.setup()
    with pytest.raises(AgentKilledBySignalError):
        await agent.run("Say done.")


def test_opencode_requires_a_machine_that_can_run_its_process_relay():
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=f"example.invalid/oc@sha256:{'1' * 64}"
    )
    spec = TaskRolloutSpec(
        task=task(environment_requirements=environment),
        harness="opencode",
        task_machine=machine_runtime(),
        verifier_machine=None,
        limits=rollout_limits(),
    )
    options = OpencodeOptions(model=MODEL, max_input_tokens=2048, max_output_tokens=256)
    harnesses = {"opencode": opencode_agent.opencode_harness(options)}
    iris = ShellboxConfig(order=(Backend.IRIS,)).context()
    with pytest.raises(UnsupportedMachineSpec):
        RolloutEngine(iris, harnesses).check(spec)
    docker = ShellboxConfig(order=(Backend.DOCKER,)).context()
    RolloutEngine(docker, harnesses).check(spec)
