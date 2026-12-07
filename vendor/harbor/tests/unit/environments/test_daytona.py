# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise Shellbox Daytona grading without provider credentials in the guest."""

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from daytona._utils.env import DaytonaEnvReader
from openai import (
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
)

from harbor.host_capabilities import HostCapabilities
from daytona import (
    CreateSandboxFromImageParams,
    CreateSnapshotParams,
    DaytonaNotFoundError,
    DaytonaTimeoutError,
    Resources,
)
from daytona_api_client_async import SnapshotState
from shellbox.backends.daytona.connection import DaytonaConnection, DEFAULT_DAYTONA_API_URL
from shellbox.backends.daytona.provider import ProviderWaitPolicy, retry_provider_call
from shellbox.backends.daytona.provisioning import DaytonaProvisioning
from harbor.agents.terminus_2.tmux_session import (
    TmuxCommandError,
    TmuxKeystrokeBatch,
    TmuxSession,
)
from harbor.environments import model_relay
from harbor.environments.execution import execute_shellbox_command
from harbor.environments.daytona import DaytonaEnvironment, task_snapshot_source
from harbor.environments.local import LocalEnvironment
from harbor.environments.model_relay import ModelRelay
from harbor.environments.qemu import QemuEnvironment
from harbor.environments.shellsim import ShellSimEnvironment
from harbor.models.task.config import EnvironmentConfig
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.environment_type import EnvironmentType
from harbor.trial.trial import Trial
from harbor.trial.queue import TrialQueue
from harbor.environments.factory import EnvironmentFactory
import harbor.environments.factory as environment_factory
from harbor.verifier.verifier import Verifier
from shellbox.http_service import HttpRequest, serve_http
from tests.unit.environments.transport import ChrootProcessMachine, ProcessMachine, available_port
from taskcompendium.harbor.runtime import TaskNetworkPolicyReceipt, TaskSpecRuntimeBinding, network_policy_qualified
from taskcompendium.identity import canonical_sha256


@pytest.mark.skipif(sys.platform != "linux" or os.geteuid() != 0, reason="Real Linux chroot needs root")
@pytest.mark.parametrize("with_bash", [False, True])
async def test_large_setup_command_runs_in_selected_shell_with_original_environment(tmp_path, with_bash):
    root = tmp_path / "guest"
    for binary in ("/bin/sh", "/bin/bash") if with_bash else ("/bin/sh",):
        libraries = subprocess.check_output(["ldd", binary], text=True)
        for source in {binary, *re.findall(r"/\S+", libraries)}:
            target = root / source.lstrip("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    (root / "workspace").mkdir()
    machine = ChrootProcessMachine(root, MachineSpec(PackageSpec(), workdir="/workspace"))
    # The source's 72 KB setup fits one Linux argument; duplicating it exceeds MAX_ARG_STRLEN.
    command = (
        "#" + "x" * 72_000 + "\n"
        "printf '%s\\n' \"$SETUP_VALUE\" \"$PWD\" \"${BASH_VERSION:+bash}\"\n"
        "printf '%s\\n' 'source stderr' >&2\n"
        "exit 23\n"
    )
    try:
        result = await execute_shellbox_command(
            machine,
            command,
            cwd="/workspace",
            env={"SETUP_VALUE": "quotes'\" and unicode λ"},
            timeout_sec=10,
            user="root",
        )
        assert result.return_code == 23
        assert result.stdout.splitlines() == ["quotes'\" and unicode λ", "/workspace", "bash" if with_bash else ""]
        assert result.stderr == "source stderr\n"
    finally:
        await machine.close()
from shellbox.image import DockerfileSource, RegistryImage
from shellbox.machine import Command, MachineSpec, NetworkPolicy, PackageSpec, UnsupportedMachineSpec


class ProcessFactory:
    def __init__(self, root: Path):
        self.root = root
        self.machine = None

    async def create(self, spec):
        self.machine = ProcessMachine(self.root, spec)
        return self.machine


@pytest.mark.parametrize(
    "environment_class",
    [DaytonaEnvironment, LocalEnvironment, QemuEnvironment, ShellSimEnvironment],
)
@pytest.mark.parametrize("capture_exit_code", [0, 42])
async def test_shellbox_environment_captures_terminus_scrollback_and_preserves_pipeline_failure(
    tmp_path, environment_class, capture_exit_code
):
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    tmux = binary_dir / "tmux"
    tmux.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = capture-pane ]; then\n'
        "  printf 'screen\\n'\n"
        '  case " $* " in\n'
        '    *" -S - "*)\n'
        '      printf "screen\\n0 0 40 0\\n"\n'
        '      exit "$TMUX_CAPTURE_EXIT_CODE"\n'
        "      ;;\n"
        "  esac\n"
        "fi\n"
    )
    tmux.chmod(0o755)
    machine = ProcessMachine(
        tmp_path / "guest", MachineSpec(PackageSpec(), workdir="/workspace")
    )
    # Substitute only the external transport; run the real adapter and Terminus scripts.
    adapter = object.__new__(environment_class)
    adapter.host_capabilities = HostCapabilities()
    adapter.machine = machine
    adapter.session_id = "capture-test"
    adapter.default_user = None
    adapter._persistent_env = {
        "PATH": f"{binary_dir}:/usr/bin:/bin",
        "TMUX_CAPTURE_EXIT_CODE": str(capture_exit_code),
    }
    if environment_class is LocalEnvironment:
        adapter.execution = None
    session = TmuxSession("capture-test", adapter)
    try:
        if capture_exit_code:
            with pytest.raises(TmuxCommandError):
                await session.send_keys_and_capture(
                    [TmuxKeystrokeBatch("echo hello\n", 0)]
                )
        else:
            output, alive = await session.send_keys_and_capture(
                [TmuxKeystrokeBatch("echo hello\n", 0)]
            )
            assert output == "Current Terminal Screen:\nscreen\n"
            assert alive is True
    finally:
        await machine.close()


@pytest.mark.parametrize("cleanup_failure", [False, True])
def test_cancelled_start_reclaims_a_late_daytona_machine(tmp_path, cleanup_failure):
    adapter = DaytonaEnvironment(
        environment_dir=tmp_path,
        environment_name="task",
        session_id="trial",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="test/image"),
        client_factory=lambda: pytest.fail("Unexpected provider access"),
    )

    async def run():
        async with asyncio.TaskGroup() as service_tasks:
            submitting, submitted = asyncio.Event(), asyncio.Event()
            closing, closed = asyncio.Event(), asyncio.Event()
            finish_cleanup = asyncio.Event()

            async def close():
                closing.set()
                await finish_cleanup.wait()
                closed.set()
                if cleanup_failure:
                    raise RuntimeError("Backend cleanup failed")

            async def create(spec):
                submitting.set()
                await submitted.wait()
                return SimpleNamespace(close=close)

            adapter.factory = SimpleNamespace(create=create)
            start = asyncio.create_task(
                adapter.start(False, service_tasks=service_tasks)
            )
            await asyncio.wait_for(submitting.wait(), 5)
            start.cancel("initial cancellation")
            submitted.set()
            await asyncio.wait_for(closing.wait(), 5)
            start.cancel("repeated cancellation")
            finish_cleanup.set()
            with pytest.raises(asyncio.CancelledError) as error:
                await asyncio.wait_for(start, 5)
            assert error.value.args == ("initial cancellation",)
            assert closed.is_set()

    asyncio.run(run())


def test_shellbox_daytona_runs_verifier_through_host_only_judge_relay(
    tmp_path, monkeypatch
):
    port = available_port()
    monkeypatch.setattr(model_relay, "MODEL_RELAY_PORT", port)
    monkeypatch.setenv("TOGETHER_API_KEY", "host-provider-private")
    task_dir = tmp_path / "task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir()
    (task_dir / "instruction.md").write_text("Answer the question.")
    (task_dir / "task.toml").write_text(
        '[environment]\ndocker_image="test/image@sha256:'
        + "a" * 64
        + '"\nallow_internet=false\nworkdir="/workspace"\n'
    )
    trial_paths = TrialPaths(tmp_path / "trial")
    trial_paths.mkdir()
    # This remains a sandbox grading script. The model key it sees is a dummy.
    (task_dir / "tests" / "test.sh").write_text(
        "#!/bin/sh\nset -eu\npython3 - <<'PY'\n"
        "import json, os, urllib.request\n"
        "assert os.environ['OPENAI_API_KEY'] == 'EMPTY'\n"
        "assert 'TOGETHER_API_KEY' not in os.environ\n"
        "request=urllib.request.Request(os.environ['OPENAI_BASE_URL']+'/chat/completions',data=json.dumps({'model':'guest-override','messages':[]}).encode(),headers={'Authorization':'Bearer EMPTY'})\n"
        "assert json.load(urllib.request.urlopen(request))['choices'][0]['message']['content'] == 'correct'\n"
        f"open({str(trial_paths.reward_text_path)!r},'w').write('1')\nPY\n"
    )
    original_client = httpx.AsyncClient

    def provider(request):
        assert request.url == "https://api.together.xyz/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer host-provider-private"
        assert json.loads(request.content)["model"] == "openai/gpt-oss-120b"
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "correct"}}]}
        )

    monkeypatch.setattr(
        model_relay.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(
            transport=httpx.MockTransport(provider), **kwargs
        ),
    )
    factory = ProcessFactory(tmp_path / "guest")

    async def run():
        async with asyncio.TaskGroup() as service_tasks:
            adapter = DaytonaEnvironment(
                host_capabilities=HostCapabilities(
                    daytona=DaytonaConnection(
                        api_key="host-daytona-private",
                        api_url=DEFAULT_DAYTONA_API_URL,
                        target="test-target",
                    ),
                    model_authentication={
                        "https://api.together.xyz/v1": "host-provider-private"
                    },
                ),
                guest_environment={},
                environment_dir=task_dir / "environment",
                environment_name="task",
                session_id="trial",
                trial_paths=trial_paths,
                task_env_config=EnvironmentConfig(
                    docker_image="test/image@sha256:" + "a" * 64,
                    allow_internet=False,
                    workdir="/workspace",
                ),
                mounts=[
                    {
                        "source": str(trial_paths.verifier_dir),
                        "target": "/logs/verifier",
                    }
                ],
                model_endpoint="https://api.together.xyz/v1",
                model_name="together_ai/openai/gpt-oss-120b",
            )
            adapter.factory = factory
            await adapter.start(False, service_tasks=service_tasks)
            try:
                unavailable = (
                    'python3 -c "import socket; s=socket.socket(); '
                    f"assert s.connect_ex(('127.0.0.1', {port})) != 0\""
                )
                assert (await adapter.exec(unavailable)).return_code == 0
                verifier = Verifier(
                    Task(task_dir),
                    trial_paths,
                    adapter,
                    override_env={
                        "OPENAI_API_KEY": "EMPTY",
                        "OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1",
                    },
                )
                async with adapter.verifier_model_access(service_tasks):
                    assert (await verifier.verify()).rewards == {"reward": 1.0}
                assert (await adapter.exec(unavailable)).return_code == 0
            finally:
                await adapter.stop(True)
            assert factory.machine.closed

    asyncio.run(run())


def test_daytona_rejects_legacy_dind_and_unknown_runtime_options(tmp_path):
    environment_dir = tmp_path / "environment"
    environment_dir.mkdir()
    arguments = dict(
        environment_dir=environment_dir,
        environment_name="task",
        session_id="trial",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="test/image"),
        client_factory=lambda: pytest.fail("Unexpected provider allocation"),
    )
    with pytest.raises(ValueError):
        DaytonaEnvironment(**arguments, dind_image="docker:dind")
    (environment_dir / "docker-compose.yaml").write_text("services: {}")
    with pytest.raises(ValueError):
        DaytonaEnvironment(**arguments)


async def test_installed_candidate_relay_buffers_sdk_events_and_keeps_judge_separate(
    tmp_path, monkeypatch
):
    async with asyncio.TaskGroup() as service_tasks:
        environment_dir = tmp_path / "environment"
        environment_dir.mkdir()
        candidate_port, judge_port = available_port(), available_port()
        monkeypatch.setattr(model_relay, "CANDIDATE_MODEL_RELAY_PORT", candidate_port)
        monkeypatch.setattr(model_relay, "MODEL_RELAY_PORT", judge_port)
        original_client = httpx.AsyncClient
        completion = {
            "id": "completion-one",
            "created": 1,
            "model": "candidate-model",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "answer",
                        "reasoning_content": "reason",
                        "tool_calls": [
                            {
                                "id": "call-one",
                                "type": "function",
                                "function": {
                                    "name": "shell",
                                    "arguments": '{"cmd":"pwd"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }

        def provider(request):
            payload = json.loads(request.content)
            if request.url.host == "judge.example":
                assert request.headers["authorization"] == "Bearer judge-private"
                assert payload["model"] == "judge-model"
                return httpx.Response(200, json={"judge": True})
            assert str(request.url) in {
                "https://candidate.example/proxy/t/host-capability/serve/v1/chat/completions",
                "https://candidate.example/proxy/t/host-capability/serve/tokenize",
            }
            assert request.headers["authorization"] == "Bearer candidate-private"
            assert payload["model"] == "candidate-model"
            if request.url.path.endswith("/tokenize"):
                assert payload["tools"][0]["type"] == "function"
                return httpx.Response(
                    200, json={"tokens": [1, 2], "count": 2, "max_model_len": 32}
                )
            assert payload["stream"] is False
            assert "stream_options" not in payload
            if payload.get("messages") == ["redirect"]:
                return httpx.Response(
                    302,
                    headers={
                        "Location": "https://unauthorized.example/candidate-private"
                    },
                )
            if payload.get("messages") == ["oversized"]:
                return httpx.Response(200, content=b"x" * (model_relay.MAX_BODY + 1))
            if payload.get("messages") == ["provider-failure"]:
                return httpx.Response(401, text="candidate-private host-capability")
            return httpx.Response(200, json=completion)

        monkeypatch.setattr(
            model_relay.httpx,
            "AsyncClient",
            lambda **kwargs: original_client(
                transport=httpx.MockTransport(provider), **kwargs
            ),
        )
        factory = ProcessFactory(tmp_path / "guest")
        adapter = DaytonaEnvironment(
            host_capabilities=HostCapabilities(
                daytona=None,
                model_authentication={
                    "https://candidate.example/proxy/t/host-capability/serve/v1": (
                        "candidate-private"
                    ),
                    "https://judge.example/v1": "judge-private",
                },
            ),
            guest_environment={},
            environment_dir=environment_dir,
            environment_name="task",
            session_id="trial",
            trial_paths=TrialPaths(tmp_path / "trial"),
            task_env_config=EnvironmentConfig(
                docker_image="test/image", workdir="/workspace"
            ),
            client_factory=lambda: pytest.fail("Unexpected provider access"),
            candidate_model_endpoint="https://candidate.example/proxy/t/host-capability/serve/v1",
            candidate_model_name="candidate-model",
            model_endpoint="https://judge.example/v1",
            model_name="judge-model",
            judge_access="runtime",
        )
        adapter.factory = factory
        await adapter.start(False, service_tasks=service_tasks)
        try:
            script = f"""
import json, os, urllib.request, urllib.error
assert os.environ['OPENAI_API_KEY'] == 'EMPTY'
assert os.environ['OPENAI_BASE_URL'] == 'http://127.0.0.1:{candidate_port}/v1'
assert not any(
    secret in value
    for value in os.environ.values()
    for secret in ('candidate-private', 'judge-private', 'host-capability')
)
def post(path, payload, port={candidate_port}):
    request = urllib.request.Request('http://127.0.0.1:'+str(port)+path, data=json.dumps(payload).encode(), headers={{'Authorization':'Bearer EMPTY'}})
    with urllib.request.urlopen(request) as response:
        return response.headers.get_content_type(), response.read().decode()
_, tokenized = post('/tokenize', {{'model':'guest-choice', 'messages':[], 'tools':[{{'type':'function'}}]}})
assert json.loads(tokenized)['tokens'] == [1, 2]
_, ordinary = post('/v1/chat/completions', {{'model':'guest-choice','messages':[]}})
assert json.loads(ordinary)['choices'][0]['message']['content'] == 'answer'
content_type, streamed = post('/v1/chat/completions', {{'model':'guest-choice','messages':[], 'stream':True, 'stream_options':{{'include_usage':True}}}})
assert content_type == 'text/event-stream'
events = [json.loads(event[6:]) for event in streamed.strip().split('\\n\\n')[:-1]]
assert streamed.endswith('data: [DONE]\\n\\n')
delta = events[0]['choices'][0]['delta']
assert delta['reasoning_content'] == 'reason' and delta['content'] == 'answer'
assert delta['tool_calls'][0]['index'] == 0 and delta['tool_calls'][0]['function']['arguments'] == '{{"cmd":"pwd"}}'
assert events[1]['choices'][0]['finish_reason'] == 'tool_calls'
assert events[2]['usage']['total_tokens'] == 8
assert json.loads(post('/v1/chat/completions', {{'model':'guest-choice','messages':[]}}, {judge_port})[1]) == {{'judge':True}}
try:
    post('/v1/embeddings', {{}})
    raise AssertionError('unsupported route accepted')
except urllib.error.HTTPError as error:
    assert error.code == 404
for failure in ('redirect', 'oversized', 'provider-failure'):
    try:
        post('/v1/chat/completions', {{'messages':[failure]}})
        raise AssertionError('upstream failure accepted')
    except urllib.error.HTTPError as error:
        assert error.code == (401 if failure == 'provider-failure' else 502)
        body = error.read().decode()
        assert 'candidate-private' not in body and 'host-capability' not in body
print('ok')
"""
            result = await adapter.exec(
                "python3 - <<'PY'\n" + script + "\nPY",
                env={
                    "OPENAI_API_KEY": "EMPTY",
                    "OPENAI_BASE_URL": f"http://127.0.0.1:{candidate_port}/v1",
                },
            )
            assert result.return_code == 0, result.stderr
            assert result.stdout.strip() == "ok"
        finally:
            await adapter.stop(True)
        assert factory.machine.closed


async def test_model_relay_serves_bounded_non_streaming_responses_for_simpleqa(
    tmp_path, monkeypatch
):
    async with asyncio.TaskGroup() as service_tasks:
        port = available_port()
        endpoint = "https://judge.example/proxy/t/host-capability/serve/v1"
        original_client = httpx.AsyncClient

        def provider(request):
            assert str(request.url) == endpoint + "/responses"
            assert request.headers["authorization"] == "Bearer judge-private"
            payload = json.loads(request.content)
            assert payload == {
                "model": "judge-model",
                "input": payload["input"],
                "max_output_tokens": 1024,
                "reasoning": {"effort": "low"},
            }
            if payload["input"] == "redirect":
                return httpx.Response(
                    302, headers={"Location": "https://other.example/judge-private"}
                )
            if payload["input"] == "error":
                return httpx.Response(500, text="judge-private host-capability")
            if payload["input"] == "oversized":
                return httpx.Response(200, content=b"x" * (model_relay.MAX_BODY + 1))
            assert payload["input"] == "Grade this answer."
            return httpx.Response(
                200,
                json={
                    "id": "resp-one",
                    "object": "response",
                    "created_at": 1,
                    "model": "judge-model",
                    "output": [
                        {
                            "id": "msg-one",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "CORRECT",
                                    "annotations": [],
                                }
                            ],
                        }
                    ],
                },
            )

        monkeypatch.setattr(
            model_relay.httpx,
            "AsyncClient",
            lambda **kwargs: original_client(
                transport=httpx.MockTransport(provider), **kwargs
            ),
        )
        machine = ProcessMachine(
            tmp_path / "guest", MachineSpec(PackageSpec(), workdir="/workspace")
        )
        relay = ModelRelay(endpoint, "judge-model", api_key="judge-private")
        script = f"""
import json, urllib.request, urllib.error
from openai import OpenAI
client = OpenAI(base_url='http://127.0.0.1:{port}/v1', api_key='EMPTY', max_retries=0)
response = client.responses.create(model='guest-model', input='Grade this answer.', max_output_tokens=1024, reasoning={{'effort':'low'}})
assert response.output_text == 'CORRECT'
base = {{'model':'guest-model', 'input':'Grade this answer.', 'max_output_tokens':1024, 'reasoning':{{'effort':'low'}}}}
def rejected(payload, status):
    request = urllib.request.Request('http://127.0.0.1:{port}/v1/responses', data=json.dumps(payload).encode(), headers={{'Authorization':'Bearer guest-override'}})
    try:
        urllib.request.urlopen(request)
        raise AssertionError('unsupported model request succeeded')
    except urllib.error.HTTPError as error:
        assert error.code == status
        body = error.read().decode()
        assert 'judge-private' not in body and 'host-capability' not in body
for key, value in (('stream', True), ('tools', []), ('store', True), ('previous_response_id', 'resp-other'), ('input', [])):
    rejected({{**base, key:value}}, 400)
for failure in ('redirect', 'error', 'oversized'):
    rejected({{**base, 'input':failure}}, 502)
rejected({{**base, 'input':'x' * {model_relay.MAX_BODY}}}, 400)
print('ok')
"""
        try:
            async with serve_http(
                machine, relay.handle, task_group=service_tasks, port=port
            ):
                result = await machine.run(Command((sys.executable, "-c", script)))
                assert result.exit_code == 0, result.stderr.decode()
                assert result.stdout.strip() == b"ok"
        finally:
            await machine.close()


@pytest.mark.parametrize(
    "status, upstream_error, expected_error, expected_code",
    [
        (
            401,
            {"message": "invalid host-private credential"},
            AuthenticationError,
            "authentication_error",
        ),
        (
            403,
            {"message": "forbidden host-private capability"},
            PermissionDeniedError,
            "authentication_error",
        ),
        (
            400,
            {"code": "context_length_exceeded", "message": "host-private details"},
            BadRequestError,
            "context_length_exceeded",
        ),
        (
            400,
            {
                "code": 400,
                "message": (
                    "This model's maximum context length is 131072 tokens: host-private details"
                ),
            },
            BadRequestError,
            "context_length_exceeded",
        ),
    ],
    ids=["authentication", "permission", "openai-context", "vllm-context"],
)
async def test_model_relay_preserves_sdk_error_classification_without_upstream_details(
    monkeypatch, status, upstream_error, expected_error, expected_code
):
    original_client = httpx.AsyncClient

    def provider(request):
        assert request.headers["authorization"] == "Bearer host-private"
        return httpx.Response(status, json={"error": upstream_error})

    class RelayClient(original_client):
        def __init__(self, **kwargs):
            kwargs.setdefault("transport", httpx.MockTransport(provider))
            super().__init__(**kwargs)

    monkeypatch.setattr(model_relay.httpx, "AsyncClient", RelayClient)
    endpoint = "https://provider.example/private-capability/v1"
    relay = ModelRelay(endpoint, "candidate", api_key="host-private")

    async def guest(request):
        response = await relay.handle(
            HttpRequest("POST", request.url.path, request.content)
        )
        assert b"host-private" not in response.body
        assert b"private-capability" not in response.body
        return httpx.Response(response.status, content=response.body)

    async with AsyncOpenAI(
        base_url="http://guest.test/v1",
        api_key="EMPTY",
        max_retries=0,
        http_client=RelayClient(transport=httpx.MockTransport(guest)),
    ) as client:
        with pytest.raises(expected_error) as failure:
            await client.chat.completions.create(model="guest-choice", messages=[])
    assert failure.value.code == expected_code
    assert "host-private" not in str(failure.value)


def test_host_connection_prevents_sdk_ambient_auth_and_destination_fallback(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DAYTONA_JWT_TOKEN", "ambient-jwt-must-not-be-used")
    monkeypatch.setenv("DAYTONA_API_URL", "https://ambient.invalid/api")
    protected = {
        "DAYTONA_API_KEY",
        "DAYTONA_JWT_TOKEN",
        "DAYTONA_ORGANIZATION_ID",
        "DAYTONA_API_URL",
        "DAYTONA_SERVER_URL",
        "DAYTONA_TARGET",
    }

    def environment_value(reader, name):
        assert (
            name not in protected
        ), "Daytona SDK attempted ambient connection resolution"
        return None

    monkeypatch.setattr(DaytonaEnvReader, "get", environment_value)

    async def run():
        async with asyncio.TaskGroup() as service_tasks:
            adapter = DaytonaEnvironment(
                host_capabilities=HostCapabilities(
                    daytona=DaytonaConnection(
                        api_key="explicit-key",
                        api_url=DEFAULT_DAYTONA_API_URL,
                        target="test-target",
                    ),
                    model_authentication={},
                ),
                guest_environment={},
                environment_dir=tmp_path,
                environment_name="task",
                session_id="trial",
                trial_paths=TrialPaths(tmp_path / "trial"),
                task_env_config=EnvironmentConfig(docker_image="test/image"),
            )
            client = adapter.factory.client_factory()
            await client.close()

    asyncio.run(run())


async def _provider_exec(command, **kwargs):
    """Stand in for the guest's command probes with an image workdir of `/`."""
    if kwargs.get("cwd") is None:
        return SimpleNamespace(exit_code=0, result="/\n")
    return SimpleNamespace(exit_code=0, result="")


class RecordingSnapshotClient:
    """Fake provider that records the snapshot and sandbox requests it receives."""

    def __init__(self):
        self.snapshot_params = None
        self.sandbox_params = None
        self.sandbox = SimpleNamespace(
            id="11111111-1111-4111-8111-111111111111", process=SimpleNamespace(exec=_provider_exec)
        )
        self.closed = False
        self.snapshot = self

    async def get(self, name):
        raise DaytonaNotFoundError("Snapshot does not exist", status_code=404)

    async def create(self, params, timeout=None):
        if isinstance(params, CreateSnapshotParams):
            self.snapshot_params = params
            return SimpleNamespace(name=params.name, state=SnapshotState.ACTIVE, error_reason=None)
        self.sandbox_params = params
        return self.sandbox

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        self.closed = True


def test_daytona_adapter_launches_from_the_override_snapshot_request(tmp_path):
    environment_dir = tmp_path / "environment"
    environment_dir.mkdir()
    (environment_dir / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    client = RecordingSnapshotClient()

    adapter = DaytonaEnvironment(
        environment_dir=environment_dir,
        environment_name="task",
        session_id="trial",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=EnvironmentConfig(
            allow_internet=False,
            cpus=1,
            memory_mb=1024,
            storage_mb=1024,
        ),
        override_cpus=2,
        override_memory_mb=2049,
        override_storage_mb=1025,
        client_factory=lambda: client,
    )

    async def run():
        async with asyncio.TaskGroup() as service_tasks:
            await adapter.start(False, service_tasks=service_tasks)
            await adapter.stop(True)

    asyncio.run(run())

    # The provider received the job's effective resources, rounded the way the
    # snapshot identity requires, and the sandbox started from that snapshot.
    assert client.snapshot_params is not None
    assert client.snapshot_params.resources == Resources(cpu=2, memory=3, disk=2, gpu=None)
    assert client.snapshot_params.name.startswith("shellbox-")
    assert client.sandbox_params is not None
    assert client.sandbox_params.snapshot == client.snapshot_params.name
    assert client.sandbox_params.network_block_all is True
    assert client.closed


def test_declarative_adapter_builds_the_sandbox_image_without_a_snapshot(tmp_path):
    environment_dir = tmp_path / "environment"
    environment_dir.mkdir()
    (environment_dir / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    client = RecordingSnapshotClient()

    adapter = DaytonaEnvironment(
        environment_dir=environment_dir,
        environment_name="task",
        session_id="trial",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=EnvironmentConfig(cpus=1, memory_mb=1024, storage_mb=1024),
        override_cpus=2,
        override_memory_mb=2049,
        override_storage_mb=1025,
        provisioning=DaytonaProvisioning.DECLARATIVE,
        client_factory=lambda: client,
    )

    async def run():
        async with asyncio.TaskGroup() as service_tasks:
            await adapter.start(False, service_tasks=service_tasks)
            await adapter.stop(True)

    asyncio.run(run())

    assert client.snapshot_params is None
    assert isinstance(client.sandbox_params, CreateSandboxFromImageParams)
    assert client.sandbox_params.resources == Resources(cpu=2, memory=3, disk=2, gpu=None)
    with pytest.raises(ValueError):
        adapter.snapshot_request()


def test_task_snapshot_source_selects_and_validates_the_task_environment(tmp_path) -> None:
    assert task_snapshot_source("fixture:tag", tmp_path) == RegistryImage("fixture:tag")

    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM ubuntu:24.04\n")
    assert task_snapshot_source(None, tmp_path) == DockerfileSource(tmp_path.resolve(), dockerfile.resolve())

    dockerfile.write_text("FROM ubuntu:24.04\nADD payload /opt\n")
    with pytest.raises(UnsupportedMachineSpec, match="ADD"):
        task_snapshot_source(None, tmp_path)

    with pytest.raises(UnsupportedMachineSpec, match="registry image or Dockerfile"):
        task_snapshot_source(None, tmp_path / "absent")


@pytest.mark.asyncio
@pytest.mark.parametrize(("attempt_timeout", "cleanup_recovery"), [(None, False), (60.0, False), (5.0, False), (600.0, True)])
async def test_daytona_trial_resource_probe_wait_preserves_source_budget_and_verdict(tmp_path, monkeypatch, attempt_timeout, cleanup_recovery):
    loop = asyncio.get_running_loop()
    now = loop.time
    offset = [0.0]
    monkeypatch.setattr(loop, "time", lambda: now() + offset[0])

    async def backoff(delay):
        offset[0] += delay
        await asyncio.sleep(0)

    monkeypatch.setattr("shellbox.backends.daytona.provider.sleep", backoff)
    counters = tmp_path / "cgroup"
    counters.mkdir()
    (counters / "cpu.stat").write_text("usage_usec 1500000\n")
    (counters / "memory.events").write_text("oom_kill 2\n")

    class ProbeTransport(ProcessMachine):
        failed = False

        def argument(self, value):
            return super().argument(value.replace("/sys/fs/cgroup", str(counters)))

        async def run(self, command):
            if any("cpu.stat" in arg for arg in command.argv) and not self.failed:
                self.failed = True
                raise DaytonaTimeoutError("Provider resource probe timed out", headers={"Retry-After": "17"})
            return await super().run(command)

        async def close(self):
            failures = 0

            async def delete():
                nonlocal failures
                if cleanup_recovery and failures < 3:
                    failures += 1
                    raise DaytonaTimeoutError("Provider deletion timed out", headers={"Retry-After": "120"})
                await super(ProbeTransport, self).close()

            await retry_provider_call("sandbox.delete", delete, wait_policy=ProviderWaitPolicy.JOB)

    class ProbeFactory:
        async def create(self, spec):
            return ProbeTransport(tmp_path / "guest", spec)

    class ProbeEnvironment(DaytonaEnvironment):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.factory = ProbeFactory()

    monkeypatch.setattr(environment_factory, "_load_environment_class", lambda _: ProbeEnvironment)
    task = tmp_path / "task"
    for name in ("environment", "solution", "tests"):
        (task / name).mkdir(parents=True)
    (task / "instruction.md").write_text("Write done to answer.txt.")
    (task / "task.toml").write_text(
        '[agent]\ntimeout_sec=2\n[verifier]\ntimeout_sec=2\n'
        '[environment]\ndocker_image="fixture"\nworkdir="/workspace"\n'
    )
    (task / "solution/solve.sh").write_text("printf done > answer.txt; printf 'once\\n' >> runs\n")
    (task / "tests/test.sh").write_text(
        f'test "$(cat answer.txt)" = done && printf 1 > {tmp_path / "guest/logs/verifier/reward.txt"}\n'
    )
    config = TrialConfig(
        task=TaskConfig(path=task), trials_dir=tmp_path / "trials",
        trial_attempt_timeout_sec=attempt_timeout,
        environment=TrialEnvironmentConfig(type=EnvironmentType.DAYTONA),
        agent=AgentConfig(name="oracle", kwargs={"resource_usage_filename": "resource-usage.json"}),
    )
    # Queue supervision is the real, non-pausable overall attempt boundary.
    queue = TrialQueue(n_concurrent=1)
    result = await queue.submit(config)
    if attempt_timeout == 5.0:
        assert result.exception_info.exception_type == "TrialTimeoutError"
        assert result.verifier_result is None
        return
    if attempt_timeout is None:
        assert result.exception_info is not None
        assert result.verifier_result is None
        return
    assert result.exception_info is None
    assert result.verifier_result.rewards == {"reward": 1.0}
    assert (tmp_path / "guest/workspace/runs").read_text().splitlines() == ["once"]
    exit_code, = (tmp_path / "trials").rglob("agent/exit-code.txt")
    assert exit_code.read_text() == "0"
    assert json.loads((exit_code.parent / "resource-usage.json").read_text())["oom_kills"] == 0


@pytest.mark.parametrize(
    "allow_internet, declared, override",
    [(True, "allow", None), (False, "deny", None), (False, "allow", None), (True, "allow", "block_all")],
)
async def test_declarative_harbor_starts_and_deletes_without_a_snapshot_service(tmp_path, allow_internet, declared, override):
    class Provider:
        def __init__(self):
            self.id = "22222222-2222-4222-8222-222222222222"
            self.created = None
            self.deleted = False
            self.process = SimpleNamespace(exec=self.exec)

        async def exec(self, *args, **kwargs):
            return SimpleNamespace(exit_code=0, result="/usr/bin/setsid")

        async def get_work_dir(self):
            return "/testbed"

        async def create(self, params, *, timeout):
            self.created = params
            return self

        async def get(self, name):
            assert name == self.created.name
            return self

        async def delete(self, sandbox, *, wait=False):
            assert sandbox is self
            self.deleted = True

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    provider = Provider()
    task = tmp_path / "task"
    environment_dir = task / "environment"
    environment_dir.mkdir(parents=True)
    runtime = {"task_machine": {"network": declared}, "verifier_machine": {"network": declared}}
    binding = TaskSpecRuntimeBinding(task_sha256="a" * 64, runtime_sha256=canonical_sha256(runtime), runtime=runtime)
    (task / "source-runtime.json").write_text(binding.model_dump_json())
    paths = TrialPaths(tmp_path / "trial")
    paths.mkdir()
    dockerfile = environment_dir / "Dockerfile"
    dockerfile.write_text("FROM python:3.12-slim\nWORKDIR /testbed\n")
    environment = EnvironmentFactory.create_environment(
        type=EnvironmentType.DAYTONA,
        environment_dir=environment_dir,
        environment_name="eval-task",
        session_id="eval-trial",
        trial_paths=paths,
        task_env_config=EnvironmentConfig(cpus=2, memory_mb=4096, storage_mb=10240, allow_internet=allow_internet),
        provisioning="declarative",
        network_policy={"mode": override} if override else None,
        client_factory=lambda: provider,
    )
    async with asyncio.TaskGroup() as service_tasks:
        if allow_internet != (declared == "allow") or override is not None:
            with pytest.raises(UnsupportedMachineSpec, match="network.*differs"):
                await environment.start(False, service_tasks=service_tasks)
            assert provider.created is None
            assert not (paths.trial_dir / "network-policy.json").exists()
            return
        await environment.start(False, service_tasks=service_tasks)
        assert isinstance(provider.created, CreateSandboxFromImageParams)
        assert provider.created.image.dockerfile() == dockerfile.read_text()
        assert provider.created.resources.cpu == 2
        assert provider.created.network_block_all == (not allow_internet)
        observation = TaskNetworkPolicyReceipt.model_validate_json((paths.trial_dir / "network-policy.json").read_text())
        assert network_policy_qualified(binding, observation)
        assert observation.actor_effective == observation.verifier_effective == NetworkPolicy(declared)
        await environment.stop(True)
    assert provider.deleted
