# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Daytona adapter against a local process and filesystem fake."""

import asyncio
import base64
import json
import math
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from pathlib import Path
from ssl import SSLCertVerificationError
from types import SimpleNamespace

import pytest
from aiohttp import ClientResponseError, RequestInfo, web
from aiohttp.test_utils import TestServer

pytest.importorskip("daytona")

from daytona import (
    AsyncDaytona,
    CreateSandboxFromImageParams,
    CreateSandboxFromSnapshotParams,
    DaytonaConfig,
    DaytonaConflictError,
    DaytonaConnectionError,
    DaytonaError,
    DaytonaNotFoundError,
    DaytonaTimeoutError,
    DaytonaValidationError,
    Image,
    Resources,
    SandboxState,
)
from daytona._async import snapshot as daytona_async_snapshot
from daytona._utils.errors import intercept_errors
from daytona_api_client_async import SnapshotState
from daytona_toolbox_api_client_async.exceptions import ApiException as ToolboxApiException
from multidict import CIMultiDict, CIMultiDictProxy
from rigging.task_errors import ErrorIdentity, RetryDisposition
from shellbox.backends.daytona import machine as daytona_machine
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.backends.daytona.errors import daytona_error_identity, daytona_operation_failure
from shellbox.backends.daytona.machine import (
    MAX_CONCURRENT_CREATES,
    MAX_START_RETRIES,
    PROVIDER_DIAGNOSTIC_CHAR_LIMIT,
    DaytonaImageBuild,
    DaytonaMachine,
    DaytonaMachineFactory,
    DaytonaNetworkMode,
    DaytonaNetworkPolicy,
    DaytonaOutputUnavailable,
    _create_sandbox,
    _delete_named_sandbox,
    _startup_command,
    retryable_start_failure,
)
from shellbox.backends.daytona.snapshot import (
    SnapshotRequest,
    list_snapshots,
    purge_stale_snapshots,
    snapshot_name,
    snapshot_request_for_spec,
    snapshot_resources,
)
from shellbox.backends.daytona.transient import retry_transient
from shellbox.backends.docker.machine import DockerMachine, DockerMachineFactory, docker
from shellbox.context import ShellboxContext
from shellbox.image import DockerfileSource, InlineFile, RegistryImage, TaskResource
from shellbox.machine import (
    DAYTONA_MAX_SANDBOX_DISK_MB,
    LINUX_PROCESS_CAPABILITIES,
    Command,
    CommandOutputLost,
    DockerImage,
    ExitReason,
    Machine,
    MachineCapability,
    MachineDiskFull,
    MachineOperationFailed,
    MachineSpec,
    MachineTerminated,
    MachineUnavailable,
    NetworkPolicy,
    Result,
    UnsupportedMachineSpec,
    finish_setup,
    matches_execution_requirements,
)
from shellbox.network_observation import NetworkState, capture_network_observations
from yarl import URL


@pytest.fixture(autouse=True)
def offline_probe_on_loopback(monkeypatch):
    """Point the offline-sandbox egress probe at a closed loopback port, since the fakes run it on this host.

    Nothing listens on the discard port, so the real probe script runs and reports CLOSED without the network.
    """
    monkeypatch.setattr(daytona_machine, "EGRESS_PROBE_TARGETS", (("127.0.0.1", 9),))
    monkeypatch.setattr(daytona_machine, "CUTOFF_POLL", 0.0)


@pytest.fixture(autouse=True)
def poll_local_commands_promptly(monkeypatch):
    """Let local subprocesses report completion within the tests' command deadlines."""
    monkeypatch.setattr(daytona_machine, "COMMAND_POLL_SECONDS", 0.01)


def offline_answer(command: str) -> SimpleNamespace | None:
    """A sandbox without egress answering the egress probe, for fakes that answer every other command alike."""
    return SimpleNamespace(exit_code=0, result="CLOSED\n") if "/dev/tcp" in command else None


def sandbox_json(sandbox_id: str, state: str, toolbox_url: str) -> dict:
    """A Daytona API sandbox record named ``fixture``."""
    return {
        "id": sandbox_id,
        "organizationId": "fixture",
        "name": "fixture",
        "user": "root",
        "env": {},
        "labels": {},
        "public": False,
        "networkBlockAll": False,
        "target": "us",
        "cpu": 2,
        "gpu": 0,
        "memory": 4,
        "disk": 10,
        "state": state,
        "toolboxProxyUrl": toolbox_url,
    }


@pytest.mark.parametrize("failure", ["rejected_post", "late_get", "prolonged_throttle", "deadline", "cancelled"])
def test_daytona_creation_recovers_named_sandbox_after_throttling(monkeypatch, failure):
    async def scenario():
        requests = []
        delays = []
        waiting = asyncio.Event()

        async def wait(delay):
            delays.append(delay)
            waiting.set()
            if failure in {"deadline", "cancelled"}:
                await asyncio.Future()

        monkeypatch.setattr("shellbox.backends.daytona.machine.sleep", wait)

        created = False

        async def endpoint(request):
            nonlocal created
            if request.headers.get("Upgrade", "").lower() == "websocket":
                websocket = web.WebSocketResponse()
                await websocket.prepare(request)
                async for _ in websocket:
                    pass
                return websocket
            requests.append(request.method)
            if request.method == "POST" and created:
                return web.json_response({"message": "name already exists"}, status=409)
            if (request.method == "GET" and created and requests.count("GET") > 1) or (
                request.method == "POST"
                and (
                    failure == "late_get"
                    or (failure == "rejected_post" and requests.count("POST") == 2)
                    or (failure == "prolonged_throttle" and requests.count("POST") == 10)
                )
            ):
                created = True
                return web.json_response(
                    sandbox_json(
                        "created-once",
                        "started",
                        "" if failure == "late_get" and request.method == "POST" else "https://fixture.invalid/toolbox",
                    )
                )
            return web.json_response(
                {"message": "rate limited"}, status=429, headers={"Retry-After-sandbox-create": "17"}
            )

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", endpoint)
        async with TestServer(app) as server:
            async with AsyncDaytona(
                DaytonaConfig(api_key="fixture", api_url=str(server.make_url("")).rstrip("/"))
            ) as client:
                params = CreateSandboxFromSnapshotParams(name="fixture", snapshot="fixture")
                if failure in {"rejected_post", "prolonged_throttle"}:
                    sandbox = await _create_sandbox(client, params, 60)
                    assert sandbox.id == "created-once"
                    attempts = 2 if failure == "rejected_post" else 10
                    assert requests == ["POST"] * attempts
                    assert len(delays) == attempts - 1 and all(delay >= 17 for delay in delays)
                elif failure == "deadline":
                    with pytest.raises(TimeoutError):
                        async with asyncio.timeout(None) as deadline:

                            async def expire_when_waiting():
                                await waiting.wait()
                                deadline.reschedule(asyncio.get_running_loop().time())

                            expiration = asyncio.create_task(expire_when_waiting())
                            try:
                                await _create_sandbox(client, params, 60)
                            finally:
                                await expiration
                    assert requests == ["POST"]
                elif failure == "cancelled":
                    task = asyncio.create_task(_create_sandbox(client, params, 60))
                    await waiting.wait()
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    assert requests == ["POST"]
                else:
                    sandbox = await _create_sandbox(client, params, 60)
                    assert sandbox.id == "created-once"
                    assert requests == ["POST", "GET", "POST", "GET"]
                    assert len(delays) == 1 and delays[0] >= 17

    asyncio.run(scenario())


def test_daytona_start_retry_covers_a_provider_failure_and_not_a_refusal(monkeypatch):
    """A provider-side start failure is replaced; a refusal Shellbox raises itself is not."""
    provider_failure = ErrorIdentity(
        exception_type="MachineOperationFailed",
        operation="start",
        provider_status_code=503,
    )
    assert retryable_start_failure(MachineOperationFailed("provider", failure=provider_failure))
    assert not retryable_start_failure(MachineOperationFailed("Daytona egress probe did not answer"))

    # The provider's refusal to fit a sandbox is marked permanent by its status, but it is a capacity
    # refusal: the same spec succeeds once the account has room.
    capacity_refusal = ErrorIdentity(
        exception_type="MachineOperationFailed",
        operation="start",
        cause_type="DaytonaValidationError",
        provider_status_code=400,
    )
    assert retryable_start_failure(MachineOperationFailed("provider", failure=capacity_refusal))
    malformed = ErrorIdentity(
        exception_type="MachineOperationFailed",
        operation="start",
        cause_type="DaytonaBadRequestError",
        provider_status_code=400,
    )
    assert not retryable_start_failure(MachineOperationFailed("provider", failure=malformed))

    async def scenario():
        attempts = []

        async def wait(delay):
            return None

        monkeypatch.setattr("shellbox.backends.daytona.machine.sleep", wait)

        class Backend(DaytonaMachineFactory):
            async def _create_once(self, spec, timeout, deadline, *, attempt):
                attempts.append(attempt)
                if len(attempts) == 1:
                    raise MachineOperationFailed("provider", failure=provider_failure)
                return "machine"

        backend = object.__new__(Backend)
        backend.create_timeout = 120.0
        assert (
            await DaytonaMachineFactory.create.__wrapped__(backend, SimpleNamespace(startup_timeout=None)) == "machine"
        )
        assert attempts == [0, 1]

    asyncio.run(scenario())


def test_daytona_start_retry_stops_at_the_cap(monkeypatch):
    provider_failure = ErrorIdentity(
        exception_type="MachineOperationFailed", operation="start", provider_status_code=503
    )

    async def scenario():
        attempts = []

        async def wait(delay):
            return None

        monkeypatch.setattr("shellbox.backends.daytona.machine.sleep", wait)

        class Backend(DaytonaMachineFactory):
            async def _create_once(self, spec, timeout, deadline, *, attempt):
                attempts.append(attempt)
                raise MachineOperationFailed("provider", failure=provider_failure)

        backend = object.__new__(Backend)
        backend.create_timeout = 600.0
        with pytest.raises(MachineOperationFailed):
            await DaytonaMachineFactory.create.__wrapped__(backend, SimpleNamespace(startup_timeout=None))
        assert len(attempts) == MAX_START_RETRIES + 1

    asyncio.run(scenario())


def test_daytona_creation_keeps_a_bounded_number_in_flight(monkeypatch):
    """Every root draws on one organization's create rate, so a root queues creates instead of bursting."""
    monkeypatch.setattr("shellbox.backends.daytona.machine._CREATE_SLOTS", threading.BoundedSemaphore(2))

    async def scenario():
        in_flight = 0
        peak = 0
        finished = 0

        class Client:
            async def create(self, params, timeout=None):
                nonlocal in_flight, peak, finished
                in_flight += 1
                peak = max(peak, in_flight)
                await asyncio.sleep(0.02)
                in_flight -= 1
                finished += 1
                return SimpleNamespace(id=f"sandbox-{finished}")

        params = CreateSandboxFromSnapshotParams(name="fixture", snapshot="fixture")
        sandboxes = await asyncio.gather(*(_create_sandbox(Client(), params, 60) for _ in range(6)))
        assert finished == 6
        assert sorted(sandbox.id for sandbox in sandboxes) == [f"sandbox-{index}" for index in range(1, 7)]
        assert peak <= MAX_CONCURRENT_CREATES, f"{peak} creates ran at once"

    asyncio.run(scenario())


def test_daytona_creation_reports_a_sandbox_removed_while_starting_as_unavailable():
    async def scenario():
        async def endpoint(request):
            if request.method == "POST":
                return web.json_response(sandbox_json("removed", "starting", "https://fixture.invalid/toolbox"))
            return web.json_response({"message": "Sandbox with ID or name removed not found"}, status=404)

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", endpoint)
        async with TestServer(app) as server:
            async with AsyncDaytona(
                DaytonaConfig(api_key="fixture", api_url=str(server.make_url("")).rstrip("/"))
            ) as client:
                params = CreateSandboxFromSnapshotParams(name="fixture", snapshot="fixture")
                with pytest.raises(MachineUnavailable):
                    await _create_sandbox(client, params, 60)

    asyncio.run(scenario())


GATEWAY_ERROR_PAGE = "<html><head><title>502 Bad Gateway</title></head><body>502 Bad Gateway</body></html>"


@pytest.mark.parametrize(
    "failure,expected",
    [("gateway-page-while-starting", ConnectionError), ("invalid-spec", DaytonaValidationError)],
)
def test_daytona_creation_reports_only_a_refused_request_as_the_provider_error(failure, expected):
    async def scenario():
        async def endpoint(request):
            if request.method == "POST" and failure == "invalid-spec":
                return web.json_response({"message": "Invalid snapshot"}, status=HTTPStatus.BAD_REQUEST)
            if request.method == "POST":
                return web.json_response(sandbox_json("starting", "starting", "https://fixture.invalid/toolbox"))
            return web.Response(text=GATEWAY_ERROR_PAGE, status=HTTPStatus.BAD_GATEWAY, content_type="text/html")

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", endpoint)
        async with TestServer(app) as server:
            async with AsyncDaytona(
                DaytonaConfig(api_key="fixture", api_url=str(server.make_url("")).rstrip("/"))
            ) as client:
                params = CreateSandboxFromSnapshotParams(name="fixture", snapshot="fixture")
                with pytest.raises(expected):
                    await _create_sandbox(client, params, 60)

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["gateway-then-created", "accepted-then-gateway"])
def test_daytona_creation_retries_a_gateway_error_and_finds_an_accepted_sandbox(no_retry_wait, failure):
    async def scenario():
        requests = []
        created = False

        async def endpoint(request):
            nonlocal created
            if request.path.startswith("/socket.io"):
                return web.Response(status=HTTPStatus.NOT_FOUND)
            requests.append(request.method)
            if request.method == "POST" and created:
                return web.json_response({"message": "name already exists"}, status=HTTPStatus.CONFLICT)
            if request.method == "POST" and requests.count("POST") == 1:
                # Daytona either never saw the request, or created the sandbox and its answer was lost.
                created = failure == "accepted-then-gateway"
                return web.Response(text=GATEWAY_ERROR_PAGE, status=HTTPStatus.BAD_GATEWAY, content_type="text/html")
            created = True
            return web.json_response(sandbox_json("created-once", "started", "https://fixture.invalid/toolbox"))

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", endpoint)
        async with TestServer(app) as server:
            async with AsyncDaytona(
                DaytonaConfig(api_key="fixture", api_url=str(server.make_url("")).rstrip("/"))
            ) as client:
                params = CreateSandboxFromSnapshotParams(name="fixture", snapshot="fixture")
                sandbox = await _create_sandbox(client, params, 60)
                assert sandbox.id == "created-once"
        assert requests.count("POST") == 2
        # Only the accepted sandbox is looked up by name after the second create's conflict.
        after_second_create = requests[[i for i, method in enumerate(requests) if method == "POST"][1] + 1 :]
        assert ("GET" in after_second_create) == (failure == "accepted-then-gateway")

    asyncio.run(scenario())


def test_daytona_creation_keeps_a_connection_that_cannot_succeed_permanent(no_retry_wait):
    class UntrustedCertificate:
        requests = 0

        async def create(self, params, timeout):
            self.requests += 1
            failure = DaytonaConnectionError("TLS connection failed")
            failure.__cause__ = SSLCertVerificationError("certificate verify failed")
            raise failure

    client = UntrustedCertificate()
    params = CreateSandboxFromSnapshotParams(name="fixture", snapshot="fixture")
    with pytest.raises(DaytonaConnectionError) as failure:
        asyncio.run(_create_sandbox(client, params, 60))
    assert not isinstance(failure.value, ConnectionError)
    assert client.requests == 1


def command_script(command: str) -> str:
    script = shlex.split(command)[2].partition("export PATH; ")[2]
    argv = shlex.split(script)
    if len(argv) == 2 and argv[0] == "/bin/sh" and argv[1].endswith("/command.sh"):
        return Path(argv[1]).read_text()
    return script


class LocalFiles:
    async def upload_file_stream(self, data: bytes, target: str) -> None:
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    async def download_file(self, source: str) -> bytes:
        return Path(source).read_bytes()


class LocalProcess:
    def __init__(self):
        self.processes = []

    async def exec(self, command: str, cwd: str | None = None, env: dict[str, str] | None = None, timeout=None):
        process = await asyncio.create_subprocess_shell(
            command,
            cwd=cwd,
            env={**os.environ, **(env or {})},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        self.processes.append(process)
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout=timeout)
        return SimpleNamespace(exit_code=process.returncode, result=stdout.decode(errors="replace"))

    async def close(self):
        for process in self.processes:
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            await process.wait()


class LocalSnapshots:
    def __init__(self):
        self.snapshots = {}

    async def get(self, name):
        if name not in self.snapshots:
            raise DaytonaNotFoundError("Snapshot does not exist", status_code=404)
        return self.snapshots[name]

    async def create(self, params):
        snapshot = SimpleNamespace(name=params.name, state=SnapshotState.ACTIVE, params=params)
        self.snapshots[params.name] = snapshot
        return snapshot


@pytest.mark.skipif(sys.platform != "linux", reason="Linux execve per-argument limit regression")
@pytest.mark.parametrize("shell", ["/bin/bash", "/bin/sh"])
def test_daytona_large_argument_preserves_process_contract(tmp_path: Path, shell: str) -> None:
    class RecordedFiles(LocalFiles):
        def __init__(self):
            self.staging = set()

        async def upload_file_stream(self, data: bytes, target: str) -> None:
            self.staging.add(Path(target).parent)
            await super().upload_file_stream(data, target)

    async def scenario():
        client = LocalDaytona()
        client.sandbox.fs = RecordedFiles()
        workdir = tmp_path / "work with spaces"
        workdir.mkdir()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(source=RegistryImage("fixture@sha256:" + "a" * 64), workdir=str(workdir))
        )
        body = '/bin/cat; printf "|%s|%s|%s|%s" "$VALUE" "$PWD" "$PATH" "$0"; printf "error" >&2; exit 23'
        # The reported setup fits one Linux argument; nested control quoting did not.
        padding = 130712 - len(body.encode()) - 2
        source = "#" + "x" * padding + "\n" + body
        try:
            result = await machine.run(
                Command(
                    (shell, "-c", source),
                    stdin=b"input\x00\xff",
                    env={"VALUE": "quoted '\" value", "PATH": "/nonexistent"},
                    timeout=10,
                )
            )
            assert result.exit_code == 23
            assert result.stdout == b"input\x00\xff" + f"|quoted '\" value|{workdir}|/nonexistent|{shell}".encode()
            assert result.stderr == b"error"
            assert not result.stdout_truncated and not result.stderr_truncated
            assert all(not path.exists() for path in client.sandbox.fs.staging)
        finally:
            await machine.close()

    asyncio.run(scenario())


class NetworkSettingsSandbox(SimpleNamespace):
    """A local sandbox that records provider network updates."""

    async def update_network_settings(self, **settings):
        self.network_updates.append(settings)


class LocalDaytona:
    def __init__(self):
        self.sandbox = NetworkSettingsSandbox(
            id="fixture",
            state=SandboxState.STARTED,
            runner_id=None,
            network_allow_list=None,
            fs=LocalFiles(),
            process=LocalProcess(),
            network_updates=[],
        )
        self.deleted = False
        self.waited_for_delete = False
        self.closed = False
        self.params = None
        self.timeout = None
        self.snapshot = LocalSnapshots()

    async def create(self, params, *, timeout):
        if isinstance(params, CreateSandboxFromSnapshotParams):
            await self.snapshot.get(params.snapshot)
        else:
            assert isinstance(params, CreateSandboxFromImageParams)
        self.params = params
        self.timeout = timeout
        self.sandbox.network_allow_list = params.network_allow_list
        return self.sandbox

    async def get(self, name):
        if self.params is None or self.params.name != name:
            raise DaytonaNotFoundError("Sandbox does not exist", status_code=404)
        return self.sandbox

    async def delete(self, sandbox, *, timeout: float | None = None, wait: bool = False):
        assert sandbox is self.sandbox
        await sandbox.process.close()
        self.deleted = True
        self.waited_for_delete = wait
        self.delete_timeout = timeout

    async def __aenter__(self):
        return self

    async def __aexit__(self, _exc_type, _exc, _traceback):
        self.closed = True


class FailedDeletion(LocalDaytona):
    def __init__(self, failure):
        super().__init__()
        self.failure = failure

    async def delete(self, sandbox, *, timeout: float | None = None, wait: bool = False):
        await sandbox.process.close()
        raise self.failure


@pytest.fixture
def lifecycle_client():
    client = LocalDaytona()

    async def prepared(command, **_kwargs):
        return offline_answer(command) or SimpleNamespace(exit_code=0, result="/work\n")

    client.sandbox.process.exec = prepared
    return client


@pytest.mark.parametrize("image_build", list(DaytonaImageBuild))
@pytest.mark.parametrize("auto_stop_interval", [None, 9])
def test_daytona_creation_sets_orphan_cleanup_and_caller_labels(lifecycle_client, image_build, auto_stop_interval):
    async def scenario():
        labels = {"owner": "agent-eval", "lane": "eval", "job": "swe-rebench"}
        options = {} if auto_stop_interval is None else {"auto_stop_interval": auto_stop_interval}
        factory = DaytonaMachineFactory(
            lambda: lifecycle_client, image_build=image_build, ttl_minutes=75, labels=labels, **options
        )
        labels["job"] = "another-job"
        machine = await factory.create(MachineSpec(source=RegistryImage("fixture:latest")))
        try:
            params = lifecycle_client.params
            assert params.auto_stop_interval == (30 if auto_stop_interval is None else 9)
            assert params.auto_delete_interval == 0
            assert params.ttl_minutes == 75
            assert params.labels == {"owner": "agent-eval", "lane": "eval", "job": "swe-rebench"}
        finally:
            await machine.close()
        assert lifecycle_client.deleted and lifecycle_client.closed

    asyncio.run(scenario())


def test_daytona_open_machine_renews_activity_after_provider_failure_and_stops_before_deletion(
    lifecycle_client, monkeypatch
):
    async def scenario():
        ticks = asyncio.Queue()
        events = []
        refreshing = asyncio.Event()

        async def wait(interval):
            tick = asyncio.get_running_loop().create_future()
            await ticks.put((interval, tick))
            await tick

        async def refresh_activity(**_kwargs):
            events.append("refresh")
            if events.count("refresh") == 1:
                raise DaytonaError("temporary gateway failure", status_code=502)
            if events.count("refresh") == 2:
                return
            refreshing.set()
            try:
                await asyncio.Future()
            finally:
                events.append("refresh stopped")

        delete = lifecycle_client.delete

        async def record_deletion(sandbox):
            events.append("delete")
            await delete(sandbox)

        lifecycle_client.sandbox.refresh_activity = refresh_activity
        lifecycle_client.delete = record_deletion
        monkeypatch.setattr("shellbox.backends.daytona.machine.sleep", wait)
        machine = await DaytonaMachineFactory(lambda: lifecycle_client, auto_stop_interval=9).create(
            MachineSpec(source=RegistryImage("fixture:latest"))
        )
        try:
            for _ in range(3):
                interval, tick = await ticks.get()
                assert interval == 180
                tick.set_result(None)
            await refreshing.wait()
        finally:
            await machine.close()
        assert events == ["refresh", "refresh", "refresh", "refresh stopped", "delete"]
        assert lifecycle_client.deleted and lifecycle_client.closed

    asyncio.run(scenario())


def test_daytona_failed_setup_cancels_activity_renewal(lifecycle_client, monkeypatch):
    async def scenario():
        sleeping = asyncio.Event()
        stopped = asyncio.Event()

        async def wait(_interval):
            sleeping.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        async def failed_setup(_command, **_kwargs):
            await sleeping.wait()
            raise DaytonaValidationError("setup failed", status_code=400)

        lifecycle_client.sandbox.process.exec = failed_setup
        monkeypatch.setattr("shellbox.backends.daytona.machine.sleep", wait)
        with pytest.raises(MachineOperationFailed) as failed:
            await DaytonaMachineFactory(lambda: lifecycle_client).create(
                MachineSpec(source=RegistryImage("fixture:latest"))
            )
        assert failed.value.failure is not None and failed.value.failure.provider_status_code == 400
        assert stopped.is_set()
        assert lifecycle_client.deleted and lifecycle_client.closed
        assert lifecycle_client.params.labels == {"owner": "shellbox"}

    asyncio.run(scenario())


@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
def test_daytona_failed_creation_deletes_an_accepted_sandbox(error_type):
    class AcceptedThenFailed(LocalDaytona):
        async def create(self, params, *, timeout):
            await super().create(params, timeout=timeout)
            raise error_type("SDK failed after acceptance")

    async def scenario():
        client = AcceptedThenFailed()
        factory = DaytonaMachineFactory(client_factory=lambda: client)
        with pytest.raises(error_type):
            await factory.create(MachineSpec(source=RegistryImage("fixture@sha256:" + "a" * 64), cpus=2))
        assert client.deleted
        assert client.closed

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "create_status,delete_status,has_fallback,expected_status",
    [
        pytest.param(502, None, True, None, id="transient-fallback"),
        pytest.param(502, None, False, 502, id="transient-only"),
        pytest.param(400, None, True, 400, id="permanent"),
        pytest.param(502, 403, True, 403, id="cleanup-failure"),
    ],
)
def test_daytona_transient_create_failure_falls_through_after_cleanup(
    no_retry_wait, create_status, delete_status, has_fallback, expected_status
):
    class FailedCreation(LocalDaytona):
        async def create(self, params, *, timeout):
            await super().create(params, timeout=timeout)
            raise DaytonaError(
                "Fixture create failure", status_code=create_status, headers={"content-type": "application/json"}
            )

        async def delete(self, sandbox, *, timeout: float | None = None, wait: bool = False):
            if delete_status is not None:
                raise DaytonaError("Fixture delete failure", status_code=delete_status)
            await super().delete(sandbox, timeout=timeout, wait=wait)

    class FallbackMachine(DockerMachine):
        async def close(self):
            pass

    class FallbackFactory(DockerMachineFactory):
        async def create(self, spec):
            assert client.deleted and client.closed
            return FallbackMachine("fallback", spec)

    async def scenario():
        daytona = DaytonaMachineFactory(lambda: client)
        factories = (daytona, FallbackFactory()) if has_fallback else (daytona,)
        async with ShellboxContext(factories) as context:
            spec = MachineSpec(RegistryImage("fixture:latest"))
            if expected_status is None:
                async with context.allocate_machine(spec) as machine:
                    assert isinstance(machine, FallbackMachine)
            else:
                with pytest.raises(MachineOperationFailed) as failed:
                    await context.create_machine(spec)
                failure = failed.value.failure
                assert failure is not None
                assert failure.provider_status_code == expected_status
                assert failure.retry_disposition is (
                    RetryDisposition.TRANSIENT if expected_status == 502 else RetryDisposition.PERMANENT
                )
            assert client.closed
            assert client.deleted == (delete_status is None)

    client = FailedCreation()
    asyncio.run(scenario())


class SlowStart:
    """A started sandbox whose first ``unanswered`` commands fail with ``error``; ``setsid`` names its result."""

    def __init__(self, error: DaytonaError, *, unanswered: float, setsid: int = 0):
        self.error = error
        self.unanswered = unanswered
        self.setsid = setsid
        self.requests = 0

    async def exec(self, command: str, **_kwargs):
        self.requests += 1
        await asyncio.sleep(0)
        if self.requests <= self.unanswered:
            raise self.error
        if "command -v setsid" in command:
            return SimpleNamespace(exit_code=self.setsid, result="" if self.setsid else "/usr/bin/setsid\n")
        return offline_answer(command) or SimpleNamespace(exit_code=0, result="/work\n")

    async def close(self):
        pass


@pytest.mark.parametrize("lost", ["timed-out", "connection-reset", "execution-timeout"])
def test_daytona_slow_starting_sandbox_answers_its_startup_checks(no_retry_wait, lost):
    error = {
        "timed-out": _sdk_error(TimeoutError()),
        "connection-reset": CONNECTION_RESET,
        # The toolbox's answer when a command outlasts its execution limit.
        "execution-timeout": DaytonaError("PROCESS_EXECUTION_TIMEOUT", status_code=HTTPStatus.REQUEST_TIMEOUT),
    }[lost]
    client = LocalDaytona()
    client.sandbox.process = SlowStart(error, unanswered=5)

    async def scenario():
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("fixture:latest"), workdir="")
        )
        try:
            assert machine.spec.workdir == "/work"
        finally:
            await machine.close()

    asyncio.run(scenario())
    # Five lost requests, the setsid and workdir checks, and the egress probe of an offline sandbox.
    assert client.sandbox.process.requests == 8


def test_daytona_unanswered_startup_checks_report_a_lost_connection_at_the_startup_deadline(no_retry_wait):
    client = LocalDaytona()
    client.sandbox.process = SlowStart(_sdk_error(TimeoutError()), unanswered=math.inf)
    factory = DaytonaMachineFactory(lambda: client, create_timeout=0.2)
    with pytest.raises(ConnectionError):
        asyncio.run(factory.create(MachineSpec(RegistryImage("fixture:latest"))))
    assert client.deleted and client.closed


def test_daytona_startup_check_that_answers_a_missing_setsid_fails_at_once(no_retry_wait):
    client = LocalDaytona()
    client.sandbox.process = SlowStart(_sdk_error(TimeoutError()), unanswered=1, setsid=1)
    with pytest.raises(UnsupportedMachineSpec):
        asyncio.run(DaytonaMachineFactory(lambda: client).create(MachineSpec(RegistryImage("fixture:latest"))))
    assert client.sandbox.process.requests == 2
    assert client.deleted and client.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("network", [NetworkPolicy.DENY, NetworkPolicy.ALLOW])
@pytest.mark.requires_host_setsid
async def test_daytona_allowlist_respects_guest_network_policy(tmp_path: Path, network: NetworkPolicy) -> None:
    client = LocalDaytona()
    policy = DaytonaNetworkPolicy(DaytonaNetworkMode.DOMAIN_ALLOW_LIST, "example.org")
    factory = DaytonaMachineFactory(lambda: client, network_policy=policy)
    spec = MachineSpec(
        source=RegistryImage("ubuntu:24.04"),
        workdir=str(tmp_path),
        network=network,
        capabilities=MachineCapability.NETWORK if network is NetworkPolicy.ALLOW else MachineCapability.NONE,
    )
    async with ShellboxContext((factory,)) as context, context.allocate_machine(spec):
        if network is NetworkPolicy.DENY:
            assert client.params.network_allow_list == daytona_machine.CUTOFF_ALLOW_LIST
            assert client.params.network_block_all is None
            assert client.params.domain_allow_list is None
        else:
            assert client.params.network_allow_list is None
            assert client.params.network_block_all is None
            assert client.params.domain_allow_list == "example.org"


@pytest.mark.asyncio
async def test_daytona_block_all_refuses_required_network() -> None:
    policy = DaytonaNetworkPolicy(DaytonaNetworkMode.BLOCK_ALL)
    factory = DaytonaMachineFactory(lambda: pytest.fail("No sandbox may be created"), network_policy=policy)
    spec = MachineSpec(
        source=RegistryImage("ubuntu:24.04"), network=NetworkPolicy.ALLOW, capabilities=MachineCapability.NETWORK
    )
    async with ShellboxContext((factory,)) as context:
        with pytest.raises(UnsupportedMachineSpec):
            context.check(spec)
    with pytest.raises(UnsupportedMachineSpec):
        await factory.create(spec)


class EgressProbes(LocalProcess):
    """A sandbox whose egress probe answers from ``answers`` in turn, repeating the last one."""

    def __init__(self, *answers: str, exit_code: int | None = 0):
        super().__init__()
        self.answers = list(answers)
        self.exit_code = exit_code
        self.probes = 0

    async def exec(self, command: str, **kwargs):
        if "/dev/tcp" not in command:
            return await super().exec(command, **kwargs)
        self.probes += 1
        return SimpleNamespace(exit_code=self.exit_code, result=self.answers[min(self.probes, len(self.answers)) - 1])


class StalledProbe(LocalProcess):
    """A sandbox whose egress probe never answers."""

    async def exec(self, command: str, **kwargs):
        if "/dev/tcp" in command:
            await asyncio.Event().wait()
        return await super().exec(command, **kwargs)


@pytest.mark.requires_host_setsid
def test_daytona_offline_machine_waits_for_its_network_policy_to_apply() -> None:
    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = EgressProbes("OPEN\n", "OPEN\n", "CLOSED\n")
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")
        )
        await machine.close()
        return client.sandbox.process.probes

    assert asyncio.run(scenario()) == 3


class PreparedEgressProbes(EgressProbes):
    """Egress probes with stubbed container startup checks so tests do not depend on host setsid."""

    async def exec(self, command: str, **kwargs):
        if "/dev/tcp" not in command:
            return SimpleNamespace(exit_code=0, result="/work\n")
        return await super().exec(command, **kwargs)


def test_daytona_retains_open_start_and_cutoff_with_audit_observations(monkeypatch) -> None:
    client = LocalDaytona()
    refreshed = 0

    async def refresh_runner(sandbox, *, request_timeout):
        nonlocal refreshed
        refreshed += 1
        sandbox.runner_id = "fixture-runner"

    monkeypatch.setattr(type(client.sandbox), "refresh_data", refresh_runner, raising=False)
    client.sandbox.process = PreparedEgressProbes("OPEN", "OPEN")

    async def scenario() -> None:
        factory = DaytonaMachineFactory(lambda: client, accept_observed_egress=True)
        with capture_network_observations("fixture-attempt") as observations:
            machine = await factory.create(MachineSpec(RegistryImage("ubuntu:24.04"), workdir=""))
            try:
                assert not client.deleted
                assert client.params.network_allow_list == daytona_machine.CUTOFF_ALLOW_LIST
                await machine.block_network()
                assert client.sandbox.process.probes == 2
                assert not client.deleted
            finally:
                await machine.close()
        assert [(row.requested, row.observed, row.runner_id, row.phase) for row in observations] == [
            (NetworkState.CLOSED, NetworkState.OPEN, "fixture-runner", "startup"),
            (NetworkState.CLOSED, NetworkState.OPEN, "fixture-runner", "after_setup"),
        ]

    asyncio.run(scenario())
    assert refreshed == 1


def test_daytona_observed_egress_refuses_credential_before_provider_request() -> None:
    def connect():
        pytest.fail("The provider must never receive this guest environment")

    factory = DaytonaMachineFactory(connect, accept_observed_egress=True)
    spec = MachineSpec(RegistryImage("ubuntu:24.04"), env={"AWS_SESSION_TOKEN": "fixture-token"})
    with pytest.raises(UnsupportedMachineSpec, match="secret-free guest environment"):
        asyncio.run(factory.create(spec))


def test_daytona_observed_egress_refuses_image_with_guest_credentials() -> None:
    client = LocalDaytona()

    class ImageWithCredential(PreparedEgressProbes):
        async def exec(self, command: str, **kwargs):
            if "secret_pattern" in command:
                return SimpleNamespace(exit_code=1, result="")
            return await super().exec(command, **kwargs)

    client.sandbox.process = ImageWithCredential("OPEN")
    factory = DaytonaMachineFactory(lambda: client, accept_observed_egress=True)
    with pytest.raises(MachineOperationFailed, match="guest credential check failed"):
        asyncio.run(factory.create(MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")))
    assert client.deleted
    assert client.sandbox.process.probes == 0


def test_daytona_reapplies_the_offline_policy_before_replacing_an_open_start(monkeypatch) -> None:
    monkeypatch.setattr(daytona_machine, "CUTOFF_POLL", 0.01)
    client = LocalDaytona()

    class PolicyAwareProbes(PreparedEgressProbes):
        async def exec(self, command: str, **kwargs):
            if "/dev/tcp" in command:
                assert not client.deleted
                blocked = client.sandbox.network_updates == [daytona_machine.OFFLINE_NETWORK]
                return SimpleNamespace(exit_code=0, result="CLOSED" if blocked else "OPEN")
            return await super().exec(command, **kwargs)

    async def scenario() -> None:
        client.sandbox.process = PolicyAwareProbes("OPEN")
        factory = DaytonaMachineFactory(lambda: client, image_build=DaytonaImageBuild.DECLARATIVE)
        machine = await factory.create(MachineSpec(RegistryImage("ubuntu:24.04"), workdir=""))
        try:
            assert machine.sandbox is client.sandbox
            assert not client.deleted
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("image_build", list(DaytonaImageBuild))
@pytest.mark.parametrize("last_answer", ["CLOSED", "OPEN"])
def test_daytona_replaces_only_persistently_open_starts(monkeypatch, image_build, last_answer) -> None:
    monkeypatch.setattr(daytona_machine, "CUTOFF_TIMEOUT", 0.0)
    clients: list[LocalDaytona] = []
    first_delete_started = asyncio.Event()
    release_first_delete = asyncio.Event()

    class GatedFirstDelete(LocalDaytona):
        async def delete(self, sandbox, *, timeout: float | None = None, wait: bool = False):
            if wait:
                first_delete_started.set()
                await release_first_delete.wait()
            await super().delete(sandbox, timeout=timeout, wait=wait)

    def new_client():
        if clients:
            assert clients[-1].deleted and clients[-1].waited_for_delete and clients[-1].closed
        client = GatedFirstDelete() if not clients else LocalDaytona()
        client.sandbox.runner_id = f"runner-{len(clients)}"
        client.sandbox.process = PreparedEgressProbes(("OPEN", "OPEN", last_answer)[len(clients)])
        clients.append(client)
        return client

    async def scenario():
        factory = DaytonaMachineFactory(new_client, image_build=image_build)
        spec = MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")
        task = asyncio.create_task(factory.create(spec))
        await first_delete_started.wait()
        # No replacement sandbox may start while the open sandbox's deletion is still pending.
        await asyncio.sleep(0)
        assert len(clients) == 1
        release_first_delete.set()
        if last_answer == "OPEN":
            with pytest.raises(MachineOperationFailed, match="OPEN") as exc_info:
                await task
            assert type(exc_info.value) is MachineOperationFailed
        else:
            machine = await task
            try:
                assert machine.sandbox is clients[2].sandbox
                assert not clients[2].deleted
            finally:
                await machine.close()

    asyncio.run(scenario())
    assert len(clients) == 3
    assert len({client.params.name for client in clients}) == 3
    assert all(client.deleted and client.closed for client in clients)
    assert clients[0].waited_for_delete and clients[1].waited_for_delete
    # The final exhausted attempt does not block waiting for destruction since no replacement follows.
    assert not clients[2].waited_for_delete
    assert all(client.params.network_allow_list == daytona_machine.CUTOFF_ALLOW_LIST for client in clients)
    if image_build is DaytonaImageBuild.DECLARATIVE:
        assert clients[0].params.image == "ubuntu:24.04"
        retry_dockerfiles = []
        for client in clients[1:]:
            assert isinstance(client.params.image, Image)
            dockerfile = client.params.image.dockerfile()
            assert "FROM ubuntu:24.04\n" in dockerfile
            retry_dockerfiles.append(dockerfile)
        assert len(set(retry_dockerfiles)) == 2


def _patch_loop_clock(monkeypatch, loop: asyncio.AbstractEventLoop):
    """Advance ``loop.time()`` on demand without wall-clock sleeps."""
    real_time = loop.time
    offset = 0.0
    monkeypatch.setattr(loop, "time", lambda: real_time() + offset)

    def advance(seconds: float) -> None:
        nonlocal offset
        offset += seconds

    return advance


def test_daytona_declarative_dockerfile_retry_busts_cache_and_keeps_context(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(daytona_machine, "CUTOFF_TIMEOUT", 0.0)
    (tmp_path / "helper.txt").write_text("payload")
    dockerfile_path = tmp_path / "Dockerfile"
    # Intentionally omit the trailing newline so retry cache-busting must start on a new line.
    dockerfile_path.write_text("FROM ubuntu:24.04\nCOPY helper.txt /helper.txt")
    clients: list[LocalDaytona] = []
    uploads: list[list[tuple[str, str]]] = []

    class FakeObjectStorage:
        def __init__(self, *_args, **_kwargs):
            pass

        async def upload(self, source_path: str, _org_id: str, archive_path: str) -> str:
            uploads[-1].append((archive_path, Path(source_path).read_text()))
            return f"hash-{archive_path}"

    class FakeObjectStorageApi:
        async def get_push_access(self):
            return SimpleNamespace(
                storage_url="https://example.invalid",
                access_key="k",
                secret="s",
                session_token="t",
                bucket="b",
                organization_id="org",
            )

    monkeypatch.setattr(daytona_async_snapshot, "AsyncObjectStorage", FakeObjectStorage)

    def new_client():
        client = LocalDaytona()
        client.sandbox.runner_id = f"runner-{len(clients)}"
        client.sandbox.process = PreparedEgressProbes(("OPEN", "CLOSED")[len(clients)])
        clients.append(client)
        return client

    async def scenario():
        factory = DaytonaMachineFactory(new_client, image_build=DaytonaImageBuild.DECLARATIVE)
        spec = MachineSpec(DockerfileSource(context=tmp_path, dockerfile=dockerfile_path), workdir="")
        machine = await factory.create(spec)
        await machine.close()
        for client in clients:
            uploads.append([])
            await daytona_async_snapshot.AsyncSnapshotService.process_image_context(
                FakeObjectStorageApi(), client.params.image
            )

    asyncio.run(scenario())
    assert len(clients) == 2
    first_image = clients[0].params.image
    second_image = clients[1].params.image
    assert isinstance(first_image, Image) and isinstance(second_image, Image)
    assert second_image.dockerfile() != first_image.dockerfile()
    assert second_image.dockerfile().startswith("FROM ubuntu:24.04\nCOPY helper.txt /helper.txt\n")
    assert uploads[0] == uploads[1] == [("helper.txt", "payload")]


def test_daytona_open_egress_does_not_retry_after_startup_deadline(monkeypatch) -> None:
    monkeypatch.setattr(daytona_machine, "CUTOFF_TIMEOUT", 0.0)
    clients: list[LocalDaytona] = []

    async def scenario():
        advance = _patch_loop_clock(monkeypatch, asyncio.get_running_loop())

        class LateDelete(LocalDaytona):
            async def delete(self, sandbox, *, timeout: float | None = None, wait: bool = False):
                advance(120.0)
                await super().delete(sandbox, timeout=timeout, wait=wait)

        def new_client():
            client = LateDelete()
            client.sandbox.process = PreparedEgressProbes("OPEN")
            clients.append(client)
            return client

        factory = DaytonaMachineFactory(new_client, create_timeout=60.0)
        with pytest.raises(MachineOperationFailed, match="OPEN"):
            await factory.create(MachineSpec(RegistryImage("ubuntu:24.04"), workdir=""))

    asyncio.run(scenario())
    assert len(clients) == 1
    assert clients[0].deleted and clients[0].waited_for_delete and clients[0].closed


def test_daytona_deadline_during_cutoff_poll_preserves_completed_open_probe(monkeypatch) -> None:
    monkeypatch.setattr(daytona_machine, "CUTOFF_TIMEOUT", 60.0)
    monkeypatch.setattr(daytona_machine, "CUTOFF_POLL", 10.0)
    client = LocalDaytona()
    client.sandbox.process = PreparedEgressProbes("OPEN")
    factory = DaytonaMachineFactory(lambda: client, create_timeout=0.05)
    with pytest.raises(MachineOperationFailed, match="OPEN"):
        asyncio.run(factory.create(MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")))
    assert client.deleted and client.closed


def test_daytona_wait_for_destruction_timeout_reports_sandbox(monkeypatch) -> None:
    monkeypatch.setattr(daytona_machine, "CUTOFF_TIMEOUT", 0.0)
    monkeypatch.setattr(daytona_machine, "INTERRUPT_TIMEOUT", 0.05)

    async def scenario():
        advance = _patch_loop_clock(monkeypatch, asyncio.get_running_loop())

        class ExhaustBudgetOnProbe(PreparedEgressProbes):
            async def exec(self, command: str, **kwargs):
                result = await super().exec(command, **kwargs)
                if "/dev/tcp" in command:
                    # Leave 10 ms on the startup deadline so wait_for_destruction falls back to INTERRUPT_TIMEOUT.
                    advance(59.99)
                return result

        class HungDeletion(LocalDaytona):
            async def delete(self, sandbox, *, timeout: float | None = None, wait: bool = False):
                await asyncio.Event().wait()

        client = HungDeletion()
        client.sandbox.process = ExhaustBudgetOnProbe("OPEN")
        factory = DaytonaMachineFactory(lambda: client, create_timeout=60.0)
        with pytest.raises(MachineOperationFailed) as failed:
            await factory.create(MachineSpec(RegistryImage("ubuntu:24.04"), workdir=""))
        assert client.params is not None and client.params.name in str(failed.value)
        assert client.closed

    asyncio.run(scenario())


@pytest.mark.parametrize(("answer", "exit_code"), [("NO_PROBE", 0), ("OPEN", None), ("OPEN", 1)])
def test_daytona_inconclusive_probe_fails_without_replacement(monkeypatch, answer, exit_code) -> None:
    monkeypatch.setattr(daytona_machine, "CUTOFF_TIMEOUT", 0.0)
    client = LocalDaytona()
    client.sandbox.process = PreparedEgressProbes(answer, exit_code=exit_code)
    factory = DaytonaMachineFactory(lambda: client)
    with pytest.raises(MachineOperationFailed, match=answer):
        asyncio.run(factory.create(MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")))
    assert client.sandbox.process.probes == 1
    assert client.deleted and not client.waited_for_delete and client.closed


def test_daytona_hung_runner_lookup_still_deletes_and_replaces_open_sandbox(monkeypatch) -> None:
    monkeypatch.setattr(daytona_machine, "CUTOFF_TIMEOUT", 0.0)
    monkeypatch.setattr(daytona_machine, "INTERRUPT_TIMEOUT", 0.05)
    clients: list[LocalDaytona] = []

    class SlowLookupOnce(LocalDaytona):
        def __init__(self) -> None:
            super().__init__()
            self._hung_once = False

        async def get(self, name):
            if not self._hung_once:
                self._hung_once = True
                await asyncio.Event().wait()
            return await super().get(name)

    def new_client():
        client = SlowLookupOnce() if not clients else LocalDaytona()
        client.sandbox.process = PreparedEgressProbes(("OPEN", "CLOSED")[len(clients)])
        clients.append(client)
        return client

    async def scenario():
        machine = await DaytonaMachineFactory(new_client).create(MachineSpec(RegistryImage("ubuntu:24.04"), workdir=""))
        await machine.close()

    asyncio.run(scenario())
    assert len(clients) == 2
    assert clients[0].deleted and clients[0].waited_for_delete and clients[0].closed


def test_daytona_failed_deletion_stops_open_egress_replacement(monkeypatch) -> None:
    monkeypatch.setattr(daytona_machine, "CUTOFF_TIMEOUT", 0.0)
    client = FailedDeletion(DaytonaError("Deletion refused", status_code=403))
    client.sandbox.process = PreparedEgressProbes("OPEN")
    factory = DaytonaMachineFactory(lambda: client)
    with pytest.raises(MachineOperationFailed) as failed:
        asyncio.run(factory.create(MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")))
    assert failed.value.failure.provider_status_code == 403
    assert client.sandbox.process.probes == 1
    assert client.closed


@pytest.mark.requires_host_setsid
def test_daytona_offline_probe_without_an_exit_status_is_deleted_before_use(monkeypatch) -> None:
    monkeypatch.setattr(daytona_machine, "CUTOFF_TIMEOUT", 0.0)
    client = LocalDaytona()
    client.sandbox.process = EgressProbes("CLOSED\n", exit_code=None)
    with pytest.raises(MachineOperationFailed, match="CLOSED"):
        asyncio.run(DaytonaMachineFactory(lambda: client).create(MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")))
    assert client.deleted and client.closed


@pytest.mark.requires_host_setsid
def test_daytona_stalled_offline_probe_ends_at_the_startup_deadline() -> None:
    client = LocalDaytona()
    client.sandbox.process = StalledProbe()
    with pytest.raises(ConnectionError, match="startup deadline"):
        asyncio.run(
            DaytonaMachineFactory(lambda: client).create(
                MachineSpec(RegistryImage("ubuntu:24.04"), workdir="", startup_timeout=1)
            )
        )
    assert client.deleted and client.closed


@pytest.mark.requires_host_setsid
def test_daytona_offline_probe_detects_a_reachable_address(monkeypatch) -> None:
    monkeypatch.setattr(daytona_machine, "CUTOFF_TIMEOUT", 0.0)

    async def scenario():
        server = await asyncio.start_server(lambda _reader, writer: writer.close(), "127.0.0.1", 0)
        monkeypatch.setattr(
            daytona_machine, "EGRESS_PROBE_TARGETS", (("127.0.0.1", server.sockets[0].getsockname()[1]),)
        )
        offline, client = LocalDaytona(), LocalDaytona()
        try:
            with pytest.raises(MachineOperationFailed, match="OPEN"):
                await DaytonaMachineFactory(lambda: offline).create(
                    MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")
                )
            online = await DaytonaMachineFactory(lambda: client).create(
                MachineSpec(RegistryImage("ubuntu:24.04"), workdir="", network=NetworkPolicy.ALLOW)
            )
            await online.close()
        finally:
            server.close()
        assert client.params.network_block_all is False

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_block_all_policy_creates_online_specs_offline() -> None:
    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = EgressProbes("CLOSED\n")
        factory = DaytonaMachineFactory(
            lambda: client, network_policy=DaytonaNetworkPolicy(DaytonaNetworkMode.BLOCK_ALL)
        )
        machine = await factory.create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir="", network=NetworkPolicy.ALLOW)
        )
        await machine.close()
        return client.params.network_allow_list, client.sandbox.process.probes

    assert asyncio.run(scenario()) == (daytona_machine.CUTOFF_ALLOW_LIST, 1)


@pytest.mark.requires_host_setsid
def test_daytona_command_runs_detached_and_its_exit_code_is_polled(tmp_path: Path) -> None:
    """No request is held for the episode: the launch returns and the exit code comes from the completion file."""

    async def scenario() -> None:
        client = LocalDaytona()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(source=RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        try:
            result = await machine.run(Command(("/bin/sh", "-c", "printf detached; exit 3")))
        finally:
            await machine.close()
        assert result.exit_code == 3
        assert result.stdout == b"detached"

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_launch_acknowledges_after_detaching(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(daytona_machine, "START_COMMAND", f"sleep 0.2; {daytona_machine.START_COMMAND}")

    class InspectLaunch(LocalProcess):
        async def exec(self, command, cwd=None, env=None, timeout=None):
            response = await super().exec(command, cwd=cwd, env=env, timeout=timeout)
            if daytona_machine.LAUNCHED_MARKER not in (response.result or "").splitlines():
                return response
            script = re.search(r"/tmp/\.shellbox-[0-9a-f]+/command\.sh", command)
            assert script is not None
            state = Path(script[0]).parent
            assert (state / "pid").exists() or (state / "completed").exists()
            return response

    async def scenario() -> None:
        client = LocalDaytona()
        client.sandbox.process = InspectLaunch()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(source=RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        try:
            result = await machine.run(Command(("sh", "-c", "sleep 0.1; printf done")))
        finally:
            await machine.close()
        assert result.exit_code == 0
        assert result.stdout == b"done"

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_short_command_finishes_without_waiting_for_an_exit_poll(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(daytona_machine, "COMMAND_POLL_SECONDS", 30)

    async def scenario() -> None:
        client = LocalDaytona()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(source=RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        try:
            command = Command(("/bin/sh", "-c", "sleep 1; printf done; exit 3"))
            result = await asyncio.wait_for(machine.run(command), timeout=8)
        finally:
            await machine.close()
        assert (result.exit_code, result.stdout, result.reason) == (3, b"done", ExitReason.EXITED)

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_reattach_names_the_status_and_request_age(tmp_path: Path, caplog) -> None:
    """The reattach line carries the provider status and the request's age, which the old line hid."""

    class ClosedOnce(LocalProcess):
        def __init__(self) -> None:
            super().__init__()
            self.closed = False

        async def exec(self, command: str, cwd=None, env=None, timeout=None):
            if not self.closed and "command.sh" in command:
                self.closed = True
                raise DaytonaError("Failed to execute command: <html>504</html>", status_code=504)
            return await super().exec(command, cwd=cwd, env=env, timeout=timeout)

    async def scenario() -> int:
        client = LocalDaytona()
        client.sandbox.process = ClosedOnce()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(source=RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        try:
            result = await machine.run(Command(("/bin/sh", "-c", "exit 7")))
        finally:
            await machine.close()
        return result.exit_code

    with caplog.at_level("WARNING"):
        assert asyncio.run(scenario()) == 7
    reattach = [
        record.getMessage() for record in caplog.records if "Reattaching to a Daytona command" in record.getMessage()
    ]
    assert reattach, "the reattach was not logged"
    assert "status=504" in reattach[0]
    assert "age=" in reattach[0]


@pytest.mark.requires_host_setsid
def test_daytona_binary_command_and_files(tmp_path: Path) -> None:
    async def scenario() -> None:
        client = LocalDaytona()
        workdir = tmp_path / "work"
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(
                source=RegistryImage("ubuntu:24.04"),
                workdir=str(workdir),
                cpus=2,
                memory_mb=1500,
                storage_mb=1025,
                env={"TASK_VALUE": "daytona"},
                startup_timeout=900,
            )
        )
        assert client.params.ttl_minutes == 360
        resources = (await client.snapshot.get(client.params.snapshot)).params.resources
        assert (resources.cpu, resources.memory, resources.disk) == (2, 2, 2)
        assert client.params.os_user == "root"
        assert client.timeout == 900
        try:
            environment = await machine.run(Command(("sh", "-c", 'printf "%s" "$TASK_VALUE"'), user="0"))
            assert environment.stdout == b"daytona"
            result = await machine.run(
                Command(
                    ("/bin/sh", "-c", "cat; printf '\\000\\377' >&2"),
                    stdin=b"abc\x00\xff",
                    output_limit_bytes=4,
                )
            )
            assert result.exit_code == 0
            assert result.stdout == b"abc\x00"
            assert result.stdout_truncated
            assert result.stderr == b"\x00\xff"

            source = tmp_path / "input.bin"
            source.write_bytes(b"\x00\xffpayload")
            await machine.upload(source, str(workdir / "data.bin"))
            downloaded = tmp_path / "downloaded.bin"
            await machine.download(str(workdir / "data.bin"), downloaded)
            assert downloaded.read_bytes() == source.read_bytes()
        finally:
            await machine.close()
        assert client.deleted
        assert client.closed

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
@pytest.mark.parametrize("inherit_image_workdir", [False, True])
def test_daytona_recreated_workdir_reopens_path_for_next_command(tmp_path: Path, inherit_image_workdir: bool) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()
    original_inode = workdir.stat().st_ino

    class StaleWorkdirProcess(LocalProcess):
        def __init__(self):
            super().__init__()
            self.workdir_replaced = False

        async def exec(self, command, cwd=None, env=None, timeout=None):
            if cwd is None:
                if self.workdir_replaced:
                    raise OSError("Provider process retained the deleted working directory")
                cwd = str(workdir)
            result = await super().exec(command, cwd=cwd, env=env, timeout=timeout)
            self.workdir_replaced = workdir.stat().st_ino != original_inode
            return result

    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = StaleWorkdirProcess()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir="" if inherit_image_workdir else str(workdir))
        )
        try:
            replaced = await machine.run(Command(("sh", "-c", 'rm -rf "$PWD" && mkdir -p "$PWD" && printf recreated')))
            assert (replaced.exit_code, replaced.stdout) == (0, b"recreated")
            following = await machine.run(Command((sys.executable, "-c", "import os; print(os.getcwd())")))
            assert (following.exit_code, following.stdout) == (0, f"{workdir}\n".encode())
            assert workdir.stat().st_ino != original_inode
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_output_count_ignores_provider_diagnostics(tmp_path: Path) -> None:
    class NoisyCountProcess(LocalProcess):
        async def exec(self, command, **kwargs):
            result = await super().exec(command, **kwargs)
            result.result = "shell-init: getcwd failed\n" + result.result
            return result

    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = NoisyCountProcess()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        try:
            result = await machine.run(Command(("printf", "output"), output_limit_bytes=3))
            assert (result.exit_code, result.stdout, result.stdout_truncated) == (0, b"out", True)
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_output_removed_by_the_guest_is_reported_as_lost(tmp_path: Path) -> None:
    class ClearedTmpProcess(LocalProcess):
        armed = False

        async def exec(self, command, **kwargs):
            if "wc -c" in command and self.armed:
                # Stands in for a guest process (e.g. systemd starting) that clears /tmp once.
                prefix = re.search(r"/tmp/\.shellbox-[0-9a-f]+", command)
                assert prefix is not None
                shutil.rmtree(prefix.group(0), ignore_errors=True)
                self.armed = False
            return await super().exec(command, **kwargs)

    async def scenario():
        client = LocalDaytona()
        process = ClearedTmpProcess()
        client.sandbox.process = process
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        process.armed = True
        try:
            with pytest.raises(CommandOutputLost):
                await machine.run(Command(("printf", "output")))
            following = await machine.run(Command(("printf", "ready")))
            assert (following.exit_code, following.stdout) == (0, b"ready")
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.skipif(shutil.which("setsid") is None, reason="Daytona command execution needs setsid")
@pytest.mark.parametrize("collection_timeout, succeeds", [(0.01, False), (1.0, True)])
def test_daytona_output_collection_uses_its_own_deadline(collection_timeout: float, succeeds: bool):
    class SlowFiles(LocalFiles):
        async def download_file(self, source: str) -> bytes:
            await asyncio.sleep(0.1)
            return await super().download_file(source)

    async def scenario():
        client = LocalDaytona()
        client.sandbox.fs = SlowFiles()
        machine = await DaytonaMachineFactory(lambda: client, output_collection_timeout=collection_timeout).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")
        )
        try:
            command = Command(("sh", "-c", "printf out; printf err >&2"))
            if succeeds:
                result = await machine.run(command)
                assert (result.stdout, result.stderr) == (b"out", b"err")
            else:
                with pytest.raises(DaytonaOutputUnavailable) as caught:
                    await machine.run(command)
                # Callers retry a lost provider connection.
                assert isinstance(caught.value, ConnectionError)
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("oversized", [False, True])
def test_daytona_output_capture_preserves_provider_startup_failure(tmp_path: Path, oversized: bool) -> None:
    diagnostic = "Provider rejected the command before opening its output files"
    if oversized:
        diagnostic += "x" * (2 * PROVIDER_DIAGNOSTIC_CHAR_LIMIT)

    class RejectedCommandProcess(LocalProcess):
        async def exec(self, command, cwd=None, env=None, timeout=None):
            if env is not None:
                return SimpleNamespace(exit_code=126, result=diagnostic)
            return await super().exec(command, cwd=cwd, env=env, timeout=timeout)

    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = RejectedCommandProcess()
        machine = DaytonaMachine(
            client.sandbox, MachineSpec(RegistryImage("ubuntu:24.04"), workdir=str(tmp_path)), AsyncExitStack()
        )
        try:
            with pytest.raises(RuntimeError, match="Failed to measure command output") as caught:
                await machine.run(Command(("printf", "not executed")))
            note = next(note for note in caught.value.__notes__ if note.startswith("Daytona exec response: "))
            response = json.loads(note.removeprefix("Daytona exec response: "))
            assert response["exit_code"] == 126
            assert response["diagnostic"].startswith("Provider rejected the command")
            assert len(response["diagnostic"]) <= PROVIDER_DIAGNOSTIC_CHAR_LIMIT
            assert response["diagnostic_truncated"] is oversized
            if not oversized:
                assert response["diagnostic"] == diagnostic
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.skipif(shutil.which("setsid") is None, reason="The command boundary needs a host setsid executable")
@pytest.mark.parametrize("interruption", ["timeout", "cancel", "cancel_twice", "cancel_during_timeout_stop"])
def test_daytona_command_interruption_stops_descendants_and_preserves_next_command(tmp_path, interruption):
    async def scenario():
        polling = asyncio.Event()
        stopping, release_stop = asyncio.Event(), asyncio.Event()

        class HeldControl(LocalProcess):
            def __init__(self):
                super().__init__()
                self.cancellations = []
                self.hold_poll = False

            async def exec(self, command, **kwargs):
                try:
                    if self.hold_poll and "MISSING_PIDFILE" in command:
                        self.hold_poll = False
                        polling.set()
                        await asyncio.Future()
                    if "stop-command" in command and interruption in {"cancel_twice", "cancel_during_timeout_stop"}:
                        stopping.set()
                        await release_stop.wait()
                    return await super().exec(command, **kwargs)
                except asyncio.CancelledError as cancellation:
                    self.cancellations.append(cancellation)
                    raise

        client = LocalDaytona()
        client.sandbox.process = process = HeldControl()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(source=RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        child = None
        try:
            await machine.run(Command(("sh", "-c", "echo 12 > answer")))
            process.hold_poll = True
            pending = asyncio.create_task(
                machine.run(
                    Command(
                        ("sh", "-c", "sleep 3600 & echo $! > child.pid; wait"),
                        timeout=0.5 if interruption in {"timeout", "cancel_during_timeout_stop"} else None,
                    )
                )
            )
            async with asyncio.timeout(5):
                await polling.wait()
                while not (tmp_path / "child.pid").exists() or not (tmp_path / "child.pid").read_text().strip():
                    # Wait for the real child to publish its PID before cancelling its parent.
                    await asyncio.sleep(0)
            child = int((tmp_path / "child.pid").read_text())
            if interruption == "timeout":
                result = await pending
                assert result.reason is ExitReason.TIMED_OUT
            else:
                if interruption == "cancel_during_timeout_stop":
                    await asyncio.wait_for(stopping.wait(), timeout=5)
                pending.cancel("agent deadline")
                if interruption == "cancel_twice":
                    await asyncio.wait_for(stopping.wait(), timeout=5)
                    pending.cancel("second cancellation")
                release_stop.set()
                with pytest.raises(asyncio.CancelledError) as caught:
                    await pending
                assert caught.value.args == ("agent deadline",)
                assert caught.value is process.cancellations[-1]
            stopped = await machine.run(
                Command(
                    (
                        "sh",
                        "-c",
                        'if [ -f "/proc/$1/stat" ]; then read -r pid comm state rest < "/proc/$1/stat"; '
                        'test "$state" = Z; fi',
                        "child-state",
                        str(child),
                    )
                )
            )
            assert stopped.exit_code == 0
            graded = await machine.run(Command(("sh", "-c", 'test "$(cat answer)" = 12 && printf 1.0')))
            assert (graded.exit_code, graded.stdout) == (0, b"1.0")
            assert not client.deleted and not client.closed
        finally:
            release_stop.set()
            await machine.close()
            if child is not None:
                try:
                    os.kill(child, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        assert client.deleted and client.closed

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_unanswered_command_cleanup_reports_a_lost_machine(tmp_path, monkeypatch):
    monkeypatch.setattr("shellbox.backends.daytona.machine.INTERRUPT_TIMEOUT", 0.2)

    class HungCleanup(LocalProcess):
        armed = False

        async def exec(self, command, **kwargs):
            if self.armed and "rm -rf /tmp/.shellbox-" in command:
                await asyncio.Future()
            return await super().exec(command, **kwargs)

    async def scenario():
        client = LocalDaytona()
        process = HungCleanup()
        client.sandbox.process = process
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        process.armed = True
        with pytest.raises(MachineTerminated):
            await machine.run(Command(("true",)))
        assert client.closed

    asyncio.run(scenario())


@pytest.mark.parametrize("interrupt_failure", ["exit", "timeout", "files"])
@pytest.mark.parametrize("interruption", ["timeout", "cancel"])
@pytest.mark.requires_host_setsid
def test_daytona_failed_interruption_cleanup_closes_machine(tmp_path, interrupt_failure, interruption):
    entered = asyncio.Event()

    class FailedStop(LocalProcess):
        async def exec(self, command, **kwargs):
            if "candidate-block" in command_script(command):
                entered.set()
                await asyncio.Future()
            if "stop-command" in command:
                if interrupt_failure == "timeout":
                    raise TimeoutError("Provider interruption timed out")
                if interrupt_failure == "files":
                    return SimpleNamespace(exit_code=0, result="")
                return SimpleNamespace(exit_code=1, result="Cannot stop the process group")
            if interrupt_failure == "files" and entered.is_set() and "rm -rf /tmp/.shellbox-" in command:
                return SimpleNamespace(exit_code=1, result="Cannot remove command files")
            return await super().exec(command, **kwargs)

    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = FailedStop()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(source=RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        pending = asyncio.create_task(
            machine.run(Command(("candidate-block",), timeout=0.5 if interruption == "timeout" else None))
        )
        await asyncio.wait_for(entered.wait(), timeout=5)
        if interruption == "cancel":
            pending.cancel("agent deadline")
            with pytest.raises(asyncio.CancelledError) as failure:
                await pending
            assert failure.value.args == ("agent deadline",)
        else:
            # The failed cleanup closes the machine, which callers retry as lost infrastructure.
            with pytest.raises(MachineTerminated) as failure:
                await pending
            assert isinstance(failure.value.__cause__, TimeoutError if interrupt_failure == "timeout" else RuntimeError)
        assert client.deleted and client.closed
        # Grading after the agent stops still uses the machine; callers retry its loss as infrastructure.
        with pytest.raises(MachineTerminated, match="was closed after"):
            await machine.run(Command(("true",)))

    asyncio.run(scenario())


def test_daytona_machine_its_owner_closed_rejects_commands_as_misuse(tmp_path):
    async def scenario():
        client = LocalDaytona()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(source=RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        await machine.close()
        with pytest.raises(RuntimeError, match="Machine is closed") as failure:
            await machine.run(Command(("true",)))
        assert not isinstance(failure.value, MachineTerminated)

    asyncio.run(scenario())


@pytest.mark.parametrize("interruption", ["timeout", "cancel"])
@pytest.mark.requires_host_setsid
def test_daytona_user_probe_interruption_preserves_the_machine(tmp_path, interruption):
    entered = asyncio.Event()

    class BlockedProbe(LocalProcess):
        async def exec(self, command, **kwargs):
            if "su --help" in command:
                entered.set()
                await asyncio.Future()
            return await super().exec(command, **kwargs)

    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = BlockedProbe()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        try:
            pending = asyncio.create_task(
                machine.run(
                    Command(
                        ("printf", "not-started"),
                        user="nobody",
                        timeout=0.05 if interruption == "timeout" else None,
                    )
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=5)
            if interruption == "cancel":
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
            else:
                result = await asyncio.wait_for(pending, timeout=0.5)
                assert result.reason is ExitReason.TIMED_OUT
            following = await machine.run(Command(("printf", "ready")))
            assert (following.exit_code, following.stdout) == (0, b"ready")
            assert not client.closed and not client.deleted
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_cancellation_during_upload_removes_staged_command_and_preserves_machine(tmp_path):
    async def scenario():
        uploading = asyncio.Event()

        class BlockedUpload(LocalFiles):
            staged: Path | None = None

            async def upload_file_stream(self, data: bytes, target: str) -> None:
                await super().upload_file_stream(data, target)
                if self.staged is None:
                    self.staged = Path(target).parent
                    uploading.set()
                    await asyncio.Future()

        client = LocalDaytona()
        files = BlockedUpload()
        client.sandbox.fs = files
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        try:
            pending = asyncio.create_task(machine.run(Command(("sh", "-c", "touch cancelled-command"))))
            await asyncio.wait_for(uploading.wait(), timeout=5)
            assert files.staged is not None and (files.staged / "command.sh").is_file()
            pending.cancel("agent deadline")
            with pytest.raises(asyncio.CancelledError) as caught:
                await pending
            assert caught.value.args == ("agent deadline",)
            assert not files.staged.exists()
            graded = await machine.run(Command(("sh", "-c", "test ! -e cancelled-command && printf 1.0")))
            assert (graded.exit_code, graded.stdout) == (0, b"1.0")
            assert not client.closed and not client.deleted
        finally:
            await machine.close()
            if files.staged is not None and files.staged.exists():
                shutil.rmtree(files.staged)

    asyncio.run(scenario())


@pytest.mark.parametrize("command_timeout", [None, 30])
@pytest.mark.requires_host_setsid
def test_daytona_provider_timeout_remains_an_infrastructure_error(tmp_path, command_timeout):
    provider_error = TimeoutError("Provider request timed out")

    class FailedRequest(LocalProcess):
        async def exec(self, command, **kwargs):
            if "candidate-request" in command_script(command):
                raise provider_error
            return await super().exec(command, **kwargs)

    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = FailedRequest()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        try:
            with pytest.raises(TimeoutError) as caught:
                await machine.run(Command(("candidate-request",), timeout=command_timeout))
            assert caught.value is provider_error
        finally:
            await machine.close()
        assert client.closed and client.deleted

    asyncio.run(scenario())


CONNECTION_RESET = DaytonaConnectionError("Failed to execute command: [Errno 104] Connection reset by peer")
BAD_GATEWAY = DaytonaError("Failed to execute command: 502 Bad Gateway", status_code=502)


class LostConnection(LocalProcess):
    """Fail each request whose script contains ``marker`` in transit, at most ``losses`` times."""

    def __init__(self, marker: str, *, losses: int, runs_first: bool, error: DaytonaError = CONNECTION_RESET):
        super().__init__()
        self.marker = marker
        self.losses = losses
        self.runs_first = runs_first
        self.error = error

    async def exec(self, command, **kwargs):
        if self.marker not in command_script(command) or not self.losses:
            return await super().exec(command, **kwargs)
        self.losses -= 1
        if self.runs_first:
            await super().exec(command, **kwargs)
        raise self.error


class LostDownload(LocalFiles):
    lost = False

    async def download_file(self, source: str) -> bytes:
        if not self.lost:
            self.lost = True
            raise DaytonaConnectionError("Failed to download file: [Errno 104] Connection reset by peer")
        return await super().download_file(source)


# Retry backoffs stay below this; the keepalive interval is minutes.
LONGEST_RETRY_WAIT = 60


@pytest.fixture
def no_retry_wait(monkeypatch):
    """Skip the retry waits; the keepalive wait keeps its length so that it does not spin."""

    async def wait(delay):
        if delay > LONGEST_RETRY_WAIT:
            await asyncio.sleep(delay)

    monkeypatch.setattr("shellbox.backends.daytona.machine.sleep", wait)
    monkeypatch.setattr("shellbox.backends.daytona.transient.sleep", wait)


@pytest.mark.parametrize("error", [CONNECTION_RESET, BAD_GATEWAY], ids=["reset", "502"])
@pytest.mark.parametrize("command_ran", [False, True])
@pytest.mark.requires_host_setsid
def test_daytona_command_runs_once_when_its_request_fails_in_transit(tmp_path, no_retry_wait, command_ran, error):
    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = LostConnection("candidate-run", losses=1, runs_first=command_ran, error=error)
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        try:
            result = await machine.run(Command(("sh", "-c", "echo candidate-run >> runs; printf out; exit 7")))
        finally:
            await machine.close()
        assert (result.exit_code, result.stdout, result.reason) == (7, b"out", ExitReason.EXITED)
        assert (tmp_path / "runs").read_text() == "candidate-run\n"

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_command_fails_when_its_request_keeps_losing_the_connection(tmp_path, no_retry_wait):
    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = LostConnection("candidate-run", losses=math.inf, runs_first=False)
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        try:
            with pytest.raises(ConnectionError, match="Lost the connection") as failure:
                await machine.run(Command(("sh", "-c", "echo candidate-run >> runs")))
            assert isinstance(failure.value.__cause__, DaytonaConnectionError)
        finally:
            await machine.close()
        assert not (tmp_path / "runs").exists()

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_repeated_command_request_keeps_its_provider_failure(tmp_path, no_retry_wait):
    class FailedStart(LostConnection):
        async def exec(self, command, **kwargs):
            if self.marker in command_script(command) and not self.losses:
                return SimpleNamespace(exit_code=-1, result="fork/exec /usr/bin/zsh: no such file or directory")
            return await super().exec(command, **kwargs)

    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = FailedStart("candidate-run", losses=1, runs_first=False)
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        try:
            with pytest.raises(RuntimeError, match="Failed to measure command output") as caught:
                await machine.run(Command(("sh", "-c", "echo candidate-run >> runs")))
        finally:
            await machine.close()
        assert any("fork/exec /usr/bin/zsh" in note for note in caught.value.__notes__)

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_command_fails_when_its_shell_dies_after_a_lost_connection(tmp_path, no_retry_wait):
    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = LostConnection("candidate-run", losses=1, runs_first=True)
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        try:
            # The command kills the shell that holds the exit trap, so no exit code is recorded.
            with pytest.raises(RuntimeError, match="without an exit code"):
                await machine.run(Command(("sh", "-c", "echo candidate-run >> runs; kill -9 $PPID")))
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("lost", ["umask 077", "measure_and_cap", "tar xzf", "download"])
@pytest.mark.requires_host_setsid
def test_daytona_repeats_a_repeatable_request_that_lost_its_connection(tmp_path, no_retry_wait, lost):
    async def scenario():
        client = LocalDaytona()
        if lost == "download":
            client.sandbox.fs = LostDownload()
        else:
            client.sandbox.process = LostConnection(lost, losses=1, runs_first=True)
        workdir = tmp_path / "work"
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir=str(workdir))
        )
        source = tmp_path / "source"
        source.mkdir()
        (source / "data").write_text("payload")
        try:
            await machine.upload(source, str(workdir / "uploaded"))
            result = await machine.run(Command(("cat", "uploaded/data")))
        finally:
            await machine.close()
        assert (result.exit_code, result.stdout) == (0, b"payload")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "image_build,state,reason,expected",
    [
        ("snapshot", "build_failed", "context canceled", MachineTerminated),
        ("snapshot", "error", "context canceled", MachineTerminated),
        ("image", "error", "context canceled", MachineTerminated),
        ("image", "build_failed", "rpc error: context canceled", MachineTerminated),
        ("image", "build_failed", "context deadline exceeded", MachineTerminated),
        # A sandbox built from the task's Dockerfile can fail on the Dockerfile itself.
        ("image", "build_failed", "RUN make returned a non-zero code: 2", DaytonaError),
    ],
)
def test_daytona_creation_reports_a_provider_start_failure_as_a_lost_machine(image_build, state, reason, expected):
    async def endpoint(request):
        record = sandbox_json("failed", state, "https://fixture.invalid/toolbox")
        return web.json_response({**record, "errorReason": reason})

    async def scenario():
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", endpoint)
        async with TestServer(app) as server:
            async with AsyncDaytona(
                DaytonaConfig(api_key="fixture", api_url=str(server.make_url("")).rstrip("/"))
            ) as client:
                if image_build == "snapshot":
                    params = CreateSandboxFromSnapshotParams(name="fixture", snapshot="fixture")
                else:
                    params = CreateSandboxFromImageParams(name="fixture", image="ubuntu:24.04")
                with pytest.raises(DaytonaError if expected is DaytonaError else MachineTerminated) as caught:
                    await _create_sandbox(client, params, 60)
                assert type(caught.value) is expected
                assert reason in str(caught.value)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "status,message",
    [
        (HTTPStatus.UNAUTHORIZED, "Invalid API key"),
        (HTTPStatus.FORBIDDEN, "Total CPU quota exceeded"),
        (HTTPStatus.BAD_REQUEST, "Invalid snapshot"),
    ],
    ids=["credentials", "quota", "invalid-parameters"],
)
def test_daytona_creation_keeps_a_rejected_request_permanent(status, message):
    """Credentials, quota and invalid parameters fail creation as the SDK's error, never as a lost machine."""

    async def endpoint(request):
        return web.json_response({"message": message}, status=status)

    async def scenario():
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", endpoint)
        async with TestServer(app) as server:
            async with AsyncDaytona(
                DaytonaConfig(api_key="fixture", api_url=str(server.make_url("")).rstrip("/"))
            ) as client:
                params = CreateSandboxFromSnapshotParams(name="fixture", snapshot="fixture")
                with pytest.raises(DaytonaError) as caught:
                    await _create_sandbox(client, params, 60)
                assert caught.value.status_code == status

    asyncio.run(scenario())


def _bad_gateway() -> ClientResponseError:
    url = URL("https://proxy.daytona.test/files/download")
    request = RequestInfo(url, "GET", CIMultiDictProxy(CIMultiDict()), url)
    return ClientResponseError(request, (), status=502, message="Bad Gateway")


def _toolbox_rejection() -> DaytonaValidationError:
    return DaytonaValidationError("Invalid request", status_code=400, headers={"Content-Type": "application/json"})


def _sdk_error(error: Exception) -> DaytonaError:
    """The error the Daytona SDK raises when a request fails with ``error``."""

    @intercept_errors(message_prefix="Failed to download file: ")
    async def request():
        raise error

    with pytest.raises(DaytonaError) as caught:
        asyncio.run(request())
    return caught.value


@pytest.mark.requires_host_setsid
@pytest.mark.parametrize(
    "provider_error,state,expected",
    [
        (DaytonaConnectionError("Connection reset by peer"), SandboxState.STARTED, ConnectionError),
        (DaytonaTimeoutError("Request timed out"), SandboxState.STARTED, ConnectionError),
        (_sdk_error(_bad_gateway()), SandboxState.STARTED, ConnectionError),
        (DaytonaValidationError("Is the Sandbox started?"), SandboxState.STOPPED, MachineTerminated),
        (DaytonaValidationError("Is the Sandbox started?"), None, MachineTerminated),
        (_toolbox_rejection(), SandboxState.STARTED, MachineOperationFailed),
        (_toolbox_rejection(), "unreachable", ConnectionError),
    ],
    ids=["lost-connection", "timed-out", "bad-gateway", "stopped", "destroyed", "started", "probe-unreachable"],
)
def test_daytona_provider_failures_report_a_lost_machine(provider_error, state, expected):
    class FailedRequest(LocalProcess):
        async def exec(self, command, **kwargs):
            if "candidate-request" in command_script(command):
                raise provider_error
            return await super().exec(command, **kwargs)

    probe_error = _sdk_error(_bad_gateway())

    async def refresh_data(request_timeout=None):
        if state is None:
            raise DaytonaNotFoundError("Sandbox not found", status_code=404)
        if state == "unreachable":
            raise probe_error
        client.sandbox.state = state

    client = LocalDaytona()
    client.sandbox.process = FailedRequest()
    client.sandbox.refresh_data = refresh_data

    async def scenario():
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")
        )
        try:
            with pytest.raises(expected) as caught:
                await machine.run(Command(("candidate-request",)))
            assert caught.value is provider_error or caught.value.__cause__ is provider_error
        finally:
            await machine.close()

    asyncio.run(scenario())


# Daytona's answer when its runner cannot resolve a started sandbox's container IP.
MISSING_CONTAINER_IP_RESPONSE = (
    '{"message": "bad request: failed to resolve container IP after 3 attempts: no IP address found. '
    'Is the Sandbox started?"}'
)


def _toolbox_response_error(status: HTTPStatus, content_type: str, body: str) -> DaytonaError:
    """The error the Daytona SDK raises when a toolbox request receives this HTTP response."""
    response = SimpleNamespace(
        status=status,
        reason=status.phrase,
        data=body.encode(),
        headers=CIMultiDictProxy(CIMultiDict({"Content-Type": content_type})),
    )
    return _sdk_error(ToolboxApiException(http_resp=response))


@pytest.mark.parametrize(
    "provider_error,expected",
    [
        (
            _toolbox_response_error(
                HTTPStatus.METHOD_NOT_ALLOWED,
                "text/html; charset=UTF-8",
                "<!doctype html><html><head><title>Example Domain</title></head></html>",
            ),
            ConnectionError,
        ),
        (_toolbox_response_error(HTTPStatus.UNAUTHORIZED, "text/plain", ""), ConnectionError),
        (
            _toolbox_response_error(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", "404 page not found"),
            ConnectionError,
        ),
        (
            _toolbox_response_error(HTTPStatus.BAD_REQUEST, "application/json", MISSING_CONTAINER_IP_RESPONSE),
            ConnectionError,
        ),
        (
            _toolbox_response_error(
                HTTPStatus.BAD_REQUEST,
                "application/json",
                '{"message": "Failed to execute command: bad request: failed to inspect sandbox container 2d12ee12: '
                'failed to inspect sandbox container 2d12ee12: Error response from daemon: open /var/lib/docker"}',
            ),
            ConnectionError,
        ),
        (
            _toolbox_response_error(HTTPStatus.BAD_REQUEST, "application/json", '{"message": "invalid request"}'),
            MachineOperationFailed,
        ),
        (
            _toolbox_response_error(HTTPStatus.NOT_FOUND, "application/json", '{"message": "file not found"}'),
            MachineOperationFailed,
        ),
    ],
    ids=[
        "web-page",
        "unauthenticated",
        "foreign-not-found",
        "missing-container-ip",
        "docker-daemon-fault",
        "invalid-request",
        "missing-path",
    ],
)
def test_daytona_started_sandbox_reports_failures_other_than_a_rejected_request_as_unreachable(provider_error, expected):
    class Toolbox:
        async def exec(self, command, **kwargs):
            raise provider_error

    async def refresh_data(request_timeout=None):
        pass

    sandbox = SimpleNamespace(
        id="fixture", state=SandboxState.STARTED, process=Toolbox(), fs=LocalFiles(), refresh_data=refresh_data
    )

    async def scenario():
        machine = DaytonaMachine(sandbox, MachineSpec(RegistryImage("ubuntu:24.04"), workdir=""), AsyncExitStack())
        with pytest.raises(expected) as caught:
            await machine.run(Command(("true",)))
        assert caught.value is provider_error or caught.value.__cause__ is provider_error
        # The failed command cleanup closed the machine, so later commands report it lost.
        with pytest.raises(MachineTerminated):
            await machine.run(Command(("true",)))

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "provider_error,expected",
    [
        (
            _toolbox_response_error(HTTPStatus.BAD_REQUEST, "application/json", MISSING_CONTAINER_IP_RESPONSE),
            ConnectionError,
        ),
        (
            _toolbox_response_error(HTTPStatus.BAD_REQUEST, "application/json", '{"message": "invalid request"}'),
            MachineOperationFailed,
        ),
    ],
    ids=["container-unreachable", "invalid-request"],
)
def test_daytona_creation_reports_an_unreachable_new_sandbox_as_a_lost_connection(provider_error, expected):
    class UnreachableSetup(LocalProcess):
        async def exec(self, command, **kwargs):
            if "setsid" in command:
                raise provider_error
            return await super().exec(command, **kwargs)

    client = LocalDaytona()
    client.sandbox.process = UnreachableSetup()

    async def scenario():
        with pytest.raises(expected) as caught:
            await DaytonaMachineFactory(lambda: client).create(MachineSpec(RegistryImage("ubuntu:24.04"), workdir=""))
        assert caught.value is provider_error or caught.value.__cause__ is provider_error

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_full_sandbox_reports_a_full_machine():
    class FullDisk(LocalProcess):
        async def exec(self, command, **kwargs):
            if "mkdir -p /tmp/.shellbox-" in command:
                return SimpleNamespace(exit_code=1, result="mkdir: cannot create directory: No space left on device")
            return await super().exec(command, **kwargs)

    client = LocalDaytona()
    client.sandbox.process = FullDisk()

    async def scenario():
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")
        )
        try:
            with pytest.raises(MachineDiskFull):
                await machine.run(Command(("true",)))
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
@pytest.mark.parametrize("deletion_failure", [False, True])
def test_daytona_cancellation_during_failed_command_cleanup_remains_cancellation(deletion_failure):
    entered = asyncio.Event()
    deletion_error = DaytonaError("Failed to remove sandbox", status_code=500)

    class BlockedCleanup(LocalProcess):
        async def exec(self, command, **kwargs):
            if "candidate-fail" in command_script(command):
                raise OSError("Provider command failed")
            if "rm -rf /tmp/.shellbox-" in command:
                entered.set()
                await asyncio.Future()
            return await super().exec(command, **kwargs)

    async def scenario():
        client = FailedDeletion(deletion_error) if deletion_failure else LocalDaytona()
        client.sandbox.process = BlockedCleanup()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")
        )
        pending = asyncio.create_task(machine.run(Command(("candidate-fail",))))
        await asyncio.wait_for(entered.wait(), timeout=5)
        pending.cancel("grading deadline")
        with pytest.raises(asyncio.CancelledError) as caught:
            await pending
        assert caught.value.args == ("grading deadline",)
        if deletion_failure:
            assert any(str(deletion_error) in note for note in caught.value.__notes__)
        assert client.closed and client.deleted == (not deletion_failure)

    asyncio.run(scenario())


@pytest.mark.parametrize("deadline_on", ["caller", "command"])
def test_daytona_client_that_never_closes_cannot_outlast_a_deadline(monkeypatch, deadline_on):
    monkeypatch.setattr(daytona_machine, "INTERRUPT_TIMEOUT", 0.05)

    class Unresponsive:
        """Answers setup, then never again once the command starts."""

        started = False

        async def exec(self, command, **kwargs):
            if self.started:
                await asyncio.Future()
            return offline_answer(command) or SimpleNamespace(exit_code=0, result="/")

        async def close(self):
            pass

    class StuckClient(LocalDaytona):
        def __init__(self):
            super().__init__()

            async def upload_file_stream(*_args, **_kwargs):
                self.sandbox.process.started = True

            self.sandbox.process = Unresponsive()
            self.sandbox.fs = SimpleNamespace(upload_file_stream=upload_file_stream)

        async def __aexit__(self, *_exc):
            await asyncio.Future()

    async def scenario():
        client = StuckClient()
        machine = await DaytonaMachineFactory(lambda: client, auto_stop_interval=0).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")
        )
        command = Command(("sleep", "60"), timeout=0.05 if deadline_on == "command" else None)

        async def run():
            async with asyncio.timeout(0.1):
                await machine.run(command)

        running = asyncio.create_task(run())
        done, _ = await asyncio.wait((running,), timeout=5)
        assert done, "the deadline never ended the command"
        assert isinstance(running.exception(), TimeoutError | MachineTerminated)
        assert client.deleted

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_output_failure_retains_cleanup_note_on_the_primary_error():
    output_error = TimeoutError("Provider output request timed out")

    class FailedOutputAndCleanup(LocalProcess):
        async def exec(self, command, **kwargs):
            if "wc -c" in command:
                raise output_error
            if "rm -rf /tmp/.shellbox-" in command:
                raise OSError("Provider cleanup failed")
            return await super().exec(command, **kwargs)

    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = FailedOutputAndCleanup()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")
        )
        with pytest.raises(ConnectionError) as caught:
            await machine.run(Command(("printf", "ready")))
        assert caught.value.__cause__ is output_error
        assert len(caught.value.__notes__) == 1
        assert client.closed and client.deleted

    asyncio.run(scenario())


@pytest.mark.parametrize("path_source", ["image", "task"])
@pytest.mark.requires_host_setsid
def test_daytona_root_cleanup_does_not_execute_candidate_path_programs(tmp_path, path_source):
    binary = tmp_path / "bin"
    binary.mkdir()
    marker = tmp_path / "root-cleanup-executed"
    for name in ("touch", "rm", "wc", "head", "mkdir", "setsid"):
        program = binary / name
        program.write_text(f'#!/bin/sh\nprintf injected > "{marker}"\nexit 99\n')
        program.chmod(0o755)
    agent_program = binary / "agent-program"
    agent_program.write_text("#!/bin/sh\nprintf agent-path\n")
    agent_program.chmod(0o755)
    candidate_path = f"{binary}:{os.environ['PATH']}"

    class ImageProcess(LocalProcess):
        async def exec(self, command, **kwargs):
            if path_source == "image":
                kwargs["env"] = {"PATH": candidate_path, **(kwargs.get("env") or {})}
            return await super().exec(command, **kwargs)

    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = ImageProcess()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(
                RegistryImage("ubuntu:24.04"),
                workdir=str(tmp_path),
                env={"PATH": candidate_path} if path_source == "task" else {},
            )
        )
        try:
            result = await machine.run(Command(("agent-program",), output_limit_bytes=4))
            assert (result.exit_code, result.stdout, result.stdout_truncated) == (0, b"agen", True)
            assert not marker.exists()
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_completion_between_probe_and_stop_preserves_the_machine(tmp_path):
    paths = []

    class CompletionDuringStop(LocalProcess):
        async def exec(self, command, **kwargs):
            if "candidate-finished" in command_script(command):
                argv = shlex.split(command_script(command))
                index = argv.index("shellbox-command")
                paths.extend(Path(path) for path in argv[index + 1 : index + 3])
                paths[0].write_text("99999999\n")
                await asyncio.Future()
            if "stop-command" in command:
                # Complete after the first marker check and before PID consumption.
                interleave = f'read() {{ : > "{paths[1]}"; /bin/rm -f "{paths[0]}"; return 1; }}; '
                outer = shlex.split(command)
                control, separator, script = outer[2].partition("export PATH; ")
                argv = shlex.split(script)
                argv[2] = interleave + argv[2]
                outer[2] = control + separator + shlex.join(argv)
                command = shlex.join(outer)
            return await super().exec(command, **kwargs)

    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = CompletionDuringStop()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir=str(tmp_path))
        )
        try:
            result = await machine.run(Command(("printf", "candidate-finished"), timeout=1))
            assert result.reason is ExitReason.TIMED_OUT
            following = await machine.run(Command(("printf", "ready")))
            assert (following.exit_code, following.stdout) == (0, b"ready")
            assert not client.deleted
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("primary_failure", [False, True])
@pytest.mark.parametrize("cleanup_failure", ["timeout", "exit", "docker-daemon-fault"])
@pytest.mark.parametrize("deletion_failure", [False, True])
@pytest.mark.requires_host_setsid
def test_daytona_file_cleanup_failure_closes_machine_and_preserves_primary_error(
    primary_failure, cleanup_failure, deletion_failure
):
    provider_error = OSError("Provider command failed")
    deletion_error = DaytonaError("Failed to remove sandbox", status_code=500)
    docker_fault = _toolbox_response_error(
        HTTPStatus.BAD_REQUEST,
        "application/json",
        '{"message": "bad request: failed to inspect sandbox container 2d12ee12: '
        'Error response from daemon: open /var/lib/docker"}',
    )

    class FailedCleanup(LocalProcess):
        async def exec(self, command, **kwargs):
            if "candidate-fail" in command_script(command) and primary_failure:
                raise provider_error
            if "rm -rf /tmp/.shellbox-" in command:
                if cleanup_failure == "timeout":
                    raise TimeoutError("Provider cleanup timed out")
                if cleanup_failure == "docker-daemon-fault":
                    raise docker_fault
                return SimpleNamespace(exit_code=1, result="Cannot remove command files")
            return await super().exec(command, **kwargs)

    async def scenario():
        client = FailedDeletion(deletion_error) if deletion_failure else LocalDaytona()
        client.sandbox.process = FailedCleanup()
        machine = await DaytonaMachineFactory(lambda: client).create(
            MachineSpec(RegistryImage("ubuntu:24.04"), workdir="")
        )
        error_type = OSError if primary_failure else MachineTerminated
        with pytest.raises(error_type) as caught:
            await machine.run(Command(("printf", "candidate-fail")))
        if primary_failure:
            assert caught.value is provider_error
            assert "Daytona command cleanup failed" in caught.value.__notes__[0]
        if deletion_failure:
            assert any(str(deletion_error) in note for note in caught.value.__notes__)
        assert client.closed and client.deleted == (not deletion_failure)

    asyncio.run(scenario())


@pytest.mark.docker
@pytest.mark.parametrize("backend", ["docker", "daytona"])
@pytest.mark.parametrize("tampering", ["delete", "forge", "path"])
def test_nonroot_tampering_cannot_authorize_root_commands(backend, tampering):
    # The Daytona SDK boundary uses Docker only to test real guest UIDs and processes.
    # This is not a live Daytona service test.
    async def scenario():
        guest = await DockerMachineFactory().create(MachineSpec(DockerImage("ubuntu:24.04"), workdir="/tmp"))

        class GuestProcess:
            async def exec(self, command, cwd=None, env=None, timeout=None):
                args = ["exec", "--user", "0"]
                if cwd:
                    args.extend(("-w", cwd))
                for key, value in (env or {}).items():
                    args.extend(("-e", f"{key}={value}"))
                result = await docker(*args, guest.name, "sh", "-c", command, timeout=timeout)
                return SimpleNamespace(exit_code=result.exit_code, result=result.stdout.decode())

        class GuestFiles:
            async def upload_file_stream(self, data, target):
                result = await guest.run(
                    Command(("/bin/sh", "-c", '/bin/cat > "$1"', "upload", target), stdin=data, user="root")
                )
                assert result.exit_code == 0

            async def download_file(self, source):
                result = await docker("exec", "--user", "0", guest.name, "cat", source)
                assert result.exit_code == 0
                return result.stdout

        resources = AsyncExitStack()
        resources.push_async_callback(guest.close)
        machine = (
            guest
            if backend == "docker"
            else DaytonaMachine(SimpleNamespace(process=GuestProcess(), fs=GuestFiles()), guest.spec, resources)
        )
        try:
            await guest.run(Command(("sh", "-c", "setsid sleep 7200 >/dev/null 2>&1 & echo $! > /tmp/victim.pid")))
            if tampering == "path":
                prepared = await guest.run(Command(("sh", "-c", "mkdir -m 777 /tmp/candidate-bin")))
                assert prepared.exit_code == 0
                planted = await guest.run(
                    Command(
                        (
                            "sh",
                            "-c",
                            "for name in touch rm; do "
                            'printf \'#!/bin/sh\\nid -u > /tmp/control-user\\n/bin/%s "$@"\\n\' "$name" '
                            '> "/tmp/candidate-bin/$name"; chmod 755 "/tmp/candidate-bin/$name"; done',
                        ),
                        user="nobody",
                    )
                )
                assert planted.exit_code == 0
            mutation = (
                'rm -f "$file"'
                if tampering == "delete"
                else 'printf "%s\\n" "$victim" > "$file"' if tampering == "forge" else ":"
            )
            environment = {"PATH": "/tmp/candidate-bin:/usr/bin:/bin"} if tampering == "path" else {}
            # The deadline includes provider probes before the guest command starts.
            candidate = Command(
                (
                    "sh",
                    "-c",
                    "victim=$(cat /tmp/victim.pid); "
                    "for file in /tmp/.shellbox-*/pid; do "
                    f'[ ! -w "$file" ] || {mutation}; done; '
                    "sleep 3600 & echo $! > /tmp/candidate-child.pid; wait",
                ),
                user="nobody",
                timeout=5,
                env=environment,
            )
            result = await machine.run(candidate)
            assert result.reason is ExitReason.TIMED_OUT
            result = await guest.run(Command(("sh", "-c", 'kill -0 "$(cat /tmp/victim.pid)"')))
            assert result.exit_code == 0
            followup = await machine.run(Command(("printf", "ready"), user="nobody", env=environment))
            assert (followup.exit_code, followup.stdout) == (0, b"ready")
            if tampering == "path":
                control_user = await guest.run(Command(("test", "-f", "/tmp/control-user")))
                assert control_user.exit_code != 0
            child = await guest.run(
                Command(
                    (
                        "sh",
                        "-c",
                        'path="/proc/$(cat /tmp/candidate-child.pid)/stat"; '
                        'if [ -f "$path" ]; then read pid comm state rest < "$path"; test "$state" = Z; fi',
                    )
                )
            )
            assert child.exit_code == 0
        finally:
            await machine.close()
        disposed = await docker("inspect", guest.name)
        assert disposed.exit_code != 0

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
@pytest.mark.parametrize("declared", [False, True], ids=["command_user", "machine_requirements"])
def test_daytona_rejects_nonroot_execution_without_session_preserving_su(tmp_path, declared):
    class MissingSessionOption(LocalProcess):
        async def exec(self, command, **kwargs):
            if "su --help" in command:
                return SimpleNamespace(exit_code=0, result="su -c command")
            return await super().exec(command, **kwargs)

    async def scenario():
        client = LocalDaytona()
        client.sandbox.process = MissingSessionOption()
        factory = DaytonaMachineFactory(lambda: client)
        spec = MachineSpec(
            RegistryImage("ubuntu:24.04"), workdir=str(tmp_path), required_command_user="nobody" if declared else None
        )
        if declared:
            with pytest.raises(UnsupportedMachineSpec, match="--session-command"):
                await factory.create(spec)
            assert client.closed and client.deleted
            return
        machine = await factory.create(spec)
        try:
            with pytest.raises(UnsupportedMachineSpec, match="--session-command"):
                await machine.run(Command(("sh", "-c", "touch candidate-ran"), user="nobody"))
            assert not (tmp_path / "candidate-ran").exists()
            following = await machine.run(Command(("printf", "still-ready")))
            assert (following.exit_code, following.stdout) == (0, b"still-ready")
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_accepts_numeric_root_and_declines_other_explicit_groups(tmp_path):
    async def scenario():
        factory = DaytonaMachineFactory(LocalDaytona)
        source = RegistryImage("ubuntu:24.04")
        assert not factory.matches(MachineSpec(source, required_command_user="123:456"))
        request = MachineSpec(source, workdir=str(tmp_path), required_command_user="0:0")
        assert factory.matches(request)
        machine = await factory.create(request)
        try:
            result = await machine.run(Command(("printf", "ready"), user="0:0"))
            assert (result.exit_code, result.stdout) == (0, b"ready")
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("mode, exit_code", [(0o755, 0), (0o640, 126)])
@pytest.mark.requires_host_setsid
def test_daytona_resource_preserves_script_metadata(tmp_path: Path, mode: int, exit_code: int) -> None:
    async def scenario() -> None:
        mtime = 1_725_555_600
        target = tmp_path / "remote" / "private grader.sh"
        script = b"#!/bin/sh\nprintf '1.0\\n'\n"
        resource = TaskResource(
            path=target.relative_to("/").as_posix(),
            source=InlineFile(content_base64=base64.b64encode(script).decode()),
            mode=f"{mode:o}",
            mtime_ns=mtime * 10**9,
        )
        machine = await DaytonaMachineFactory(LocalDaytona).create(
            MachineSpec(source=RegistryImage("ubuntu:24.04"), workdir=str(target.parent))
        )
        try:
            await machine.upload_resource(resource)
            assert stat.S_IMODE(target.stat().st_mode) == mode
            assert target.stat().st_mtime == mtime
            result = await machine.run(Command((str(target),)))
            assert result.exit_code == exit_code
            assert result.stdout == (b"1.0\n" if exit_code == 0 else b"")
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_factory_owns_clients_across_worker_event_loops(tmp_path: Path) -> None:
    clients = []

    class LoopClient(LocalDaytona):
        def __init__(self):
            super().__init__()
            self.loop = asyncio.get_running_loop()
            clients.append(self)

        async def create(self, params, *, timeout):
            assert asyncio.get_running_loop() is self.loop
            if params.env_vars.get("FAIL_CREATE"):
                raise ConnectionError("Sandbox creation failed")
            return await super().create(params, timeout=timeout)

    factory = DaytonaMachineFactory(LoopClient)

    async def scenario(index):
        spec = MachineSpec(
            source=RegistryImage("ubuntu:24.04"),
            workdir=str(tmp_path / str(index)),
            env={"FAIL_CREATE": "1"} if index == 2 else {},
        )
        if index == 2:
            with pytest.raises(ConnectionError):
                await factory.create(spec)
            return
        machine = await factory.create(spec)
        try:
            result = await machine.run(Command(("printf", str(index))))
            assert result.stdout == str(index).encode()
        finally:
            await machine.close()

    with ThreadPoolExecutor(max_workers=3) as executor:
        pending = [executor.submit(asyncio.run, scenario(index)) for index in range(3)]
        for result in pending:
            result.result()
    assert all(client.closed for client in clients)
    assert sum(client.deleted for client in clients) == 2


@pytest.mark.requires_host_setsid
def test_daytona_reuses_snapshot_until_build_inputs_or_resources_change(tmp_path: Path, monkeypatch) -> None:
    snapshots = LocalSnapshots()
    clients = []

    def client_factory():
        client = LocalDaytona()
        client.snapshot = snapshots
        clients.append(client)
        return client

    context = tmp_path / "context"
    context.mkdir()
    dockerfile = context / "Dockerfile"
    dockerfile.write_text("FROM ubuntu:24.04\nCOPY input /input\n")
    source = context / "input"
    source.write_text("first")
    monkeypatch.chdir(context)
    spec = MachineSpec(
        source=DockerfileSource(Path("."), dockerfile), workdir=str(tmp_path / "work"), cpus=1, memory_mb=1024
    )
    factory = DaytonaMachineFactory(client_factory)

    async def scenario():
        for current in (spec, spec, replace(spec, memory_mb=2048)):
            machine = await factory.create(current)
            await machine.close()
        source.write_text("second")
        machine = await factory.create(spec)
        await machine.close()

    asyncio.run(scenario())
    names = [client.params.snapshot for client in clients]
    assert names[0] == names[1]
    assert len(set(names)) == 3
    assert all(client.deleted and client.closed for client in clients)


@pytest.mark.parametrize("image_build", list(DaytonaImageBuild))
@pytest.mark.parametrize("instruction", ["ADD payload.tar /opt/", 'add ["payload.tar", "/opt/"]'])
def test_daytona_rejects_add_inputs_before_building(tmp_path, instruction, image_build):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(f"FROM ubuntu:24.04\n{instruction}\n")
    (tmp_path / "payload.tar").write_bytes(b"archive fixture")
    client = LocalDaytona()
    factory = DaytonaMachineFactory(lambda: client, image_build=image_build)
    spec = MachineSpec(DockerfileSource(tmp_path, dockerfile))
    assert not factory.matches(spec)
    with pytest.raises(UnsupportedMachineSpec, match="ADD"):
        asyncio.run(factory.create(spec))
    assert not client.snapshot.snapshots
    assert client.params is None


def test_daytona_rejects_a_disk_above_the_provider_cap():
    factory = DaytonaMachineFactory(lambda: LocalDaytona())
    spec = MachineSpec(source=RegistryImage("ubuntu:24.04"), storage_mb=DAYTONA_MAX_SANDBOX_DISK_MB + 1)

    assert not factory.matches(spec)
    with pytest.raises(UnsupportedMachineSpec, match="caps a sandbox disk"):
        asyncio.run(factory.create(spec))


@pytest.mark.parametrize("source_kind", ["registry", "dockerfile"])
@pytest.mark.requires_host_setsid
def test_declarative_build_starts_sandbox_from_image_without_snapshot(tmp_path, source_kind):
    context = tmp_path / "context"
    context.mkdir()
    dockerfile = context / "Dockerfile"
    dockerfile.write_text("FROM ubuntu:24.04\nRUN true\n")
    source = RegistryImage("ubuntu:24.04") if source_kind == "registry" else DockerfileSource(context, dockerfile)
    client = LocalDaytona()
    factory = DaytonaMachineFactory(lambda: client, image_build=DaytonaImageBuild.DECLARATIVE)
    spec = MachineSpec(source=source, workdir=str(tmp_path / "work"), cpus=4, memory_mb=8192, storage_mb=10240)

    async def scenario():
        machine = await factory.create(spec)
        try:
            assert (await machine.run(Command(("printf", "ok")))).stdout == b"ok"
        finally:
            await machine.close()

    asyncio.run(scenario())
    assert isinstance(client.params, CreateSandboxFromImageParams)
    if source_kind == "registry":
        assert client.params.image == "ubuntu:24.04"
    else:
        assert isinstance(client.params.image, Image)
        assert client.params.image.dockerfile() == dockerfile.read_text()
    resources = client.params.resources
    assert (resources.cpu, resources.memory, resources.disk) == (4, 8, 10)
    assert not client.snapshot.snapshots
    assert client.deleted and client.closed


def test_daytona_rejects_dockerfile_outside_build_context(tmp_path):
    context = tmp_path / "context"
    context.mkdir()
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM ubuntu:24.04\n")
    client = LocalDaytona()
    with pytest.raises(UnsupportedMachineSpec, match="build context root"):
        asyncio.run(
            DaytonaMachineFactory(client_factory=lambda: client).create(
                MachineSpec(source=DockerfileSource(context, dockerfile), cpus=1)
            )
        )
    assert not client.snapshot.snapshots
    assert client.params is None


@pytest.mark.parametrize("startup_timeout", [None, 0.01])
def test_daytona_pending_snapshot_times_out_and_closes_client(startup_timeout) -> None:
    client = LocalDaytona()

    class PendingSnapshots(LocalSnapshots):
        async def create(self, params):
            snapshot = await super().create(params)
            snapshot.state = SnapshotState.BUILDING
            return snapshot

    client.snapshot = PendingSnapshots()
    factory = DaytonaMachineFactory(lambda: client, create_timeout=0.01 if startup_timeout is None else 60)
    with pytest.raises(TimeoutError):
        asyncio.run(factory.create(MachineSpec(RegistryImage("ubuntu:24.04"), startup_timeout=startup_timeout)))
    assert client.snapshot.snapshots
    assert client.params is None
    assert client.closed


def test_daytona_failed_snapshot_closes_client_without_starting_sandbox() -> None:
    client = LocalDaytona()

    class FailedSnapshots(LocalSnapshots):
        async def create(self, params):
            snapshot = await super().create(params)
            snapshot.state = SnapshotState.BUILD_FAILED
            snapshot.error_reason = "COPY input was missing"
            return snapshot

        async def delete(self, snapshot):
            self.snapshots.pop(snapshot.name, None)

    client.snapshot = FailedSnapshots()
    with pytest.raises(RuntimeError, match="COPY input was missing"):
        asyncio.run(DaytonaMachineFactory(lambda: client).create(MachineSpec(source=RegistryImage("ubuntu:24.04"))))
    assert client.params is None
    assert client.closed


def _account_snapshot(name: str, *, last_used_at, general: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        general=general,
        last_used_at=last_used_at,
        state=SnapshotState.ACTIVE,
        cpu=2,
        mem=4,
        disk=10,
        gpu=0,
        organization_id="fixture",
        error_reason=None,
    )


class SnapshotAccount:
    """Paginated, mutable snapshot inventory for operational tests."""

    def __init__(self, snapshots=()):
        self.snapshots = {snapshot.name: snapshot for snapshot in snapshots}
        self.used_on_get = None

    async def get(self, name):
        if name not in self.snapshots:
            raise DaytonaNotFoundError("Snapshot does not exist", status_code=404)
        snapshot = self.snapshots[name]
        if self.used_on_get is not None:
            snapshot.last_used_at = self.used_on_get
        return snapshot

    async def list(self, page=None, limit=None):
        size = limit or 100
        current = page or 1
        ordered = list(self.snapshots.values())
        return SimpleNamespace(
            items=ordered[(current - 1) * size : current * size],
            total=len(ordered),
            page=current,
            total_pages=max(1, math.ceil(len(ordered) / size)),
        )

    async def delete(self, snapshot):
        del self.snapshots[snapshot.name]


class SandboxLister:
    """Async-iterable sandbox source with an injectable failure mode."""

    def __init__(self, snapshot_names=(), error=None):
        self.snapshot_names = list(snapshot_names)
        self.error = error

    def __call__(self, query=None):
        return self

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.error is not None:
            raise self.error
        if not self.snapshot_names:
            raise StopAsyncIteration
        return SimpleNamespace(snapshot=self.snapshot_names.pop(0))


def test_snapshot_identity_tracks_rounded_resources_and_image_source() -> None:
    image = RegistryImage("fixture@sha256:" + "a" * 64)
    rounded = snapshot_resources(cpus=2, memory_mb=2049, storage_mb=1025, gpus=0)
    assert (rounded.cpu, rounded.memory, rounded.disk, rounded.gpu) == (2, 3, 2, None)

    name = snapshot_name(image, rounded)
    assert name == snapshot_name(
        RegistryImage(image.reference),
        snapshot_resources(cpus=2, memory_mb=3072, storage_mb=2048, gpus=0),
    )
    assert name != snapshot_name(image, snapshot_resources(cpus=2, memory_mb=3073, storage_mb=2048, gpus=0))
    assert name != snapshot_name(image, snapshot_resources(cpus=2, memory_mb=3072, storage_mb=2049, gpus=0))
    assert name != snapshot_name(image, snapshot_resources(cpus=2, memory_mb=3072, storage_mb=2048, gpus=1))


def test_machine_spec_uses_known_snapshot_identity() -> None:
    spec = MachineSpec(
        source=RegistryImage("fixture:tag"),
        cpus=2,
        memory_mb=2049,
        storage_mb=1025,
    )

    request = snapshot_request_for_spec(spec)
    assert request.name == "shellbox-63d11f0b74739ee18b90a963a6db6e078db4e468"


def test_list_snapshots_reads_every_page(monkeypatch) -> None:
    monkeypatch.setattr("shellbox.backends.daytona.snapshot.SNAPSHOT_PAGE_SIZE", 2)
    account = SnapshotAccount([_account_snapshot(f"snapshot-{index}", last_used_at=None) for index in range(5)])

    names = [snapshot.name for snapshot in asyncio.run(list_snapshots(SimpleNamespace(snapshot=account)))]

    assert names == [f"snapshot-{index}" for index in range(5)]


def test_purge_stale_snapshots_deletes_only_stale_account_entries() -> None:
    now = datetime(2026, 1, 1, 12, tzinfo=UTC)
    account = SnapshotAccount(
        [
            _account_snapshot("stale", last_used_at=now - timedelta(hours=2)),
            _account_snapshot("boundary", last_used_at=now - timedelta(hours=1)),
            _account_snapshot("fresh", last_used_at=now - timedelta(minutes=10)),
            _account_snapshot("general", last_used_at=now - timedelta(hours=5), general=True),
            _account_snapshot("unknown", last_used_at=None),
        ]
    )

    report = asyncio.run(purge_stale_snapshots(SimpleNamespace(snapshot=account, list=SandboxLister()), now=now))

    assert report.deleted == ("stale",)
    assert report.unclassified == ("unknown",)
    assert report.remaining == ()
    assert set(account.snapshots) == {"boundary", "fresh", "general", "unknown"}


def test_purge_revalidates_last_use_before_deleting() -> None:
    now = datetime(2026, 1, 1, 12, tzinfo=UTC)
    account = SnapshotAccount([_account_snapshot("candidate", last_used_at=now - timedelta(hours=2))])
    account.used_on_get = now
    client = SimpleNamespace(snapshot=account, list=SandboxLister())

    report = asyncio.run(purge_stale_snapshots(client, now=now))

    assert report.deleted == ()
    assert report.skipped == ("candidate",)
    assert "candidate" in account.snapshots


def test_purge_continues_when_a_target_loses_its_last_use_evidence() -> None:
    now = datetime(2026, 1, 1, 12, tzinfo=UTC)

    class VanishingEvidence(SnapshotAccount):
        async def get(self, name):
            snapshot = await super().get(name)
            if name == "vanishing":
                snapshot.last_used_at = None
            return snapshot

    account = VanishingEvidence(
        [
            _account_snapshot("vanishing", last_used_at=now - timedelta(hours=2)),
            _account_snapshot("still-stale", last_used_at=now - timedelta(hours=2)),
        ]
    )
    client = SimpleNamespace(snapshot=account, list=SandboxLister())

    report = asyncio.run(purge_stale_snapshots(client, now=now))

    assert report.deleted == ("still-stale",)
    assert report.unclassified == ("vanishing",)
    assert set(account.snapshots) == {"vanishing"}


def test_purge_preserves_a_stale_snapshot_that_a_live_sandbox_references() -> None:
    now = datetime(2026, 1, 1, 12, tzinfo=UTC)
    account = SnapshotAccount(
        [
            _account_snapshot("referenced", last_used_at=now - timedelta(hours=2)),
            _account_snapshot("unused", last_used_at=now - timedelta(hours=2)),
        ]
    )
    client = SimpleNamespace(snapshot=account, list=SandboxLister(snapshot_names=["referenced"]))

    report = asyncio.run(purge_stale_snapshots(client, now=now))

    assert report.referenced == ("referenced",)
    assert report.deleted == ("unused",)
    assert set(account.snapshots) == {"referenced"}


def test_purge_fails_closed_when_sandbox_references_cannot_be_enumerated() -> None:
    now = datetime(2026, 1, 1, 12, tzinfo=UTC)
    account = SnapshotAccount([_account_snapshot("stale", last_used_at=now - timedelta(hours=2))])
    client = SimpleNamespace(
        snapshot=account,
        list=SandboxLister(error=DaytonaNotFoundError("listing failed", status_code=500)),
    )

    with pytest.raises(RuntimeError, match="Cannot enumerate sandbox references"):
        asyncio.run(purge_stale_snapshots(client, now=now))

    assert set(account.snapshots) == {"stale"}


def test_daytona_network_policy_parses_declarative_fields() -> None:
    assert DaytonaNetworkPolicy.from_config({"mode": "block_all"}).parameters() == {
        "network_allow_list": daytona_machine.CUTOFF_ALLOW_LIST
    }
    assert DaytonaNetworkPolicy.from_config({"mode": "domain_allow_list", "value": "example.org"}).parameters() == {
        "domain_allow_list": "example.org"
    }
    with pytest.raises(ValueError, match="Unknown Daytona network policy fields"):
        DaytonaNetworkPolicy.from_config({"mode": "block_all", "extra": "value"})


def test_connection_hides_the_api_key_from_every_representation() -> None:
    connection = DaytonaConnection(api_key="synthetic-secret-key")
    factory = connection.client_factory()

    assert "synthetic-secret-key" not in repr(connection)
    assert "synthetic-secret-key" not in repr(factory)
    with pytest.raises(ValueError, match="explicit api_key"):
        DaytonaConnection().client_factory()


def test_connection_module_imports_without_the_daytona_sdk() -> None:
    script = "\n".join(
        (
            "import sys",
            "sys.modules['daytona'] = None  # the optional extra is absent",
            "import shellbox.backends.daytona.connection",
            "connection = shellbox.backends.daytona.connection.DaytonaConnection(",
            "    api_key='synthetic-secret-key'",
            ")",
            "factory = connection.client_factory()",
            "assert callable(factory)",
            "print('resolved')",
        )
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "resolved" in result.stdout


def test_snapshot_request_interchange_round_trips_the_identity() -> None:
    image = RegistryImage("fixture:tag")
    request = SnapshotRequest(
        source=image,
        resources=snapshot_resources(cpus=2, memory_mb=2049, storage_mb=1025, gpus=0),
    )

    assert SnapshotRequest.from_dict(request.as_dict()) == request


def test_snapshot_request_interchange_rejects_a_mismatched_name(tmp_path) -> None:
    context = tmp_path / "context"
    context.mkdir()
    (context / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    request = SnapshotRequest(source=DockerfileSource(context, context / "Dockerfile"), resources=Resources())

    spec = request.as_dict()
    spec["name"] = "shellbox-" + "0" * 40
    with pytest.raises(ValueError, match="does not match the derived name"):
        SnapshotRequest.from_dict(spec)

    del spec["name"]
    assert SnapshotRequest.from_dict(spec) == request


@pytest.mark.parametrize(
    "transient",
    [
        DaytonaError("Failed to get sandbox: 502 Bad Gateway", status_code=502),
        DaytonaConflictError("Failed to remove sandbox: Sandbox state change in progress", status_code=409),
    ],
)
def test_sandbox_deletion_retries_a_transient_error(monkeypatch, transient) -> None:
    class FlakyGateway:
        def __init__(self):
            self.attempts = 0
            self.deleted = []

        async def get(self, name):
            return SimpleNamespace(name=name)

        async def delete(self, sandbox):
            self.attempts += 1
            if self.attempts == 1:
                raise transient
            self.deleted.append(sandbox.name)

    async def no_wait(delay):
        pass

    monkeypatch.setattr("shellbox.backends.daytona.machine.sleep", no_wait)
    client = FlakyGateway()

    asyncio.run(_delete_named_sandbox(client, "fixture"))

    assert client.deleted == ["fixture"]


def test_sandbox_deletion_reports_a_conflict_that_outlasts_the_deadline(monkeypatch) -> None:
    conflict = DaytonaConflictError("Failed to remove sandbox: Sandbox state change in progress", status_code=409)

    class StuckSandbox:
        async def get(self, name):
            return SimpleNamespace(name=name)

        async def delete(self, sandbox):
            raise conflict

    async def short_wait(delay):
        await asyncio.sleep(0.01)

    monkeypatch.setattr("shellbox.backends.daytona.machine.INTERRUPT_TIMEOUT", 0.1)
    monkeypatch.setattr("shellbox.backends.daytona.machine.sleep", short_wait)

    with pytest.raises(DaytonaConflictError) as caught:
        asyncio.run(_delete_named_sandbox(StuckSandbox(), "fixture"))

    assert caught.value is conflict


@pytest.mark.parametrize("status_code", [None, HTTPStatus.CONFLICT])
def test_daytona_connection_and_delete_conflict_use_shared_retry_identity(status_code):
    reset = daytona_error_identity(DaytonaConnectionError("connection reset"), operation="create")
    assert reset.retry_disposition is RetryDisposition.TRANSIENT
    conflict = DaytonaConflictError("state change in progress", status_code=status_code)
    assert daytona_error_identity(conflict, operation="delete").retry_disposition is RetryDisposition.TRANSIENT
    expected = RetryDisposition.UNKNOWN if status_code is None else RetryDisposition.TRANSIENT
    assert daytona_error_identity(conflict, operation="create").retry_disposition is expected


@pytest.mark.parametrize(("error_code", "kept"), [("SANDBOX_LIMIT_EXCEEDED", True), ("see https://x/?t=1", False)])
def test_daytona_failure_keeps_safe_provider_diagnostics(error_code, kept):
    error = DaytonaError(
        "Failed: https://user:token@proxy.example/sandbox",
        status_code=HTTPStatus.SERVICE_UNAVAILABLE,
        headers={"Retry-After": "7"},
        error_code=error_code,
    )
    failure = daytona_operation_failure(error, operation="create", elapsed=1.5)
    assert failure.provider_status_code == 503
    assert failure.diagnostics == {
        "provider_sdk_call": "unknown",
        **({"provider_error_code": error_code} if kept else {}),
        "provider_rate_limits": {"retry-after": 7},
        "provider_operation": "create",
        "provider_elapsed": 1.5,
    }


def test_daytona_command_failure_records_its_request_sandbox_and_elapsed_time():
    response = SimpleNamespace(
        status=HTTPStatus.BAD_REQUEST,
        reason=HTTPStatus.BAD_REQUEST.phrase,
        data=b'{"message": "invalid request: https://user:token@proxy.example/"}',
        headers=CIMultiDictProxy(
            CIMultiDict({"Content-Type": "application/json", "X-Amz-Cf-Id": "RXAQv1E84dI0_3jiUm9j90Rov=="})
        ),
    )
    provider_error = _sdk_error(ToolboxApiException(http_resp=response))

    class Toolbox:
        async def exec(self, command, **kwargs):
            raise provider_error

    async def refresh_data(request_timeout=None):
        sandbox.state = SandboxState.STARTED

    sandbox = SimpleNamespace(
        id="sandbox-1", state=SandboxState.STARTING, process=Toolbox(), fs=LocalFiles(), refresh_data=refresh_data
    )

    async def scenario():
        machine = DaytonaMachine(sandbox, MachineSpec(RegistryImage("ubuntu:24.04"), workdir=""), AsyncExitStack())
        with pytest.raises(MachineOperationFailed) as caught:
            await machine.run(Command(("true",)))
        return caught.value.failure

    failure = asyncio.run(scenario())
    assert failure.provider_status_code == 400
    diagnostics = failure.diagnostics
    assert 0 <= diagnostics.pop("provider_elapsed") < 60
    # The state is the one Shellbox read while classifying the failure.
    assert diagnostics == {
        "provider_sdk_call": "unknown",
        "provider_request_id": "RXAQv1E84dI0_3jiUm9j90Rov==",
        "provider_operation": "run",
        "sandbox_id": "sandbox-1",
        "sandbox_state": "started",
    }
    assert "token" not in str(diagnostics)


def test_daytona_failure_ignores_request_id_from_an_implicitly_chained_error():
    try:
        try:
            raise DaytonaConflictError("sandbox already exists", headers={"X-Request-Id": "create-request"})
        except DaytonaConflictError:
            # A separate request can fail while the conflict is being handled.
            raise DaytonaError("startup probe failed")  # noqa: B904
    except DaytonaError as error:
        diagnostics = daytona_operation_failure(error, operation="start", elapsed=1).diagnostics

    assert "provider_request_id" not in diagnostics


@pytest.mark.parametrize("probe", ["setsid", "su --help"])
def test_daytona_status_less_startup_failure_records_its_sandbox_and_phase(probe):
    class FailedStartup(LocalProcess):
        async def exec(self, command, **kwargs):
            if probe in command:
                raise DaytonaError("Failed to execute command")
            return SimpleNamespace(exit_code=0, result="")

    client = LocalDaytona()
    client.sandbox.process = FailedStartup()
    spec = MachineSpec(RegistryImage("ubuntu:24.04"), required_command_user="nobody", network=NetworkPolicy.ALLOW)
    with pytest.raises(MachineOperationFailed) as caught:
        asyncio.run(DaytonaMachineFactory(lambda: client).create(spec))
    assert client.closed and client.deleted
    diagnostics = caught.value.failure.diagnostics
    assert diagnostics.keys() == {
        "provider_sdk_call",
        "provider_operation",
        "provider_elapsed",
        "sandbox_id",
        "sandbox_state",
    }
    assert (diagnostics["provider_operation"], diagnostics["sandbox_id"], diagnostics["sandbox_state"]) == (
        "start",
        "fixture",
        "started",
    )


@pytest.mark.parametrize(
    "status_code",
    [HTTPStatus.REQUEST_TIMEOUT, HTTPStatus.CONFLICT, HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.SERVICE_UNAVAILABLE],
)
def test_repeatable_daytona_requests_retry_shared_transient_statuses(status_code, no_retry_wait):
    attempts = 0

    async def request():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise DaytonaError("temporary failure", status_code=status_code)
        return "result"

    assert asyncio.run(retry_transient(request)) == "result"
    assert attempts == 2


@pytest.mark.parametrize(
    "failure",
    [
        DaytonaError("request failed", status_code=HTTPStatus.UNAUTHORIZED),
        DaytonaError("request failed", status_code=HTTPStatus.NOT_FOUND),
        DaytonaConnectionError("TLS connection failed"),
    ],
)
def test_repeatable_daytona_requests_stop_on_nontransient_failures(failure, no_retry_wait):
    if isinstance(failure, DaytonaConnectionError):
        failure.__cause__ = SSLCertVerificationError("certificate rejected")
    attempts = 0

    async def request():
        nonlocal attempts
        attempts += 1
        raise failure

    with pytest.raises(type(failure)) as caught:
        asyncio.run(retry_transient(request))
    assert caught.value is failure
    assert attempts == 1


def _cutoff_client() -> LocalDaytona:
    client = LocalDaytona()
    client.sandbox = NetworkSettingsSandbox(id="fixture", fs=LocalFiles(), process=LocalProcess(), network_updates=[])
    return client


def _cutoff_spec(tmp_path: Path) -> MachineSpec:
    return MachineSpec(
        source=RegistryImage("ubuntu:24.04"),
        workdir=str(tmp_path),
        network=NetworkPolicy.ALLOW,
        capabilities=MachineCapability.NETWORK | MachineCapability.NETWORK_CUTOFF,
        offline_after_setup=True,
    )


def test_daytona_matches_a_machine_that_goes_offline_after_setup(tmp_path):
    spec = _cutoff_spec(tmp_path)
    assert DaytonaMachineFactory(lambda: LocalDaytona()).matches(spec)
    assert not matches_execution_requirements(spec, capabilities=LINUX_PROCESS_CAPABILITIES)


def test_a_machine_that_cannot_cut_its_network_refuses_to_go_offline():
    class Offline(Machine):
        async def run(self, command: Command) -> Result:
            raise AssertionError("not run")

        async def upload(self, source: Path, target: str) -> None:
            raise AssertionError("not run")

        async def download(self, source: str, target: Path) -> None:
            raise AssertionError("not run")

        async def close(self) -> None:
            pass

    with pytest.raises(UnsupportedMachineSpec):
        asyncio.run(Offline().block_network())


@pytest.mark.requires_host_setsid
def test_daytona_blocks_egress_and_proves_it_from_inside(tmp_path):
    async def scenario():
        client = _cutoff_client()
        machine = await DaytonaMachineFactory(lambda: client).create(_cutoff_spec(tmp_path))
        try:
            await finish_setup(machine, machine.spec)
        finally:
            await machine.close()
        return client.sandbox.network_updates

    assert asyncio.run(scenario()) == [dict(daytona_machine.OFFLINE_NETWORK)]


@pytest.mark.requires_host_setsid
def test_daytona_cut_that_leaves_egress_open_fails_the_machine(tmp_path, monkeypatch):
    async def scenario():
        server = await asyncio.start_server(lambda _reader, writer: writer.close(), "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(daytona_machine, "EGRESS_PROBE_TARGETS", (("127.0.0.1", port),))
        monkeypatch.setattr(daytona_machine, "CUTOFF_TIMEOUT", 0.0)
        client = _cutoff_client()
        machine = await DaytonaMachineFactory(lambda: client).create(_cutoff_spec(tmp_path))
        try:
            with pytest.raises(MachineOperationFailed, match="has egress although"):
                await machine.block_network()
        finally:
            await machine.close()
            server.close()

    asyncio.run(scenario())


@pytest.mark.requires_host_setsid
def test_daytona_cut_whose_probe_cannot_run_fails_the_machine(tmp_path):
    async def scenario():
        client = _cutoff_client()
        machine = await DaytonaMachineFactory(lambda: client).create(_cutoff_spec(tmp_path))

        async def no_dev_tcp(_command, **_kwargs):
            return SimpleNamespace(exit_code=0, result="NO_PROBE\n")

        client.sandbox.process.exec = no_dev_tcp
        try:
            with pytest.raises(MachineOperationFailed, match="NO_PROBE"):
                await machine.block_network()
        finally:
            await machine.close()

    asyncio.run(scenario())


def test_startup_command_fails_promptly_instead_of_retrying_until_the_episode_deadline(monkeypatch) -> None:
    """An unreachable sandbox must hand the attempt back instead of retrying forever."""
    attempts = {"count": 0}

    class Unreachable:
        id = "sandbox-unreachable"

        class process:
            @staticmethod
            async def exec(*_args, **_kwargs):
                attempts["count"] += 1
                raise DaytonaConnectionError("connection reset by peer")

    async def no_wait(_delay):
        await asyncio.sleep(0)

    monkeypatch.setattr("shellbox.backends.daytona.machine.sleep", no_wait)
    monkeypatch.setattr("shellbox.backends.daytona.machine.STARTUP_RETRY_BUDGET_SECONDS", 0.05)

    with pytest.raises(ConnectionError) as caught:
        asyncio.run(_startup_command(Unreachable(), "true"))

    assert "did not answer its startup command" in str(caught.value)
    assert attempts["count"] >= 1
