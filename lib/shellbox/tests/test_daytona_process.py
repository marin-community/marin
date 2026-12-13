# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Real child pipes behind Daytona's text-only session API boundary."""

import asyncio
import json
import os
import signal
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("daytona")

from daytona import DaytonaError, DaytonaNotFoundError, DaytonaTimeoutError, SandboxState
from shellbox.backends.daytona.machine import DaytonaMachine
from shellbox.backends.daytona.process import RECONNECT_RETRIES
from shellbox.http_service import HttpResponse, serve_http
from shellbox.image import RegistryImage
from shellbox.machine import Command, MachineSpec, MachineTerminated
from shellbox.process_framing import EXIT, PAD, STDERR, STDOUT, encode_frame


class SessionAPI:
    def __init__(self):
        self.sessions = {}
        self.children = []
        self.requests = []
        self.hold = None
        self.accepted = asyncio.Event()
        self.release = asyncio.Event()
        self.deleting = asyncio.Event()
        self.delete_release = asyncio.Event()
        self.delete_release.set()
        self.corrupt_output = None
        self.input_failure = None
        self.withheld_tail = 0
        self.leaked_marker = b""

    async def create_session(self, name, request_timeout):
        self.sessions[name] = None
        if self.hold == "create":
            self.accepted.set()
            await self.release.wait()

    async def execute_session_command(self, name, request, timeout):
        self.requests.append(request)
        process = await asyncio.create_subprocess_shell(
            request.command,
            env={"PATH": os.defpath, "HOME": "/tmp"},
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        self.sessions[name] = process
        self.children.append(process)
        if self.hold == "execute":
            self.accepted.set()
            await self.release.wait()
        return SimpleNamespace(cmd_id="command")

    async def get_session_command_logs_async(self, name, command, stdout, stderr):
        process = self.sessions[name]
        if self.corrupt_output is not None:
            await stdout(self.corrupt_output)
            return

        async def pump(pipe, callback):
            # Daytona's SDK may withhold the last bytes of output until more
            # arrives, and may pass a stream-marker byte through after a line.
            pending = b""
            while data := await pipe.read(337):
                pending += data.replace(b"\n", b"\n" + self.leaked_marker)
                cut = max(len(pending) - self.withheld_tail, 0)
                if cut:
                    await callback(pending[:cut].decode("ascii"))
                    pending = pending[cut:]
            if pending:
                await callback(pending.decode("ascii"))

        await asyncio.gather(pump(process.stdout, stdout), pump(process.stderr, stderr))
        await process.wait()

    async def get_session_command(self, name, command, request_timeout):
        return SimpleNamespace(exit_code=self.sessions[name].returncode)

    async def send_session_command_input(self, name, command, data, request_timeout):
        if self.input_failure is not None:
            raise self.input_failure
        process = self.sessions[name]
        process.stdin.write(data.encode("ascii"))
        await process.stdin.drain()

    async def delete_session(self, name, request_timeout):
        self.deleting.set()
        await self.delete_release.wait()
        if name not in self.sessions:
            raise DaytonaNotFoundError("Session is absent", status_code=404)
        process = self.sessions.pop(name)
        if process is None:
            return
        # The provider API owns every process in its session, including child
        # process groups. Reproduce that ownership with real Linux processes.
        pending, descendants = [process.pid], []
        while pending:
            pid = pending.pop()
            try:
                # Freeze before enumerating: the shell/bridge may otherwise fork
                # between this snapshot and its kill, retaining the output pipes.
                os.kill(pid, signal.SIGSTOP)
                while True:
                    state = next(
                        row.split()[1]
                        for row in Path(f"/proc/{pid}/status").read_text().splitlines()
                        if row.startswith("State:")
                    )
                    if state in {"T", "t", "Z", "X"}:
                        break
                    # Yield until the kernel has delivered SIGSTOP, rather than
                    # guessing a duration during which the child can still fork.
                    await asyncio.sleep(0)
                descendants.append(pid)
                pending.extend(map(int, Path(f"/proc/{pid}/task/{pid}/children").read_text().split()))
            except (FileNotFoundError, ProcessLookupError):
                pass
        for pid in reversed(descendants):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        await process.wait()

    async def close(self):
        self.release.set()
        self.delete_release.set()
        for name in tuple(self.sessions):
            await self.delete_session(name, 10)


@pytest.fixture
def session_machine(tmp_path):
    api = SessionAPI()
    resources = AsyncExitStack()
    resources.push_async_callback(api.close)
    machine = DaytonaMachine(
        SimpleNamespace(process=api, id="fixture-sandbox"),
        MachineSpec(RegistryImage("fixture"), workdir=str(tmp_path), env={"TAG": "spec"}),
        resources,
    )
    return machine, api


async def output(session):
    result = bytearray()
    while chunk := await session.read(7919):
        result.extend(chunk)
    return bytes(result)


@pytest.mark.requires_linux_process_api
def test_daytona_process_preserves_binary_pipes_defaults_and_bounded_stderr(session_machine, tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "host-only-canary")
    directory = tmp_path / "command-directory"
    directory.mkdir()
    data = bytes(range(256)) * 8192
    script = """import json, os, sys
sys.stderr.buffer.write(bytes(range(256)) * 1024)
sys.stderr.buffer.flush()
print(json.dumps([os.getcwd(), os.environ['TAG'], os.environ.get('AWS_SECRET_ACCESS_KEY')]), flush=True)
data = sys.stdin.buffer.read(int(sys.argv[1]))
sys.stdout.buffer.write(data[::-1])
sys.stdout.buffer.flush()
sys.exit(7)
"""

    async def scenario():
        machine, api = session_machine
        try:
            session = await machine.open_process(
                Command(
                    (sys.executable, "-c", script, str(len(data))),
                    cwd=str(directory),
                    env={"TAG": "command"},
                    output_limit_bytes=37,
                )
            )
            received = asyncio.create_task(output(session))
            await session.write(data)
            header, body = (await asyncio.wait_for(received, 10)).split(b"\n", 1)
            assert json.loads(header) == [str(directory), "command", None]
            assert body == data[::-1]
            assert await session.wait() == 7
            assert session.stderr == bytes(range(37))
            await session.close()
            assert not api.sessions
            assert len(api.requests) == 1 and api.requests[0].suppress_input_echo is True
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.requires_linux_process_api
def test_daytona_process_survives_withheld_tails_and_leaked_stream_markers(session_machine):
    script = "import sys; print('request', flush=True); print(sys.stdin.readline().upper(), end='', flush=True)"

    async def scenario():
        machine, api = session_machine
        api.withheld_tail = 2
        api.leaked_marker = b"\x01"
        try:
            session = await machine.open_process(Command((sys.executable, "-c", script)))
            line = b""
            while not line.endswith(b"\n"):
                line += await asyncio.wait_for(session.read(), 5)
            assert line == b"request\n"
            await session.write(b"reply\n")
            assert await asyncio.wait_for(output(session), 5) == b"REPLY\n"
            assert await session.wait() == 0
            await session.close()
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.requires_linux_process_api
def test_daytona_http_capability_uses_one_persistent_provider_session(session_machine, unused_tcp_port):
    async def scenario():
        machine, api = session_machine
        blocked, release = asyncio.Event(), asyncio.Event()

        async def handler(request):
            assert request.method == "POST"
            if request.path == "/blocked":
                blocked.set()
                await release.wait()
            else:
                assert request.path == "/binary"
            return HttpResponse(201, request.body[::-1], "application/octet-stream")

        try:
            async with (
                asyncio.TaskGroup() as service_tasks,
                serve_http(machine, handler, task_group=service_tasks, port=unused_tcp_port) as endpoint,
            ):
                async with httpx.AsyncClient(trust_env=False) as client:
                    slow = asyncio.create_task(client.post(endpoint + "/blocked", content=b"slow"))
                    try:
                        await asyncio.wait_for(blocked.wait(), 5)
                        for body in (b"\0\xff\xfe", bytes(range(256)) * 1024):
                            response = await client.post(endpoint + "/binary", content=body)
                            assert (response.status_code, response.content) == (201, body[::-1])
                        release.set()
                        assert (await slow).content == b"wols"
                    finally:
                        release.set()
                        if not slow.done():
                            slow.cancel()
                        await asyncio.gather(slow, return_exceptions=True)
            assert len(api.requests) == 1
            assert not api.sessions
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("stage", ["create", "execute"])
@pytest.mark.requires_linux_process_api
def test_daytona_process_cancelled_acquisition_reclaims_accepted_session(session_machine, stage):
    async def scenario():
        machine, api = session_machine
        api.hold = stage
        api.delete_release.clear()
        opening = asyncio.create_task(
            machine.open_process(Command((sys.executable, "-c", "import signal; signal.pause()")))
        )
        try:
            await asyncio.wait_for(api.accepted.wait(), 5)
            opening.cancel()
            api.release.set()
            await asyncio.wait_for(api.deleting.wait(), 5)
            opening.cancel()
            api.delete_release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(opening, 5)
            assert not api.sessions
            assert all(child.returncode is not None for child in api.children)
        finally:
            api.release.set()
            api.delete_release.set()
            await asyncio.gather(opening, return_exceptions=True)
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.requires_linux_process_api
def test_daytona_process_cancelled_close_still_terminates_real_child(session_machine):
    async def scenario():
        machine, api = session_machine
        try:
            session = await machine.open_process(Command((sys.executable, "-c", "import signal; signal.pause()")))
            api.delete_release.clear()
            closing = asyncio.create_task(session.close())
            await asyncio.wait_for(api.deleting.wait(), 5)
            closing.cancel()
            api.delete_release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(closing, 5)
            assert not api.sessions
            assert all(child.returncode is not None for child in api.children)
        finally:
            api.delete_release.set()
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.requires_linux_process_api
def test_daytona_machine_close_reclaims_active_process_and_releases_reader(session_machine):
    async def scenario():
        machine, api = session_machine
        session = await machine.open_process(Command((sys.executable, "-c", "import signal; signal.pause()")))
        reading = asyncio.create_task(session.read())
        try:
            await machine.close()
            assert await asyncio.wait_for(reading, 5) == b""
            assert not api.sessions
            assert all(child.returncode is not None for child in api.children)
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "wire,expected", [("D!\n", ValueError), ("D" + "A" * 200000, ValueError), ("", ConnectionError)]
)
@pytest.mark.requires_linux_process_api
def test_daytona_process_rejects_corrupt_or_truncated_provider_stream_and_stops_child(session_machine, wire, expected):
    async def scenario():
        machine, api = session_machine
        api.corrupt_output = wire
        try:
            session = await machine.open_process(Command((sys.executable, "-c", "import signal; signal.pause()")))
            # A stream that ends before the exit frame is a lost connection, which callers retry.
            with pytest.raises(expected):
                await asyncio.wait_for(session.read(), 5)
            await session.close()
            assert not api.sessions
            assert all(child.returncode is not None for child in api.children)
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.requires_linux_process_api
def test_daytona_process_reports_a_provider_timeout_on_input_as_a_lost_connection(session_machine):
    async def scenario():
        machine, api = session_machine
        try:
            session = await machine.open_process(Command((sys.executable, "-c", "import signal; signal.pause()")))
            api.input_failure = DaytonaTimeoutError("Failed to send session command input")
            # Callers retry a lost connection; the SDK's own timeout type is not a TimeoutError.
            with pytest.raises(ConnectionError):
                await session.write(b"request\n")
            await session.close()
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("exit_code", "expected"),
    [(127, RuntimeError), (0, ConnectionError), (137, ConnectionError), (None, ConnectionError)],
    ids=["no-python", "stream-lost-its-tail", "killed", "still-running"],
)
def test_daytona_process_stream_without_an_exit_frame_is_a_lost_connection_unless_the_bridge_failed(exit_code, expected):
    class EndedStream:
        async def create_session(self, name, request_timeout):
            pass

        async def execute_session_command(self, name, request, timeout):
            return SimpleNamespace(cmd_id="command")

        async def get_session_command_logs_async(self, name, command, stdout, stderr):
            pass

        async def get_session_command(self, name, command, request_timeout):
            return SimpleNamespace(exit_code=exit_code)

        async def delete_session(self, name, request_timeout):
            pass

    async def scenario():
        machine = DaytonaMachine(
            SimpleNamespace(process=EndedStream(), id="fixture-sandbox"),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        with pytest.raises(expected):
            await asyncio.wait_for(session.read(), 5)
        await machine.close()

    asyncio.run(scenario())


class _ReplayProcessAPI:
    """Simulates Daytona's log-file websocket: each call replays from byte 0 then optionally disconnects."""

    def __init__(self, attempts: list[tuple[str, str, Exception | None]], *, exit_code: int | None = None):
        self._attempts = attempts
        self._exit_code = exit_code
        self.log_calls = 0

    async def create_session(self, name, request_timeout):
        pass

    async def execute_session_command(self, name, request, timeout):
        return SimpleNamespace(cmd_id="command")

    async def get_session_command_logs_async(self, name, command, stdout, stderr):
        index = min(self.log_calls, len(self._attempts) - 1)
        self.log_calls += 1
        out_text, err_text, error = self._attempts[index]
        if err_text:
            await stderr(err_text)
        if out_text:
            await stdout(out_text)
        if error is not None:
            raise error

    async def get_session_command(self, name, command, request_timeout):
        return SimpleNamespace(exit_code=self._exit_code)

    async def delete_session(self, name, request_timeout):
        pass


def _replay_sandbox(process: _ReplayProcessAPI, *, state: SandboxState = SandboxState.STARTED):
    async def refresh_data(request_timeout=None):
        pass

    return SimpleNamespace(process=process, id="fixture-sandbox", state=state, refresh_data=refresh_data)


def test_daytona_process_reconnects_after_ws_1006_and_deduplicates_replayed_frames():
    frame1 = (encode_frame(STDOUT, b"hello ") + encode_frame(PAD, b"")).decode("ascii")
    frame2 = (encode_frame(STDERR, b"warn\n") + encode_frame(STDOUT, b"world")).decode("ascii")
    exit_frame = encode_frame(EXIT, b"7").decode("ascii")
    ws_1006 = DaytonaError("Failed to get session command logs: WebSocket closed unexpectedly (close code 1006)")

    # First websocket drops mid-line inside frame2 after delivering frame1 and pre-bridge stderr.
    cut = len(frame1) + len(frame2) // 2
    api = _ReplayProcessAPI(
        [
            ((frame1 + frame2)[:cut], "boot\n", ws_1006),
            (frame1 + frame2 + exit_frame, "boot\n", None),
        ]
    )

    async def scenario():
        machine = DaytonaMachine(
            _replay_sandbox(api),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        assert await asyncio.wait_for(output(session), 5) == b"hello world"
        assert await asyncio.wait_for(session.wait(), 5) == 7
        assert session.stderr == b"boot\nwarn\n"
        assert api.log_calls == 2
        await machine.close()

    asyncio.run(scenario())


def test_daytona_process_survives_more_disconnects_than_retry_limit_when_progressing():
    ws_1006 = DaytonaError("Failed to get session command logs: WebSocket closed unexpectedly (close code 1006)")
    chunks = [f"part-{i};".encode() for i in range(RECONNECT_RETRIES + 3)]
    frames = [encode_frame(STDOUT, chunk).decode("ascii") for chunk in chunks]
    exit_frame = encode_frame(EXIT, b"0").decode("ascii")

    attempts: list[tuple[str, str, Exception | None]] = []
    prefix = ""
    for frame in frames:
        prefix += frame
        attempts.append((prefix, "", ws_1006))
    attempts.append((prefix + exit_frame, "", None))
    api = _ReplayProcessAPI(attempts)

    async def scenario():
        machine = DaytonaMachine(
            _replay_sandbox(api),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        assert await asyncio.wait_for(output(session), 5) == b"".join(chunks)
        assert await asyncio.wait_for(session.wait(), 5) == 0
        assert api.log_calls == len(attempts)
        await machine.close()

    asyncio.run(scenario())


def test_daytona_process_recovers_truncated_eof_tail_and_ignores_1006_after_exit_frame():
    frame1 = encode_frame(STDOUT, b"done").decode("ascii")
    exit_frame = encode_frame(EXIT, b"0").decode("ascii")
    ws_1006 = DaytonaError("Failed to get session command logs: WebSocket closed unexpectedly (close code 1006)")

    async def scenario():
        # Clean early EOF without exit frame replays full log on reconnect.
        eof_api = _ReplayProcessAPI([(frame1, "", None), (frame1 + exit_frame, "", None)], exit_code=0)
        eof_machine = DaytonaMachine(
            _replay_sandbox(eof_api),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await eof_machine.open_process(Command(("true",)))
        assert await asyncio.wait_for(output(session), 5) == b"done"
        assert await asyncio.wait_for(session.wait(), 5) == 0
        assert eof_api.log_calls == 2
        await eof_machine.close()

        # Close code 1006 arriving after the EXIT frame completes cleanly without reconnecting.
        late_api = _ReplayProcessAPI([(frame1 + exit_frame, "", ws_1006)])
        late_machine = DaytonaMachine(
            _replay_sandbox(late_api),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await late_machine.open_process(Command(("true",)))
        assert await asyncio.wait_for(output(session), 5) == b"done"
        assert await asyncio.wait_for(session.wait(), 5) == 0
        assert late_api.log_calls == 1
        await late_machine.close()

    asyncio.run(scenario())


def test_daytona_process_stops_reconnecting_on_persistent_disconnect_or_stopped_sandbox():
    ws_1006 = DaytonaError("Failed to get session command logs: WebSocket closed unexpectedly (close code 1006)")

    async def scenario():
        flaky_api = _ReplayProcessAPI([("", "", ws_1006)])
        flaky_machine = DaytonaMachine(
            _replay_sandbox(flaky_api, state=SandboxState.STARTED),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await flaky_machine.open_process(Command(("true",)))
        with pytest.raises(ConnectionError, match="1006"):
            await asyncio.wait_for(session.read(), 5)
        assert flaky_api.log_calls == RECONNECT_RETRIES + 1
        await flaky_machine.close()

        stopped_api = _ReplayProcessAPI([("", "", ws_1006)])
        stopped_machine = DaytonaMachine(
            _replay_sandbox(stopped_api, state=SandboxState.STOPPED),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await stopped_machine.open_process(Command(("true",)))
        with pytest.raises(MachineTerminated):
            await asyncio.wait_for(session.read(), 5)
        assert stopped_api.log_calls == 1
        await stopped_machine.close()

    asyncio.run(scenario())
