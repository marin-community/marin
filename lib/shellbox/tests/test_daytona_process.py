# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Real child pipes behind Daytona's text-only session API boundary."""

import asyncio
import base64
import json
import os
import signal
import sys
import time
from collections.abc import Callable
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
from shellbox.process_framing import EXIT, PAD, STDERR, STDIN, STDOUT, encode_frame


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


@pytest.mark.requires_linux_process_api
def test_daytona_bridge_writes_heartbeats_while_its_child_is_silent():
    # The child writes nothing until it reads a line. The bridge runs as its own process, with a shorter interval.
    child = (sys.executable, "-c", "import sys; sys.stdin.readline()")
    config = base64.b64encode(json.dumps({"argv": child, "cwd": "/", "environment": {}}).encode()).decode()
    run_bridge = "import shellbox.backends.daytona.bridge as bridge; bridge.HEARTBEAT_INTERVAL = 0.05; bridge.main()"
    pad = encode_frame(PAD, b"")

    async def scenario():
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c", run_bridge, config, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
        )
        heartbeats = [await asyncio.wait_for(process.stdout.readline(), 5) for _ in range(4)]
        assert heartbeats == [pad] * 4
        process.stdin.write(encode_frame(STDIN, b"\n"))
        await process.stdin.drain()
        rest = (await asyncio.wait_for(process.stdout.read(), 5)).splitlines(keepends=True)
        # Heartbeats stop before the exit frame, which ends the stream with its trailer.
        assert set(rest[:-2]) <= {pad}
        assert rest[-2:] == [encode_frame(EXIT, b"0"), pad]
        assert await process.wait() == 0

    asyncio.run(scenario())


@pytest.fixture
def fast_reconnect_sleep(monkeypatch):
    real_sleep = asyncio.sleep

    async def no_sleep(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("shellbox.backends.daytona.process.asyncio.sleep", no_sleep)


@pytest.fixture
def advance_loop_clock(monkeypatch) -> Callable[[float], None]:
    """Stop the event loop's clock, so a deadline passes only when the test advances it, however slow the runner."""
    now = time.monotonic()
    monkeypatch.setattr(asyncio.BaseEventLoop, "time", lambda _loop: now)

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    return advance


class _ReplayProcessAPI:
    """Simulates Daytona's log-file websocket: each call replays from byte 0 then optionally disconnects."""

    def __init__(
        self,
        attempts: list[tuple[list[str] | str, list[str] | str, Exception | None]],
        *,
        exit_code: int | None = None,
        wrap_callback_errors: bool = False,
    ):
        self._attempts = attempts
        self._exit_code = exit_code
        self._wrap_callback_errors = wrap_callback_errors
        self.log_calls = 0

    async def create_session(self, name, request_timeout):
        pass

    async def execute_session_command(self, name, request, timeout):
        return SimpleNamespace(cmd_id="command")

    async def get_session_command_logs_async(self, name, command, stdout, stderr):
        index = min(self.log_calls, len(self._attempts) - 1)
        self.log_calls += 1
        out_chunks, err_chunks, error = self._attempts[index]
        try:
            for chunk in (err_chunks,) if isinstance(err_chunks, str) else err_chunks:
                if chunk:
                    await stderr(chunk)
            for chunk in (out_chunks,) if isinstance(out_chunks, str) else out_chunks:
                if chunk:
                    await stdout(chunk)
        except Exception as callback_error:
            if self._wrap_callback_errors:
                raise DaytonaError(f"Failed to get session command logs: {callback_error}") from callback_error
            raise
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


@pytest.mark.parametrize(
    ("exit_code", "expected", "expected_calls"),
    [
        (127, RuntimeError, 1),
        (0, ConnectionError, RECONNECT_RETRIES + 1),
        (137, ConnectionError, RECONNECT_RETRIES + 1),
        (None, ConnectionError, RECONNECT_RETRIES + 1),
    ],
    ids=["no-python", "stream-lost-its-tail", "killed", "still-running"],
)
def test_daytona_process_stream_without_an_exit_frame_is_a_lost_connection_unless_the_bridge_failed(
    fast_reconnect_sleep, exit_code, expected, expected_calls
):
    api = _ReplayProcessAPI([("", "", None)], exit_code=exit_code)

    async def scenario():
        machine = DaytonaMachine(
            _replay_sandbox(api),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        with pytest.raises(expected):
            await asyncio.wait_for(session.read(), 5)
        assert api.log_calls == expected_calls
        await machine.close()

    asyncio.run(scenario())


def test_daytona_process_reconnects_after_ws_1006_and_deduplicates_replayed_frames(fast_reconnect_sleep):
    hello = encode_frame(STDOUT, b"hello ").decode("ascii")
    pad = encode_frame(PAD, b"").decode("ascii")
    warn = encode_frame(STDERR, b"warn\n").decode("ascii")
    world = encode_frame(STDOUT, b"world").decode("ascii")
    exit_frame = encode_frame(EXIT, b"7").decode("ascii")
    ws_1006 = DaytonaError("Failed to get session command logs: WebSocket closed unexpectedly (close code 1006)")

    # First websocket drops inside the single `world` frame and inside a pre-bridge stderr line.
    full_out = hello + pad + warn + world + exit_frame
    cut = len(hello + pad + warn) + len(world) // 2
    api = _ReplayProcessAPI(
        [
            (full_out[:cut], "boot\npart", ws_1006),
            # Replayed with different chunk boundaries.
            ([full_out[:5], full_out[5:17], full_out[17:]], ["bo", "ot\npartial\n"], None),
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
        assert session.stderr == b"boot\nwarn\npartial\n"
        assert api.log_calls == 2
        await machine.close()

    asyncio.run(scenario())


def test_daytona_process_recovers_clean_eof_mid_frame(fast_reconnect_sleep):
    hello = encode_frame(STDOUT, b"hello ").decode("ascii")
    world = encode_frame(STDOUT, b"world").decode("ascii")
    exit_frame = encode_frame(EXIT, b"0").decode("ascii")

    cut = len(hello) + len(world) // 2
    api = _ReplayProcessAPI(
        [
            ((hello + world)[:cut], "boot\npar", None),
            (hello + world + exit_frame, "boot\npart\n", None),
        ],
        exit_code=0,
    )

    async def scenario():
        machine = DaytonaMachine(
            _replay_sandbox(api),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        assert await asyncio.wait_for(output(session), 5) == b"hello world"
        assert await asyncio.wait_for(session.wait(), 5) == 0
        assert session.stderr == b"boot\npart\n"
        assert api.log_calls == 2
        await machine.close()

    asyncio.run(scenario())


def test_daytona_process_ignores_ws_1006_after_exit_frame(fast_reconnect_sleep):
    frame1 = encode_frame(STDOUT, b"done").decode("ascii")
    exit_frame = encode_frame(EXIT, b"0").decode("ascii")
    ws_1006 = DaytonaError("Failed to get session command logs: WebSocket closed unexpectedly (close code 1006)")
    api = _ReplayProcessAPI([(frame1 + exit_frame, "", ws_1006)])

    async def scenario():
        machine = DaytonaMachine(
            _replay_sandbox(api),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        assert await asyncio.wait_for(output(session), 5) == b"done"
        assert await asyncio.wait_for(session.wait(), 5) == 0
        assert api.log_calls == 1
        await machine.close()

    asyncio.run(scenario())


def test_daytona_process_survives_more_disconnects_than_retry_limit_when_progressing(fast_reconnect_sleep):
    ws_1006 = DaytonaError("Failed to get session command logs: WebSocket closed unexpectedly (close code 1006)")
    chunks = [f"part-{i};".encode() for i in range(RECONNECT_RETRIES + 3)]
    frames = [encode_frame(STDOUT, chunk).decode("ascii") for chunk in chunks]
    exit_frame = encode_frame(EXIT, b"0").decode("ascii")

    attempts: list[tuple[list[str] | str, list[str] | str, Exception | None]] = []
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


def test_daytona_process_stops_reconnecting_on_persistent_disconnect(fast_reconnect_sleep):
    ws_1006 = DaytonaError("Failed to get session command logs: WebSocket closed unexpectedly (close code 1006)")
    api = _ReplayProcessAPI([("", "", ws_1006)])

    async def scenario():
        machine = DaytonaMachine(
            _replay_sandbox(api, state=SandboxState.STARTED),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(session.read(), 5)
        assert api.log_calls == RECONNECT_RETRIES + 1
        await machine.close()

    asyncio.run(scenario())


def test_daytona_process_reconnected_stream_that_falls_silent_is_a_lost_connection(
    fast_reconnect_sleep, advance_loop_clock, monkeypatch
):
    monkeypatch.setattr("shellbox.backends.daytona.process.STREAM_SILENCE_TIMEOUT", 0.2)
    request = encode_frame(STDOUT, b"request-1\n").decode("ascii")
    pad = encode_frame(PAD, b"").decode("ascii")
    ws_1006 = DaytonaError("Failed to get session command logs: WebSocket closed unexpectedly (close code 1006)")

    class SilentReconnectAPI(_ReplayProcessAPI):
        """After the first drop, each websocket replays the log and then stays open without carrying data."""

        async def get_session_command_logs_async(self, name, command, stdout, stderr):
            await super().get_session_command_logs_async(name, command, stdout, stderr)
            advance_loop_clock(0.2)
            try:
                await asyncio.Event().wait()
            finally:
                # The SDK flushes the bytes it withheld, here the last frame's trailer, when it is cancelled.
                await stdout(pad)

    api = SilentReconnectAPI([(request + pad, "", ws_1006), (request, "", None)])

    async def scenario():
        machine = DaytonaMachine(
            _replay_sandbox(api),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        assert await asyncio.wait_for(session.read(), 5) == b"request-1\n"
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(session.read(), 5)
        assert api.log_calls == RECONNECT_RETRIES + 1
        await machine.close()

    asyncio.run(scenario())


def test_daytona_process_stream_carrying_only_heartbeats_is_not_cut(
    fast_reconnect_sleep, advance_loop_clock, monkeypatch
):
    monkeypatch.setattr("shellbox.backends.daytona.process.STREAM_SILENCE_TIMEOUT", 0.5)
    pad = encode_frame(PAD, b"").decode("ascii")
    reply = encode_frame(STDOUT, b"reply\n").decode("ascii") + pad
    exit_frame = encode_frame(EXIT, b"0").decode("ascii") + pad

    class HeartbeatAPI(_ReplayProcessAPI):
        """A silent child: the bridge's heartbeats arrive for three silence bounds before the child answers."""

        async def get_session_command_logs_async(self, name, command, stdout, stderr):
            self.log_calls += 1
            for _ in range(30):
                await stdout(pad * 2)
                advance_loop_clock(0.05)
                # Yield to the loop, which would end the stream here if the heartbeat had not moved its deadline.
                await asyncio.sleep(0)
            await stdout(reply + exit_frame)

    api = HeartbeatAPI([])

    async def scenario():
        machine = DaytonaMachine(
            _replay_sandbox(api),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        assert await asyncio.wait_for(output(session), 5) == b"reply\n"
        assert await asyncio.wait_for(session.wait(), 5) == 0
        assert api.log_calls == 1
        await machine.close()

    asyncio.run(scenario())


def test_daytona_process_reader_that_falls_behind_does_not_cut_the_stream(
    fast_reconnect_sleep, advance_loop_clock, monkeypatch
):
    monkeypatch.setattr("shellbox.backends.daytona.process.STREAM_SILENCE_TIMEOUT", 0.2)
    pad = encode_frame(PAD, b"").decode("ascii")
    # Four full frames, twice the session's output buffer, so delivery waits for the reader.
    data = bytes(range(256)) * 1024
    frames = [
        encode_frame(STDOUT, data[offset : offset + 65536]).decode("ascii") for offset in range(0, len(data), 65536)
    ]
    delivering = asyncio.Event()

    class BackpressureAPI(_ReplayProcessAPI):
        async def get_session_command_logs_async(self, name, command, stdout, stderr):
            async def deliver(text: str) -> None:
                delivering.set()
                await stdout(text)

            await super().get_session_command_logs_async(name, command, deliver, stderr)

    api = BackpressureAPI(
        [("".join(frame + pad for frame in frames) + encode_frame(EXIT, b"0").decode("ascii"), "", None)]
    )

    async def scenario():
        machine = DaytonaMachine(
            _replay_sandbox(api),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        await asyncio.wait_for(delivering.wait(), 5)
        # The provider now waits on the reader inside its callback; the reader stays away for five silence bounds.
        advance_loop_clock(1)
        await asyncio.sleep(0)
        assert await asyncio.wait_for(output(session), 5) == data
        assert await asyncio.wait_for(session.wait(), 5) == 0
        assert api.log_calls == 1
        await machine.close()

    asyncio.run(scenario())


def test_daytona_process_does_not_reconnect_when_sandbox_stopped(fast_reconnect_sleep):
    ws_1006 = DaytonaError("Failed to get session command logs: WebSocket closed unexpectedly (close code 1006)")
    api = _ReplayProcessAPI([("", "", ws_1006)])

    async def scenario():
        machine = DaytonaMachine(
            _replay_sandbox(api, state=SandboxState.STOPPED),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        with pytest.raises(MachineTerminated):
            await asyncio.wait_for(session.read(), 5)
        assert api.log_calls == 1
        await machine.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "wire",
    [
        encode_frame(EXIT, b"0").decode("ascii") + encode_frame(STDOUT, b"trailing").decode("ascii"),
        encode_frame(b"Z", b"bad").decode("ascii") + encode_frame(EXIT, b"0").decode("ascii"),
    ],
    ids=["output-after-exit", "unknown-frame-kind"],
)
def test_daytona_process_preserves_sdk_wrapped_callback_errors_without_retrying(fast_reconnect_sleep, wire):
    api = _ReplayProcessAPI([(wire, "", None)], wrap_callback_errors=True)

    async def scenario():
        machine = DaytonaMachine(
            _replay_sandbox(api),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        with pytest.raises(ValueError):
            await asyncio.wait_for(output(session), 5)
            await asyncio.wait_for(session.wait(), 5)
        assert api.log_calls == 1
        await machine.close()

    asyncio.run(scenario())


def test_daytona_process_rejects_divergent_log_replay(fast_reconnect_sleep):
    frame1 = encode_frame(STDOUT, b"first").decode("ascii")
    different = encode_frame(STDOUT, b"different").decode("ascii")
    exit_frame = encode_frame(EXIT, b"0").decode("ascii")
    ws_1006 = DaytonaError("Failed to get session command logs: WebSocket closed unexpectedly (close code 1006)")
    api = _ReplayProcessAPI(
        [(frame1, "", ws_1006), (different + exit_frame, "", None)],
        wrap_callback_errors=True,
    )

    async def scenario():
        machine = DaytonaMachine(
            _replay_sandbox(api),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        with pytest.raises(RuntimeError, match="diverged"):
            await asyncio.wait_for(output(session), 5)
        assert api.log_calls == 2
        await machine.close()

    asyncio.run(scenario())


def test_daytona_process_close_during_backoff_does_not_reopen_stream(monkeypatch):
    sleeping, release_sleep = asyncio.Event(), asyncio.Event()
    deleting, release_delete = asyncio.Event(), asyncio.Event()
    reopened = False

    async def gated_sleep(_delay: float) -> None:
        sleeping.set()
        await release_sleep.wait()

    monkeypatch.setattr("shellbox.backends.daytona.process.asyncio.sleep", gated_sleep)
    ws_1006 = DaytonaError("Failed to get session command logs: WebSocket closed unexpectedly (close code 1006)")

    class DeletingAPI(_ReplayProcessAPI):
        async def get_session_command_logs_async(self, name, command, stdout, stderr):
            nonlocal reopened
            if deleting.is_set():
                reopened = True
            await super().get_session_command_logs_async(name, command, stdout, stderr)

        async def delete_session(self, name, request_timeout):
            deleting.set()
            release_sleep.set()
            await asyncio.sleep(0)
            await release_delete.wait()

    api = DeletingAPI([("", "", ws_1006)])

    async def scenario():
        machine = DaytonaMachine(
            _replay_sandbox(api),
            MachineSpec(RegistryImage("fixture"), workdir="/"),
            AsyncExitStack(),
        )
        session = await machine.open_process(Command(("true",)))
        await asyncio.wait_for(sleeping.wait(), 5)
        closing = asyncio.create_task(session.close())
        await asyncio.wait_for(deleting.wait(), 5)
        await asyncio.sleep(0)
        release_delete.set()
        await asyncio.wait_for(closing, 5)
        assert not reopened
        assert api.log_calls == 1
        await machine.close()

    asyncio.run(scenario())
