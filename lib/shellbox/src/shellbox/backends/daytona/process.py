# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded binary pipes over Daytona's command-log websocket with reconnect replay."""

import asyncio
import base64
import hashlib
import json
import logging
import shlex
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from daytona import DaytonaNotFoundError, SessionExecuteRequest
from daytona._async.process import AsyncProcess
from rigging.task_errors import setup_exit_is_task_failure
from rigging.timing import ExponentialBackoff

from shellbox import process_framing
from shellbox.backends.daytona import bridge
from shellbox.backends.docker.machine import INTERRUPT_TIMEOUT
from shellbox.machine import MachineTerminated
from shellbox.process_framing import (
    CHUNK_BYTES,
    EXIT,
    PAD,
    STDERR,
    STDIN,
    STDOUT,
    FrameDecoder,
    decode_frame,
    encode_frame,
)
from shellbox.process_session import BoundedByteBuffer, StreamProcessSession, own_cleanup

# The provider image need not have Shellbox installed. Supply the shared codec
# explicitly before executing the bridge's normal, importable source.
BRIDGE_SOURCE = (
    "import sys, types\n"
    "_package = types.ModuleType('shellbox')\n"
    "_package.__path__ = []\n"
    "sys.modules['shellbox'] = _package\n"
    "_framing = types.ModuleType('shellbox.process_framing')\n"
    f"exec({Path(process_framing.__file__).read_text()!r}, _framing.__dict__)\n"
    "sys.modules['shellbox.process_framing'] = _framing\n" + Path(bridge.__file__).read_text()
)

# Daytona's SDK can pass bytes of its stdout/stderr stream markers through as
# output when a marker ends a websocket message. Frames never contain them.
STREAM_MARKER_BYTES = b"\x01\x02"
RECONNECT_RETRIES = 3
MAX_RECONNECTS = 64
# The SDK's log websocket has no heartbeat or receive timeout, so a connection that stops carrying data without
# closing never ends. While its child runs, the bridge writes a heartbeat every HEARTBEAT_INTERVAL seconds; a stream
# that delivers nothing for six of them, a margin that also covers the bridge's startup, has lost its connection.
STREAM_SILENCE_TIMEOUT = 6 * bridge.HEARTBEAT_INTERVAL
logger = logging.getLogger(__name__)


def _new_digest() -> hashlib.blake2b:
    return hashlib.blake2b(digest_size=16)


def _update_digest(digest: hashlib.blake2b, item: bytes) -> None:
    digest.update(len(item).to_bytes(4, "big"))
    digest.update(item)


async def _restart_silence_after(silence: asyncio.Timeout, receive: Callable[[str], Awaitable[None]], text: str) -> None:
    # The deadline pauses while a callback runs: the callback can wait for the reader, which is not silence of the
    # provider, and cancelling it could lose a frame it has counted but not yet delivered. After the deadline has
    # expired, the SDK still passes the bytes it withheld through the callback as it closes the stream.
    if silence.expired():
        await receive(text)
        return
    silence.reschedule(None)
    await receive(text)
    silence.reschedule(asyncio.get_running_loop().time() + STREAM_SILENCE_TIMEOUT)


@dataclass
class _StreamAttempt:
    stdout_frames: FrameDecoder = field(default_factory=FrameDecoder)
    stderr_lines: FrameDecoder = field(default_factory=FrameDecoder)
    stdout_seen: int = 0
    stderr_seen: int = 0
    stdout_replay_digest: hashlib.blake2b = field(default_factory=_new_digest)
    stderr_replay_digest: hashlib.blake2b = field(default_factory=_new_digest)


class DaytonaProcessSession(StreamProcessSession):
    """A command whose provider session owns all of its processes.

    ``provider_failures`` translates the provider's errors as the machine's commands do, so a lost
    connection raises ``ConnectionError`` and a stopped sandbox ``MachineTerminated``.
    """

    def __init__(
        self,
        process: AsyncProcess,
        name: str,
        *,
        stderr_limit: int,
        release: Callable[["DaytonaProcessSession"], None],
        failed_cleanup: Callable[[], Awaitable[None]],
        provider_failures: Callable[[], AbstractAsyncContextManager[None]],
    ):
        self._process = process
        self._provider_failures = provider_failures
        self.name = name
        self._release = release
        self._failed_cleanup = failed_cleanup
        self._command: str | None = None
        self._output = BoundedByteBuffer(CHUNK_BYTES * 2)
        self._attempt = _StreamAttempt()
        self._stdout_delivered = 0
        self._stderr_delivered = 0
        self._stdout_digest = _new_digest()
        self._stderr_digest = _new_digest()
        self._callback_error: Exception | None = None
        self._finished = asyncio.Event()
        self._code: int | None = None
        self._error: BaseException | None = None
        self._logs: asyncio.Task[None] | None = None
        super().__init__(
            self._output,
            write=self._send,
            wait=self._wait_provider,
            stop=self._stop_provider,
            stderr_limit=stderr_limit,
        )

    async def start(self, argv: tuple[str, ...], cwd: str | None, environment: dict[str, str]) -> None:
        config = base64.b64encode(json.dumps({"argv": argv, "cwd": cwd, "environment": environment}).encode()).decode()
        async with asyncio.timeout(INTERRUPT_TIMEOUT), self._provider_failures():
            await self._process.create_session(self.name, request_timeout=INTERRUPT_TIMEOUT)
            result = await self._process.execute_session_command(
                self.name,
                SessionExecuteRequest(
                    command=shlex.join(("python3", "-I", "-u", "-c", BRIDGE_SOURCE, config)),
                    run_async=True,
                    suppress_input_echo=True,
                ),
                timeout=INTERRUPT_TIMEOUT,
            )
        self._command = result.cmd_id
        self._logs = asyncio.create_task(self._follow())

    async def _follow(self) -> None:
        assert self._command is not None
        backoff = ExponentialBackoff(initial=0.2, maximum=1.0, factor=2, jitter=0.25)
        consecutive_failures = 0
        total_reconnects = 0
        try:
            while self._closing is None:
                # Each Daytona log websocket opens the command's log file from byte 0 and tails live output,
                # so reconnecting replays earlier frames that we skip after verifying the prefix digest.
                self._attempt = _StreamAttempt()
                self._callback_error = None
                delivered_before = self._stdout_delivered + self._stderr_delivered
                disconnect = await self._consume_once()
                if self._callback_error is not None:
                    raise self._callback_error
                if disconnect is None or self._closing is not None:
                    break
                if (self._stdout_delivered + self._stderr_delivered) > delivered_before:
                    consecutive_failures = 0
                    backoff.reset()
                if consecutive_failures >= RECONNECT_RETRIES or total_reconnects >= MAX_RECONNECTS:
                    raise disconnect
                consecutive_failures += 1
                total_reconnects += 1
                delay = backoff.next_interval()
                logger.warning(
                    "Reconnecting Daytona log stream %s (attempt %d/%d) after %s: delay=%.3f",
                    self.name,
                    consecutive_failures,
                    RECONNECT_RETRIES,
                    disconnect,
                    delay,
                )
                await asyncio.sleep(delay)
        except asyncio.CancelledError:
            if self._closing is None:
                self._error = MachineTerminated("Daytona process stream was interrupted")
        except Exception as error:
            self._error = error
        finally:
            self._finished.set()
            await self._output.finish(self._error)
            if self._error is not None and self._closing is None:
                own_cleanup(self.close())

    async def _consume_once(self) -> Exception | None:
        """Consume one websocket session, returning ``None`` on clean exit or a retryable disconnect error."""
        assert self._command is not None
        try:
            async with self._provider_failures():
                await self._receive_logs()
        except ConnectionError as error:
            if self._callback_error is not None:
                raise self._callback_error from error
            if self._code is not None:
                return None
            return error
        if self._callback_error is not None:
            raise self._callback_error
        if self._code is not None:
            self._attempt.stdout_frames.finish()
            self._attempt.stderr_lines.finish()
            return None
        if self._closing is not None:
            return None
        await self._raise_if_bridge_failed()
        return ConnectionError("Daytona process stream ended without a complete exit frame")

    async def _receive_logs(self) -> None:
        """Follow the command's log websocket until it ends, raising ``ConnectionError`` once it falls silent."""
        assert self._command is not None
        try:
            async with asyncio.timeout(STREAM_SILENCE_TIMEOUT) as silence:
                await self._process.get_session_command_logs_async(
                    self.name,
                    self._command,
                    partial(_restart_silence_after, silence, self._receive_stdout),
                    partial(_restart_silence_after, silence, self._receive_stderr),
                )
        except TimeoutError as error:
            raise ConnectionError(
                f"Daytona process stream delivered nothing, not even a heartbeat, for {STREAM_SILENCE_TIMEOUT} s"
            ) from error

    async def _raise_if_bridge_failed(self) -> None:
        """Raise immediately if the bridge process failed to launch (e.g. missing ``python3``)."""
        assert self._command is not None
        async with self._provider_failures():
            command = await self._process.get_session_command(
                self.name, self._command, request_timeout=INTERRUPT_TIMEOUT
            )
        if command.exit_code is not None and setup_exit_is_task_failure(command.exit_code):
            raise RuntimeError(f"The Daytona process bridge exited with code {command.exit_code}")

    async def _receive_stdout(self, text: str) -> None:
        attempt = self._attempt
        try:
            for frame in attempt.stdout_frames.feed(text.encode("ascii").translate(None, STREAM_MARKER_BYTES)):
                kind, data = decode_frame(frame)
                if kind == PAD:
                    continue
                attempt.stdout_seen += 1
                if attempt.stdout_seen <= self._stdout_delivered:
                    _update_digest(attempt.stdout_replay_digest, frame)
                    if (
                        attempt.stdout_seen == self._stdout_delivered
                        and attempt.stdout_replay_digest.digest() != self._stdout_digest.digest()
                    ):
                        raise RuntimeError("Daytona log replay diverged from earlier output")
                    continue
                if self._code is not None:
                    raise ValueError("Daytona process output followed its exit frame")
                if kind == EXIT:
                    code = int(data)
                    self._stdout_delivered += 1
                    _update_digest(self._stdout_digest, frame)
                    self._code = code
                elif kind == STDOUT:
                    self._stdout_delivered += 1
                    _update_digest(self._stdout_digest, frame)
                    await self._output.feed(data)
                elif kind == STDERR:
                    self._stdout_delivered += 1
                    _update_digest(self._stdout_digest, frame)
                    self.capture_stderr(data)
                else:
                    raise ValueError("Invalid Daytona process output frame")
        except Exception as error:
            self._callback_error = error
            raise

    async def _receive_stderr(self, text: str) -> None:
        # Only the image shell and Python write here, before the bridge starts.
        attempt = self._attempt
        try:
            for line in attempt.stderr_lines.feed(text.encode("ascii")):
                attempt.stderr_seen += 1
                if attempt.stderr_seen <= self._stderr_delivered:
                    _update_digest(attempt.stderr_replay_digest, line)
                    if (
                        attempt.stderr_seen == self._stderr_delivered
                        and attempt.stderr_replay_digest.digest() != self._stderr_digest.digest()
                    ):
                        raise RuntimeError("Daytona stderr log replay diverged from earlier output")
                    continue
                self._stderr_delivered += 1
                _update_digest(self._stderr_digest, line)
                self.capture_stderr(line + b"\n")
        except Exception as error:
            self._callback_error = error
            raise

    async def _send(self, data: bytes) -> None:
        assert self._command is not None
        for offset in range(0, len(data), CHUNK_BYTES):
            if self._closing is not None or self._finished.is_set():
                raise MachineTerminated("Daytona process session is closed")
            text = encode_frame(STDIN, data[offset : offset + CHUNK_BYTES]).decode("ascii")
            async with self._provider_failures():
                await self._process.send_session_command_input(
                    self.name, self._command, text, request_timeout=INTERRUPT_TIMEOUT
                )

    async def _wait_provider(self) -> int:
        await self._finished.wait()
        if self._error is not None:
            raise self._error
        if self._code is None:
            raise MachineTerminated("Daytona process session was closed")
        return self._code

    async def _stop_provider(self) -> None:
        self._release(self)
        await self._output.finish()
        try:
            async with asyncio.timeout(INTERRUPT_TIMEOUT):
                try:
                    await self._process.delete_session(self.name, request_timeout=INTERRUPT_TIMEOUT)
                except DaytonaNotFoundError:
                    pass
        except BaseException:
            await self._failed_cleanup()
            raise
        finally:
            if self._logs is not None:
                self._logs.cancel()
                await asyncio.gather(self._logs, return_exceptions=True)
            self._finished.set()
            await self._output.finish(self._error)
