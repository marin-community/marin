# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Expose a bounded host HTTP capability inside a machine without network egress."""

import asyncio
import json
import logging
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from shellbox import http_service_guest
from shellbox.machine import Command, Machine, MachineCapability, ProcessMachine, ProcessSession, UnsupportedMachineSpec
from shellbox.process_session import await_cleanup, finish_owned, own_cleanup

logger = logging.getLogger(__name__)
MAX_BODY = http_service_guest.MAX_BODY
MAX_PENDING = http_service_guest.MAX_PENDING
MAX_PATH = http_service_guest.MAX_PATH
REQUEST_TIMEOUT = http_service_guest.REQUEST_TIMEOUT
WIRE_LIMIT = http_service_guest.WIRE_LIMIT
TRANSPORT_TIMEOUT = 30
CLEANUP_TIMEOUT = 5
ENDED_STDERR_BYTES = 2048
HTTP_SERVICE_CAPABILITIES = (
    MachineCapability.PERSISTENT_PROCESS | MachineCapability.PYTHON | MachineCapability.ISOLATED_LOOPBACK
)
"""Requirements for exposing a host capability only in the requesting guest's network namespace."""


class HttpServiceEnded(ConnectionError):
    """The sandbox's HTTP service process exited, so the guest can no longer reach the host handler."""


@dataclass(frozen=True)
class HttpRequest:
    method: str
    path: str
    body: bytes


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: bytes
    content_type: str = "application/json"


class _WireFrame(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", val_json_bytes="base64", ser_json_bytes="base64")


class _ReadyFrame(_WireFrame):
    type: Literal["ready"]


class _RequestFrame(_WireFrame):
    type: Literal["request"]
    id: str = Field(min_length=32, max_length=32)
    method: Literal["GET", "POST"]
    path: str = Field(max_length=MAX_PATH)
    body: bytes = Field(max_length=MAX_BODY)


class _ResponseFrame(_WireFrame):
    id: str = Field(min_length=32, max_length=32)
    status: int = Field(ge=100, le=599)
    body: bytes = Field(max_length=MAX_BODY)
    content_type: str = Field(default="application/json", max_length=MAX_PATH, pattern=r"^[^\r\n]*$")


class _Frames:
    def __init__(self, session: ProcessSession):
        self.session = session
        self.buffer = bytearray()

    async def receive(self) -> bytes:
        while True:
            end = self.buffer.find(b"\n")
            if end >= 0:
                frame = bytes(self.buffer[:end])
                del self.buffer[: end + 1]
                return frame
            if len(self.buffer) >= WIRE_LIMIT:
                raise ValueError("Sandbox HTTP frame exceeds its limit")
            data = await self.session.read(min(65536, WIRE_LIMIT - len(self.buffer)))
            if not data:
                stderr = self.session.stderr[-ENDED_STDERR_BYTES:].decode(errors="replace")
                raise HttpServiceEnded(f"Sandbox HTTP service process ended; stderr: {stderr!r}")
            self.buffer.extend(data)


async def _response(
    handler: Callable[[HttpRequest], Awaitable[HttpResponse]],
    request: _RequestFrame,
    *,
    timeout: float,
) -> _ResponseFrame:
    try:
        response = await asyncio.wait_for(
            handler(HttpRequest(request.method, request.path, request.body)), timeout=timeout
        )
        return _ResponseFrame(
            id=request.id, status=response.status, body=response.body, content_type=response.content_type
        )
    except Exception as error:
        # Provider exception text and headers can contain host credentials.
        logger.warning("HTTP capability failed (%s)", type(error).__name__)
        return _ResponseFrame(id=request.id, status=502, body=b'{"error":"host service failed"}')


async def _cancel(tasks: set[asyncio.Task]) -> None:
    for task in tasks:
        task.cancel()
    if not tasks:
        return
    done, pending = await asyncio.wait(tasks, timeout=CLEANUP_TIMEOUT)
    for task in done:
        if not task.cancelled():
            task.exception()
    # A handler that suppresses cancellation must not hold the service open.
    # Retain its task until it exits, consuming any eventual error.
    for task in pending:
        task.add_done_callback(_handler_finished)
        _UNFINISHED_HANDLERS.add(task)


_UNFINISHED_HANDLERS: set[asyncio.Task] = set()


def _handler_finished(task: asyncio.Task) -> None:
    _UNFINISHED_HANDLERS.discard(task)
    if not task.cancelled():
        task.exception()


async def _pump(
    frames: _Frames,
    handler: Callable[[HttpRequest], Awaitable[HttpResponse]],
    *,
    request_timeout: float,
) -> None:
    pending: dict[str, asyncio.Task[_ResponseFrame]] = {}
    receive = asyncio.create_task(frames.receive())
    try:
        while True:
            done, _ = await asyncio.wait((receive, *pending.values()), return_when=asyncio.FIRST_COMPLETED)
            for request_id, task in list(pending.items()):
                if task not in done:
                    continue
                response = task.result()
                async with asyncio.timeout(TRANSPORT_TIMEOUT):
                    await frames.session.write(response.model_dump_json().encode() + b"\n")
                del pending[request_id]
            if receive in done:
                request = _RequestFrame.model_validate_json(receive.result())
                if request.id in pending or len(pending) >= MAX_PENDING:
                    raise ValueError("Duplicate sandbox HTTP request or pending request limit exceeded")
                pending[request.id] = asyncio.create_task(_response(handler, request, timeout=request_timeout))
                receive = asyncio.create_task(frames.receive())
    finally:
        await finish_owned(own_cleanup(_cancel({receive, *pending.values()})))


@asynccontextmanager
async def serve_http(
    machine: Machine,
    handler: Callable[[HttpRequest], Awaitable[HttpResponse]],
    *,
    port: int,
    task_group: asyncio.TaskGroup,
    request_timeout: float | None = None,
) -> AsyncIterator[str]:
    """Run a host handler behind one foreground machine-local HTTP listener.

    Python 3 in the guest exchanges bounded, buffered frames over persistent
    process pipes. The handler authorizes paths and operations before using host
    authority. Caller headers and streaming are unsupported. Close this context
    before closing the machine or its container group and leaving task_group.
    The caller's group owns pump failures, including after startup has returned.
    """
    if not 1 <= port <= 65535:
        raise ValueError("HTTP service port is out of range")
    effective_timeout = REQUEST_TIMEOUT if request_timeout is None else request_timeout
    if not math.isfinite(effective_timeout) or effective_timeout <= 0:
        raise ValueError("HTTP service request timeout must be positive and finite")
    if not isinstance(machine, ProcessMachine):
        raise UnsupportedMachineSpec("HTTP services require persistent process sessions")
    source = Path(http_service_guest.__file__).read_text()
    command = Command(("python3", "-u", "-c", source, str(port), str(effective_timeout)))
    session = await machine.open_process(command)
    pump: asyncio.Task[None] | None = None
    primary: BaseException | None = None

    try:
        frames = _Frames(session)
        async with asyncio.timeout(TRANSPORT_TIMEOUT):
            for startup_attempt in range(2):
                try:
                    _ReadyFrame.model_validate_json(await frames.receive())
                    break
                except HttpServiceEnded:
                    if startup_attempt:
                        raise
                    await await_cleanup(own_cleanup(session.close()))
                    if session.stderr:
                        raise
                    logger.info("Retrying the sandbox HTTP service after it exited before readiness")
                    session = await machine.open_process(command)
                    frames = _Frames(session)
        pump = task_group.create_task(_pump(frames, handler, request_timeout=effective_timeout))
        yield f"http://127.0.0.1:{port}"
    except BaseException as error:
        primary = error
        raise
    finally:

        async def cleanup() -> None:
            if pump is not None:
                pump.cancel()
                await asyncio.gather(pump, return_exceptions=True)
            async with asyncio.timeout(TRANSPORT_TIMEOUT):
                await session.close()

        closing = own_cleanup(cleanup())
        try:
            await asyncio.shield(closing)
        except BaseException as error:
            try:
                await finish_owned(closing)
            except BaseException as cleanup_error:
                error.add_note(f"HTTP service cleanup failed ({type(cleanup_error).__name__})")
            if primary is None:
                raise
            primary.add_note(f"HTTP service cleanup interrupted or failed ({type(error).__name__})")


@asynccontextmanager
async def forward_http_posts(
    machine: Machine,
    *,
    port: int,
    upstream: str,
    routes: Mapping[str, str],
    headers: Mapping[str, str],
    timeout: float,
    rewrite_body: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> AsyncIterator[None]:
    """Forward only the declared POST routes using host-supplied headers, optionally rewriting each JSON body."""
    async with httpx.AsyncClient(timeout=timeout, trust_env=False, headers=headers) as client:

        async def forward(request: HttpRequest) -> HttpResponse:
            target = routes.get(request.path)
            if request.method != "POST" or target is None:
                return HttpResponse(404, b"{}")
            content = request.body
            if rewrite_body is not None:
                content = json.dumps(rewrite_body(request.path, json.loads(content))).encode()
            async with client.stream("POST", upstream.rstrip("/") + target, content=content) as response:
                if not response.is_success:
                    return HttpResponse(response.status_code, b'{"error":"upstream request failed"}')
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > MAX_BODY:
                        return HttpResponse(502, b'{"error":"upstream response exceeded limit"}')
                    body.extend(chunk)
                return HttpResponse(response.status_code, bytes(body))

        try:
            async with asyncio.TaskGroup() as services:
                async with serve_http(machine, forward, port=port, task_group=services):
                    yield
        except BaseExceptionGroup as errors:
            if len(errors.exceptions) == 1:
                raise errors.exceptions[0]  # noqa: B904
            raise
