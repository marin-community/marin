# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve the BioNeMo-SynClaw tools inside the task's actor machine.

The actor image contains the pinned SynClaw package and SQLite database. The provider keeps one
``synclaw_runtime.tool`` process per attempt so its loaded building-block fingerprint index is
reused across calls; a machine without persistent process sessions falls back to one process per
call. A call carries the task state, so the guest verifies it against the image's immutable
``state.json`` before dispatching to SynClaw's own tool handlers.
"""

import asyncio
import json
from contextlib import nullcontext
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from pydantic import JsonValue
from shellbox.machine import Command, Machine, ProcessMachine, ProcessSession
from taskcompendium.models import FunctionDefinition, ProviderRequirement
from taskcompendium.synclaw import (
    SYNCLAW_PYTHONPATH,
    SYNCLAW_TOOL_MODULE,
    SynClawTaskState,
    synclaw_state,
    synclaw_tools,
)

from rolloutengine.harness.shell import ToolCallResult, ToolContext

OUTPUT_LIMIT_BYTES = 64 * 1024 * 1024
"""The most bytes one observation may occupy; a larger response fails instead of truncating."""
STDERR_TAIL_CHARS = 2000
TOOL_ENV = MappingProxyType(
    {
        "PYTHONPATH": SYNCLAW_PYTHONPATH,
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
)
INVALID_ARGUMENTS = json.dumps({"valid": False, "error": "invalid_tool_call", "retryable": True})


class SynClawSession:
    """One attempt's persistent SynClaw tool process on the actor machine."""

    def __init__(
        self,
        machine: Machine,
        state: SynClawTaskState,
        tools: tuple[FunctionDefinition, ...],
        command_timeout: float | None,
    ) -> None:
        self.machine = machine
        self.process_machine: ProcessMachine | None = machine if isinstance(machine, ProcessMachine) else None
        self.state = state
        self.tools = tools
        self.command_timeout = command_timeout
        self._process: ProcessSession | None = None
        self._buffer = bytearray()
        self._lock = asyncio.Lock()

    def request(self, name: str, arguments: dict[str, JsonValue]) -> bytes:
        return json.dumps(
            {"name": name, "arguments": arguments, "state": self.state.model_dump(mode="json")},
            ensure_ascii=False,
        ).encode("utf-8")

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        if name not in self.state.available_tool_names:
            return ToolCallResult(
                json.dumps(
                    {
                        "valid": False,
                        "error": "tool_not_available",
                        "tool_name": name,
                        "retryable": False,
                    }
                )
            )
        payload = self.request(name, arguments)
        async with self._lock:
            process_machine = self.process_machine
            if process_machine is None:
                observation = await self._one_shot_call(payload)
            else:
                observation = await self._persistent_call(process_machine, payload)
        return ToolCallResult(json.dumps(observation, ensure_ascii=False))

    async def _persistent_call(self, machine: ProcessMachine, payload: bytes) -> Any:
        if self._process is None:
            self._process = await machine.open_process(
                Command(("python3", "-u", "-m", SYNCLAW_TOOL_MODULE), env=dict(TOOL_ENV))
            )
        timeout = nullcontext() if self.command_timeout is None else asyncio.timeout(self.command_timeout)
        try:
            async with timeout:
                await self._process.write(payload + b"\n")
                return await self._read_line()
        except BaseException:
            await self._reset()
            raise

    async def _read_line(self) -> Any:
        assert self._process is not None
        while b"\n" not in self._buffer:
            chunk = await self._process.read(65536)
            if not chunk:
                stderr = self._process.stderr.decode(errors="replace")[-STDERR_TAIL_CHARS:]
                raise RuntimeError(f"SynClaw tool process ended before answering: {stderr}")
            self._buffer.extend(chunk)
            if len(self._buffer) > OUTPUT_LIMIT_BYTES:
                raise RuntimeError(f"SynClaw tool response exceeded {OUTPUT_LIMIT_BYTES} bytes")
        line, _, remainder = self._buffer.partition(b"\n")
        self._buffer = bytearray(remainder)
        return json.loads(line)

    async def _one_shot_call(self, payload: bytes) -> Any:
        result = await self.machine.run(
            Command(
                ("python3", "-m", SYNCLAW_TOOL_MODULE),
                stdin=payload,
                env=dict(TOOL_ENV),
                timeout=self.command_timeout,
                output_limit_bytes=OUTPUT_LIMIT_BYTES,
            )
        )
        if result.exit_code != 0 or result.stdout_truncated:
            raise RuntimeError(
                f"SynClaw tool failed ({result.reason}, exit={result.exit_code}, "
                f"truncated={result.stdout_truncated}): "
                f"{result.stderr.decode(errors='replace')[-STDERR_TAIL_CHARS:]}"
            )
        return json.loads(result.stdout)

    async def _reset(self) -> None:
        process = self._process
        self._process = None
        self._buffer = bytearray()
        if process is not None:
            await process.close()

    async def close(self) -> None:
        await self._reset()


@dataclass(frozen=True)
class SynClawProvider:
    """Serve the pinned BioNeMo-SynClaw retrosynthesis tools from the actor image."""

    command_timeout: float | None = None

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return synclaw_tools(requirement)

    async def open(self, context: ToolContext) -> SynClawSession:
        if context.machine is None:
            raise ValueError("SynClaw tools require their declared actor machine")
        state = synclaw_state(context.requirement)
        return SynClawSession(
            context.machine,
            state,
            synclaw_tools(context.requirement),
            self.command_timeout,
        )
