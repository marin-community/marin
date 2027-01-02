# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve the tools an actor image holds from inside the task's machine.

The image, not the rollout host, owns what a tool means: the provider validates one call against the
functions its requirement declares, sends it to the image-local entrypoint, and returns the observation
unchanged. An observation can exceed the machine's stdout capture limit, so a file-output tool writes its
bytes to a file in the machine and the provider downloads that file instead of reading a truncated stream.
"""

import json
import shlex
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import JsonValue
from shellbox.machine import Command, Machine, Result
from taskcompendium.machine_tools import MachineToolState, call_matches, machine_tool_state
from taskcompendium.models import FunctionDefinition, ProviderRequirement

from rolloutengine.harness.shell import ToolCallResult, ToolContext

OUTPUT_LIMIT_BYTES = 16 * 1024 * 1024
"""The most bytes one observation may carry; a larger one transfers as a file instead."""
OUTPUT_PATH_PREFIX = "/tmp/machine-tool"
INVALID_CALL = json.dumps({"error": "Invalid machine tool or arguments"})


def observation_output(result: Result) -> bytes:
    """The entrypoint's stdout, or an execution error that never becomes a fabricated observation."""
    if result.exit_code != 0 or result.stdout_truncated:
        raise RuntimeError(
            f"Machine tool failed ({result.reason}, exit={result.exit_code}, "
            f"truncated={result.stdout_truncated}): {result.stderr.decode(errors='replace')[-2000:]}"
        )
    return result.stdout


@dataclass(frozen=True)
class MachineToolSession:
    """One attempt's tools over the machine that holds their inputs."""

    machine: Machine
    declared: MachineToolState
    command_timeout: float | None

    def request_command(self, name: str, arguments: dict[str, JsonValue]) -> Command | None:
        """The image-local command for one call, or ``None`` when the call is not a declared tool use."""
        definition = {tool.name: tool for tool in self.declared.tools}.get(name)
        if definition is None or not call_matches(definition, arguments):
            return None
        return Command(
            argv=self.declared.argv,
            stdin=json.dumps({"name": name, "arguments": arguments, "state": self.declared.state}).encode(),
            timeout=self.command_timeout,
            output_limit_bytes=OUTPUT_LIMIT_BYTES,
        )

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        command = self.request_command(name, arguments)
        if command is None:
            return ToolCallResult(INVALID_CALL)
        if name in self.declared.file_output_tools:
            return await self.file_observation(command)
        observation = json.loads(observation_output(await self.machine.run(command)))
        return ToolCallResult(json.dumps(observation, ensure_ascii=False))

    async def file_observation(self, command: Command) -> ToolCallResult:
        """One complete observation, downloaded past the stdout capture limit and removed from the machine."""
        remote = f"{OUTPUT_PATH_PREFIX}-{uuid.uuid4().hex}.json"
        producer = replace(command, argv=("sh", "-c", f"{shlex.join(command.argv)} > {shlex.quote(remote)}"))
        failure: Exception | None = None
        try:
            observation_output(await self.machine.run(producer))
            with TemporaryDirectory(prefix="machine-tool-") as directory:
                local = Path(directory) / "observation.json"
                await self.machine.download(remote, local)
                observation = json.loads(local.read_bytes())
        except Exception as error:
            failure = error
            raise
        finally:
            try:
                observation_output(await self.machine.run(Command(("rm", "-f", remote), timeout=command.timeout)))
            except Exception:
                # Keep the tool failure as the cause the caller sees; a removal failure only matters alone.
                if failure is None:
                    raise
        return ToolCallResult(json.dumps(observation, ensure_ascii=False))

    async def close(self) -> None:
        """Leave the machine to the attempt that owns it."""


@dataclass(frozen=True)
class MachineToolProvider:
    """Serve ``machine-tool:v1`` tools from the entrypoint their actor image holds."""

    command_timeout: float | None

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return machine_tool_state(requirement).tools

    async def open(self, context: ToolContext) -> MachineToolSession:
        if context.machine is None:
            raise ValueError("Machine tools require their declared actor machine")
        return MachineToolSession(context.machine, machine_tool_state(context.requirement), self.command_timeout)
