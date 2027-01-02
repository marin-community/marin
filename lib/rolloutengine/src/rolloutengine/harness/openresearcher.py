# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve the pinned offline BM25 search and document tools inside the task's actor machine.

The index and the retrieval runtime are contract with the actor image, not with the rollout host: the
provider sends one request to the image-local tool module and returns its observation unchanged. A
search hit is a bounded snippet, so its answer arrives on stdout. ``get_document`` returns a whole
document, which may exceed the machine's stdout capture limit, so it always writes the producer's bytes
to a file in the machine and downloads that file instead of risking a truncated stream.
"""

import json
import shlex
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import JsonValue
from shellbox.machine import Command, ExitReason, Machine, Result
from taskcompendium.models import FunctionDefinition, ProviderRequirement
from taskcompendium.openresearcher import (
    OPENRESEARCHER_DOCUMENT_TOOL,
    OPENRESEARCHER_MODULE,
    OPENRESEARCHER_TOOL_ARGUMENTS,
    OpenResearcherState,
    openresearcher_state,
    openresearcher_tools,
)

from rolloutengine.harness.shell import ToolCallResult, ToolContext

OUTPUT_LIMIT_BYTES = 16 * 1024 * 1024
"""The most bytes a captured stream may carry, which bounds one search answer."""
OPENRESEARCHER_COMMAND_TIMEOUT = 120.0
"""The limit of one offline retrieval request, so a stuck producer returns a tool error."""
INVALID_ARGUMENTS = json.dumps({"error": "Invalid offline search tool or arguments"})


def retrieval_output(result: Result) -> bytes:
    """The producer's stdout, or an execution error that never becomes a fabricated search result."""
    if result.exit_code != 0 or result.stdout_truncated:
        raise RuntimeError(
            f"Offline retrieval failed ({result.reason}, exit={result.exit_code}, "
            f"truncated={result.stdout_truncated}): {result.stderr.decode(errors='replace')[-2000:]}"
        )
    return result.stdout


def timeout_observation(result: Result, timeout: float | None) -> str | None:
    """A tool error observation for a timed-out producer, leaving the command failure visible to the model."""
    if result.reason is not ExitReason.TIMED_OUT:
        return None
    detail: dict[str, object] = {
        "error": "Offline retrieval timed out",
        "reason": result.reason.value,
        "stderr": result.stderr.decode(errors="replace")[-2000:],
    }
    if timeout is not None:
        detail["error"] = f"Offline retrieval timed out after {timeout:g} seconds"
        detail["timeout"] = timeout
    return json.dumps(detail, ensure_ascii=False)


@dataclass(frozen=True)
class OfflineSearchSession:
    """One attempt's retrieval session over the machine that holds the pinned corpus."""

    machine: Machine
    state: OpenResearcherState
    tools: tuple[FunctionDefinition, ...]
    module: str
    command_timeout: float | None

    def request_command(self, name: str, arguments: dict[str, JsonValue]) -> Command | None:
        """The image-local command for one call, or ``None`` when the call is not a declared tool use."""
        parameter = OPENRESEARCHER_TOOL_ARGUMENTS.get(name)
        if parameter is None or name not in {tool.name for tool in self.tools}:
            return None
        if set(arguments) != {parameter} or not isinstance(arguments.get(parameter), str):
            return None
        return Command(
            argv=("python3", "-m", self.module),
            stdin=json.dumps(
                {"name": name, "arguments": arguments, "state": self.state.model_dump(mode="json")}
            ).encode(),
            timeout=self.command_timeout,
            output_limit_bytes=OUTPUT_LIMIT_BYTES,
        )

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        command = self.request_command(name, arguments)
        if command is None:
            return ToolCallResult(INVALID_ARGUMENTS)
        if name == OPENRESEARCHER_DOCUMENT_TOOL:
            return await self.document(command)
        result = await self.machine.run(command)
        timed_out = timeout_observation(result, self.command_timeout)
        if timed_out is not None:
            return ToolCallResult(timed_out)
        observation = json.loads(retrieval_output(result))
        return ToolCallResult(json.dumps(observation, ensure_ascii=False))

    async def document(self, command: Command) -> ToolCallResult:
        """One complete document, downloaded past the stdout capture limit and removed from the machine."""
        remote = f"/tmp/openresearcher-document-{uuid.uuid4().hex}.json"
        producer = replace(command, argv=("sh", "-c", f"{shlex.join(command.argv)} > {shlex.quote(remote)}"))
        failure: Exception | None = None
        try:
            result = await self.machine.run(producer)
            timed_out = timeout_observation(result, command.timeout)
            if timed_out is not None:
                return ToolCallResult(timed_out)
            retrieval_output(result)
            with TemporaryDirectory(prefix="openresearcher-document-") as directory:
                local = Path(directory) / "document.json"
                await self.machine.download(remote, local)
                observation = json.loads(local.read_bytes())
        except Exception as error:
            failure = error
            raise
        finally:
            try:
                retrieval_output(await self.machine.run(Command(("rm", "-f", remote), timeout=command.timeout)))
            except Exception:
                # Keep the retrieval failure as the cause the caller sees; a removal failure only matters alone.
                if failure is None:
                    raise
        return ToolCallResult(json.dumps(observation, ensure_ascii=False))

    async def close(self) -> None:
        """Leave the machine to the attempt that owns it."""


@dataclass(frozen=True)
class OpenResearcherProvider:
    """Serve ``openresearcher-bm25:v1`` from the corpus an actor image pins."""

    command_timeout: float | None

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return openresearcher_tools(openresearcher_state(requirement))

    async def open(self, context: ToolContext) -> OfflineSearchSession:
        if context.machine is None:
            raise ValueError("Offline OpenResearcher retrieval requires its declared actor machine")
        state = openresearcher_state(context.requirement)
        return OfflineSearchSession(
            context.machine, state, openresearcher_tools(state), OPENRESEARCHER_MODULE, self.command_timeout
        )
