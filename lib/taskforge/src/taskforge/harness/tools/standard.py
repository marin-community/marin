# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validated tool base class and standard shell, file, web, and finish tools."""

import base64
import json
import math
from abc import abstractmethod
from dataclasses import dataclass
from pathlib import PurePosixPath
from tarfile import TarError
from typing import Any, ClassVar, cast, override

from pydantic import TypeAdapter, ValidationError

from taskforge.effects.context import Context
from taskforge.harness.protocol import FinishRequest, ReturnRequest, SubmitRequest, Tool, ToolResult
from taskforge.models import ToolSchema
from taskforge.resources.env import ReadFile, RunCommand, WriteFile
from taskforge.resources.web import WebFetch, WebSearch

type Outcome = ToolResult | SubmitRequest | ReturnRequest[object] | FinishRequest
FILE_ERRORS: tuple[type[Exception], ...] = (OSError, TarError)


# ---------------------------------------------------------------------------
# Validated tool base
# ---------------------------------------------------------------------------


class ValidatedTool[A](Tool[object]):
    """Tool base that caches a Pydantic ``TypeAdapter`` and JSON schema per subclass."""

    name: ClassVar[str]
    description: ClassVar[str]
    args_type: ClassVar[type[Any]]
    _adapter: ClassVar[TypeAdapter[Any]]
    _schema: ClassVar[ToolSchema]

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if "args_type" in cls.__dict__:
            adapter: TypeAdapter[Any] = TypeAdapter(cls.args_type)
            cls._adapter = adapter
            cls._schema = ToolSchema(cls.name, cls.description, adapter.json_schema())

    @property
    @override
    def schema(self) -> ToolSchema:
        return self._schema

    @override
    async def __call__(self, ctx: Context, raw_args: str) -> Outcome:
        try:
            parsed = cast(A, self._adapter.validate_json(raw_args, strict=True))
        except ValidationError as error:
            return ToolResult(f"{self.name} arguments failed validation: {error}; call {self.name} again.")
        return await self.run(ctx, parsed)

    @abstractmethod
    async def run(self, ctx: Context, args: A) -> Outcome: ...


# ---------------------------------------------------------------------------
# Shell tool
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ShellArgs:
    command: str
    timeout: float | None = None


@dataclass(frozen=True, slots=True)
class ShellTool(ValidatedTool[ShellArgs]):
    default_timeout: float
    max_timeout: float
    name = "shell"
    description = "Run a shell command with a timeout in seconds."
    args_type = ShellArgs

    @override
    async def run(self, ctx: Context, args: ShellArgs) -> ToolResult:
        timeout = self.default_timeout if args.timeout is None else args.timeout
        if not math.isfinite(timeout) or timeout <= 0:
            return ToolResult("timeout must be a finite positive number")
        result = await ctx.emit(RunCommand(args.command, min(timeout, self.max_timeout)))
        return ToolResult(
            json.dumps(
                {
                    "exit_code": result.exit_code,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "truncated": result.truncated,
                }
            )
        )


# ---------------------------------------------------------------------------
# File tools
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReadArgs:
    path: str
    base64: bool = False
    offset: int = 0
    limit: int | None = None


@dataclass(frozen=True, slots=True)
class WriteArgs:
    path: str
    content: str
    base64: bool = False


@dataclass(frozen=True, slots=True)
class ReadFileTool(ValidatedTool[ReadArgs]):
    name = "read_file"
    description = (
        "Read a byte range as UTF-8 text or base64. offset and limit count file bytes, before decoding; "
        "use base64 for exact binary slices."
    )
    args_type = ReadArgs

    @override
    async def run(self, ctx: Context, args: ReadArgs) -> ToolResult:
        if args.offset < 0 or (args.limit is not None and args.limit < 0):
            return ToolResult("offset and limit must be nonnegative")
        try:
            data = await ctx.emit(ReadFile(PurePosixPath(args.path), offset=args.offset, limit=args.limit))
        except FILE_ERRORS as error:
            return ToolResult(f"File operation failed: {error}")
        return ToolResult(base64.b64encode(data).decode() if args.base64 else data.decode(errors="replace"))


@dataclass(frozen=True, slots=True)
class WriteFileTool(ValidatedTool[WriteArgs]):
    name = "write_file"
    description = "Write UTF-8 text, or base64-decoded binary data, to a file."
    args_type = WriteArgs

    @override
    async def run(self, ctx: Context, args: WriteArgs) -> ToolResult:
        try:
            data = base64.b64decode(args.content, validate=True) if args.base64 else args.content.encode()
        except ValueError as error:
            return ToolResult(f"Invalid base64: {error}")
        try:
            await ctx.emit(WriteFile(PurePosixPath(args.path), data))
        except FILE_ERRORS as error:
            return ToolResult(f"File operation failed: {error}")
        return ToolResult("File written")


# ---------------------------------------------------------------------------
# Web tools
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SearchArgs:
    query: str


@dataclass(frozen=True, slots=True)
class FetchArgs:
    url: str


@dataclass(frozen=True, slots=True)
class WebSearchTool(ValidatedTool[SearchArgs]):
    name = "web_search"
    description = "Search the web for a query."
    args_type = SearchArgs

    @override
    async def run(self, ctx: Context, args: SearchArgs) -> ToolResult:
        return ToolResult(await ctx.emit(WebSearch(args.query)))


@dataclass(frozen=True, slots=True)
class WebFetchTool(ValidatedTool[FetchArgs]):
    name = "web_fetch"
    description = "Fetch the contents of a web page."
    args_type = FetchArgs

    @override
    async def run(self, ctx: Context, args: FetchArgs) -> ToolResult:
        return ToolResult(await ctx.emit(WebFetch(args.url)))


# ---------------------------------------------------------------------------
# Finish tool
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FinishArgs:
    reason: str


@dataclass(frozen=True, slots=True)
class FinishTool(ValidatedTool[FinishArgs]):
    name = "finish"
    description = "Stop this session without submitting a task."
    args_type = FinishArgs

    @override
    async def run(self, ctx: Context, args: FinishArgs) -> FinishRequest:
        return FinishRequest(args.reason)
