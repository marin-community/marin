# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unified role runner: machine lifecycle, workspace hydration, scoped session, and close."""

from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import PurePosixPath

from taskcompendium.models import EnvironmentRequirements

from taskforge.effects.context import Context
from taskforge.effects.events import Billing
from taskforge.effects.retry import close_resource
from taskforge.harness.protocol import Harness, Tool
from taskforge.lowering import host_requirements
from taskforge.models import Conversation, Exit, Message
from taskforge.models import Role as Speaker
from taskforge.resources.env import (
    Env,
    ReadFile,
    RunCommand,
    WriteFile,
    WriteFiles,
    read_file,
    run_command,
    write_file,
    write_files,
)
from taskforge.resources.runtime import Resources


@dataclass(frozen=True, slots=True)
class Role:
    """A model role's inference client name, harness, default tools, and spill policy."""

    name: str
    harness: Harness
    tools: Mapping[str, Tool[object]]
    spill: bool = True


@dataclass(frozen=True, slots=True)
class Fresh:
    """A new conversation starting from a system prompt and initial user message."""

    system: str
    user: str


@dataclass(frozen=True, slots=True)
class Answer:
    """A saved conversation whose last assistant turn left a tool call pending."""

    session: Conversation
    content: str


type Opening = Fresh | Conversation | Answer
type Files = tuple[tuple[PurePosixPath, bytes], ...]


def _no_files() -> Files:
    return ()


@dataclass(frozen=True, slots=True)
class Visit:
    """One sitting of a role: scope name, optional machine, hydrated files, and visit-scoped tools."""

    scope: str
    machine: EnvironmentRequirements | None
    files: Callable[[], Files] = _no_files
    tools: Mapping[str, Tool[object]] = field(default_factory=dict)
    bills: Billing | None = None


def _open_session(opening: Opening, tools: Mapping[str, Tool[object]]) -> Conversation:
    schemas = tuple(tool.schema for tool in tools.values())
    match opening:
        case Fresh(system, user):
            return Conversation((Message(Speaker.SYSTEM, system), Message(Speaker.USER, user)), schemas)
        case Conversation():
            return opening
        case Answer(session, content):
            calls = session.messages[-1].tool_calls if session.messages else ()
            if not calls:
                raise ValueError("Answer needs a last assistant turn with a pending tool call")
            answer = Message(Speaker.TOOL, content, tool_call_id=calls[-1].id)
            return replace(session, messages=(*session.messages, answer))


def install_env(ctx: Context, env: Env) -> None:
    """Bind live sandbox file and command effects onto ``ctx``."""
    ctx.handle(RunCommand, partial(run_command, notify=ctx.notify), env)
    ctx.handle(ReadFile, partial(read_file, notify=ctx.notify), env)
    ctx.handle(WriteFile, partial(write_file, notify=ctx.notify), env)
    ctx.handle(WriteFiles, partial(write_files, notify=ctx.notify), env)


@asynccontextmanager
async def sitting(
    ctx: Context, role: Role, visit: Visit, resources: Resources
) -> AsyncIterator[Callable[[Opening], Awaitable[Exit]]]:
    """Open ``visit``'s machine and scope, hydrate its files, and yield a session runner."""
    env = None if visit.machine is None else await resources.envs.create(host_requirements(visit.machine))
    try:
        async with ctx.scope(visit.scope, bills=visit.bills):
            files = visit.files()
            if env is None and files:
                raise ValueError(f"{visit.scope} hydrates files but has no machine")
            if env is not None:
                install_env(ctx, env)
                await ctx.emit(WriteFiles(files))
            tools = {**role.tools, **visit.tools}
            allow_spill = role.spill and env is not None

            async def session(opening: Opening) -> Exit:
                return await role.harness.run(
                    ctx,
                    _open_session(opening, tools),
                    resources.inference_for(role.name),
                    tools,
                    spill=allow_spill,
                )

            yield session
    finally:
        if env is not None:
            await close_resource(env.close, ctx.notify)
