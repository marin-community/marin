# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Hydrate a fresh workspace, emit cached schema references, and run the author session."""

import json
from dataclasses import dataclass
from functools import partial
from pathlib import PurePosixPath

from taskcompendium.models import CommandSemantics, EnvironmentRequirements
from taskcompendium.runtime.resources import resource_bytes

from taskforge.config import TaskforgeConfig
from taskforge.effects.context import Context
from taskforge.effects.events import Billing, Event
from taskforge.effects.retry import close_resource
from taskforge.lowering import authored_task_schema, host_requirements, lowering_settings, requirements
from taskforge.models import CONTROLS, VALIDATION_RESULT, Conversation, Exit, Message, Role, Workpiece
from taskforge.policy import GRADER_BASE_IMAGE, Policy
from taskforge.proposal import render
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
from taskforge.stages.rules import validation_path


@dataclass(frozen=True, slots=True)
class AuthorReference(Event[str]):
    """Cached ``TaskSpec`` and ``Control`` JSON schemas embedded in the author system prompt.

    Emitted once per root so later visits and resumed runs replay the exact schema text
    the author saw, even if TaskCompendium docstrings change upstream.
    """

    kind = "schema.author_reference"
    allow_decision_model: bool = False


async def author_reference(event: AuthorReference) -> str:
    """Render the compact ``TaskSpec`` and ``Control`` JSON schemas."""
    return authored_task_schema(allow_decision_model=event.allow_decision_model)


def system_prompt(policy: Policy, reference: str | None = None) -> str:
    """Render the author system prompt around ``reference`` (an ``AuthorReference`` result)."""
    if reference is None:
        reference = authored_task_schema(allow_decision_model=bool(policy.settings.decision_model.model))
    environments = tuple(
        environment.model_dump(mode="json", include={"docker_image", "command_semantics"})
        for environment in (
            EnvironmentRequirements(docker_image=GRADER_BASE_IMAGE, command_semantics=CommandSemantics.LINUX_PROCESS),
            EnvironmentRequirements(docker_image=None, command_semantics=CommandSemantics.SHELL_SIMULATOR),
        )
    )
    author_cfg = policy.settings.author
    image = author_cfg.image
    environment = (
        "Python 3.12 Debian container" if image == GRADER_BASE_IMAGE else ("container" if image else "ShellSim")
    )
    return policy.prompt("author.system").render(
        reference=reference,
        environment=environment,
        author_image=image or "none (ShellSim)",
        workdir=author_cfg.workdir,
        output_chars=policy.settings.tools.output_chars,
        grader_environments=json.dumps(environments, sort_keys=True),
        sandbox_limits=sandbox_limits(policy),
        task_environments=json.dumps(
            tuple(dict(value, capabilities=["shell"]) for value in environments), sort_keys=True
        ),
    )


def sandbox_limits(policy: Policy) -> str:
    """Format human-readable sandbox and timeout limits for agent system prompts."""
    limits = lowering_settings(policy).task_machine.limits
    solver = policy.settings.solver
    return (
        f"Sandbox memory limit: {limits.memory_mb} MiB; CPU request: {limits.cpus}. "
        f"ShellSim cumulative output budget: {policy.settings.sandbox.output_budget_mb} MiB. "
        f"The shell tool defaults to {solver.command_timeout:g} seconds per command; "
        f"Its maximum timeout is {solver.tool_timeout:g} seconds. "
        f"Solver commands default to {solver.command_timeout:g} seconds. "
        "The grader command uses the task's declared grader timeout."
    )


def install_env(ctx: Context, env: Env) -> None:
    """Register sandbox command and file handlers on ``ctx``."""
    ctx.handle(RunCommand, partial(run_command, notify=ctx.notify), env)
    ctx.handle(ReadFile, partial(read_file, notify=ctx.notify), env)
    ctx.handle(WriteFile, partial(write_file, notify=ctx.notify), env)
    ctx.handle(WriteFiles, partial(write_files, notify=ctx.notify), env)


async def author(ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, resources: Resources) -> Exit:
    """Create a fresh author environment, hydrate artifacts, and run the author harness."""
    policy = config.policy
    author_cfg = policy.settings.author
    workdir = PurePosixPath(author_cfg.workdir)
    requested = requirements(
        image=author_cfg.image or None,
        packages=author_cfg.packages,
        workdir=str(workdir),
    )
    env = await resources.envs.create(host_requirements(requested))
    try:
        async with ctx.scope("author", bills=Billing.AUTHOR):
            install_env(ctx, env)
            files = (*config.workspace.static, *config.workspace.rendered(workpiece, policy))
            writes = [(PurePosixPath("/", file.path), resource_bytes(file)) for file in files]
            submission = workpiece.submission
            if submission is not None:
                writes.extend(
                    (PurePosixPath("/", file.path), resource_bytes(file))
                    for file in (*submission.task.resources.all, *submission.task.resources.worker)
                )
                writes.extend(
                    (PurePosixPath("/tests", file.path), resource_bytes(file))
                    for file in submission.task.resources.verifier
                )
                writes.extend(
                    (
                        (workdir / "task.json", submission.task.model_dump_json().encode()),
                        (workdir / "controls.json", CONTROLS.dump_json(submission.controls)),
                    )
                )
            proposal = render(workpiece.proposal)
            writes.extend(
                (validation_path(str(workdir), index), VALIDATION_RESULT.dump_json(evidence))
                for index, evidence in enumerate(workpiece.evidence)
            )
            writes.append((workdir / "proposal.json", proposal.encode()))
            await ctx.emit(WriteFiles(tuple(writes)))
            tools = config.tools["author"]
            if workpiece.session is not None:
                session = workpiece.session
            else:
                reference = await ctx.emit(AuthorReference(bool(policy.settings.decision_model.model)))
                session = Conversation(
                    (
                        Message(Role.SYSTEM, system_prompt(policy, reference)),
                        Message(Role.USER, policy.prompt("author.user").render(proposal=proposal)),
                    ),
                    tuple(tool.schema for tool in tools.values()),
                )
            return await config.author.run(ctx, session, resources.inference_for("author"), tools)
    finally:
        await close_resource(env.close, ctx.notify)
