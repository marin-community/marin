# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Hydrate a fresh workspace, emit cached schema references, and run the author session."""

import json
from dataclasses import dataclass
from pathlib import PurePosixPath

from taskcompendium.models import CommandSemantics, EnvironmentRequirements
from taskcompendium.runtime.resources import resource_bytes

from taskforge.config import TaskforgeConfig
from taskforge.effects.context import Context
from taskforge.effects.events import Billing, Event
from taskforge.harness.protocol import Tool
from taskforge.harness.role import Files, Fresh, Visit, sitting
from taskforge.harness.tools.submit import SubmitTool
from taskforge.lowering import authored_task_schema, lowering_settings, requirements
from taskforge.models import CONTROLS, CONTROLS_FILENAME, TASK_FILENAME, VALIDATION_RESULT, Exit, Workpiece
from taskforge.policy import GRADER_BASE_IMAGE, Policy
from taskforge.proposal import render
from taskforge.resources.runtime import Resources
from taskforge.stages.rules import validation_path
from taskforge.stages.solve_review import revision_submit_tool


@dataclass(frozen=True, slots=True)
class AuthorReference(Event[str]):
    """Cached ``TaskSpec`` and ``Control`` JSON schemas embedded in the author system prompt."""

    kind = "schema.author_reference"
    allow_decision_model: bool = False


async def author_reference(event: AuthorReference) -> str:
    """Render the compact ``TaskSpec`` and ``Control`` JSON schemas."""
    return authored_task_schema(allow_decision_model=event.allow_decision_model)


def system_prompt(policy: Policy, reference: str | None = None) -> str:
    """Render the author system prompt around ``reference`` (an ``AuthorReference`` result)."""
    if reference is None:
        reference = authored_task_schema(allow_decision_model=policy.settings.decision_model.enabled)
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
    machine = lowering_settings(policy).task_machine
    solver = policy.settings.solver
    return (
        f"Sandbox memory limit: {machine.memory_mb} MiB; CPU request: {machine.cpus}. "
        f"ShellSim cumulative output budget: {policy.settings.sandbox.output_budget_mb} MiB. "
        f"The shell tool defaults to {solver.command_timeout:g} seconds per command; "
        f"Its maximum timeout is {solver.tool_timeout:g} seconds. "
        f"Solver commands default to {solver.command_timeout:g} seconds. "
        "The grader command uses the task's declared grader timeout."
    )


async def author(ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, resources: Resources) -> Exit:
    """Create a fresh author environment, hydrate artifacts, and run the author sitting."""
    policy = config.policy
    author_cfg = policy.settings.author
    workdir = PurePosixPath(author_cfg.workdir)
    machine = requirements(
        image=author_cfg.image or None,
        packages=author_cfg.packages,
        workdir=str(workdir),
    )
    proposal = render(workpiece.proposal)

    def workspace() -> Files:
        files = (*config.workspace.static, *config.workspace.rendered(workpiece, policy))
        writes = [(PurePosixPath("/", file.path), resource_bytes(file)) for file in files]
        submission = workpiece.submission
        if submission is not None:
            writes.extend(
                (PurePosixPath("/", file.path), resource_bytes(file))
                for file in (*submission.task.resources.all, *submission.task.resources.worker)
            )
            writes.extend(
                (PurePosixPath("/tests", file.path), resource_bytes(file)) for file in submission.task.resources.verifier
            )
            writes.extend(
                (
                    (workdir / TASK_FILENAME, submission.task.model_dump_json().encode()),
                    (workdir / CONTROLS_FILENAME, CONTROLS.dump_json(submission.controls)),
                )
            )
        writes.extend(
            (validation_path(str(workdir), index), VALIDATION_RESULT.dump_json(evidence))
            for index, evidence in enumerate(workpiece.evidence)
        )
        writes.append((workdir / "proposal.json", proposal.encode()))
        return tuple(writes)

    tools: dict[str, Tool[object]] = {}
    last = workpiece.decisions[-1] if workpiece.decisions else None
    if isinstance(base_submit := config.author.tools.get("submit"), SubmitTool):
        wrapped = revision_submit_tool(base_submit, last)
        if wrapped is not base_submit:
            tools["submit"] = wrapped
    visit = Visit("author", machine, workspace, tools, bills=Billing.AUTHOR)
    async with sitting(ctx, config.author, visit, resources) as session:
        if workpiece.session is not None:
            return await session(workpiece.session)
        reference = await ctx.emit(AuthorReference(policy.settings.decision_model.enabled))
        return await session(
            Fresh(system_prompt(policy, reference), policy.prompt("author.user").render(proposal=proposal))
        )
