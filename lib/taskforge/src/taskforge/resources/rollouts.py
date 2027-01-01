# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Solver attempts through RolloutEngine, with explicit restart decisions."""

from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

from rigging.filesystem.storage_path import StoragePath
from rolloutengine.agents.pi.worker import WORKER_PI_HARNESS, WORKER_PI_VERSION
from rolloutengine.engine import WorkspaceHooks
from rolloutengine.machines import MachineSetupError, MachineSetupTimeout
from rolloutengine.models import (
    GradedRollout,
    Model,
    ModelRequest,
    ModelTurn,
    RolloutInterrupted,
    RolloutOperation,
    TaskRolloutSpec,
)
from shellbox.machine import (
    ExecSetupFailed,
    MachineCancelled,
    MachineOutputLimitExceeded,
    MachineTerminated,
    MachineUnavailable,
)
from taskcompendium.models import ScriptGrader, VerifyitGrader, grader_environment, judge_spec

from taskforge.effects.events import Event, Fingerprint, ReplayPolicy
from taskforge.effects.issues import (
    EnvironmentSetupFailed,
    OutputBudgetExhausted,
    Restart,
    Transient,
    describe_exception,
)
from taskforge.model.content_hash import digest
from taskforge.resources.execution import Notify, has_cause, retry_effect
from taskforge.resources.workspace import CaptureWorkspace, WorkspaceEvidence


@dataclass(frozen=True, slots=True)
class SolverRollout(Event[GradedRollout]):
    spec: TaskRolloutSpec
    trial: int
    attempt: int
    adversary_brief: str = ""


ADVERSARY_CLAIM = "ADVERSARY_CLAIM "
CLAIM_METADATA = "adversary_claim"


async def claim_turn(model: Model, brief: str, request: ModelRequest) -> ModelTurn:
    """Add the brief to the current question and move a final claim into turn metadata."""
    messages = list(request.messages)
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") == "user" and isinstance(content := message.get("content"), str):
            messages[index] = {**message, "content": content + "\n\n" + brief}
            break
    else:
        messages.append({"role": "user", "content": brief})
    turn = await model(replace(request, messages=tuple(messages)))
    if turn.message.get("tool_calls"):
        return turn
    content = turn.message.get("content")
    if not isinstance(content, str):
        return turn
    reply, _, line = content.rstrip().rpartition("\n")
    line = line.strip()
    bold_marker = f"**{ADVERSARY_CLAIM.strip()}** "
    colon_marker = f"{ADVERSARY_CLAIM.strip()}:"
    if line.startswith(bold_marker):
        claim = line.removeprefix(bold_marker)
    elif line.startswith(f"**{ADVERSARY_CLAIM}") and line.endswith("**"):
        claim = line[2:-2].removeprefix(ADVERSARY_CLAIM)
    elif line.startswith(colon_marker):
        claim = line.removeprefix(colon_marker).lstrip()
    elif line.startswith(ADVERSARY_CLAIM):
        claim = line.removeprefix(ADVERSARY_CLAIM)
    else:
        return turn
    return replace(
        turn,
        message={**turn.message, "content": reply},
        metadata={**turn.metadata, CLAIM_METADATA: claim},
    )


class Engine(Protocol):
    async def run_task(
        self,
        spec: TaskRolloutSpec,
        model: Model,
        *,
        rollout_id: str | None = None,
        workspace: WorkspaceHooks | None = None,
    ) -> GradedRollout: ...


def interruption(error: RolloutInterrupted) -> Transient | Restart | EnvironmentSetupFailed:
    """Retry startup and confirmed pre-command websocket setup failures; a failing setup command is the task's."""
    causes: list[str] = []
    seen = {id(error)}
    cause = error.__cause__
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        causes.append(describe_exception(cause))
        cause = cause.__cause__
    detail = ": " + " <- ".join(causes)[:300] if causes else ""
    message = f"Rollout interrupted during {error.operation}{detail}"
    if has_cause(error, MachineSetupError) and not has_cause(error, MachineSetupTimeout):
        return EnvironmentSetupFailed(message)
    if error.operation is RolloutOperation.ADVANCE and has_cause(error, MachineOutputLimitExceeded):
        return OutputBudgetExhausted("output budget exhausted")
    if has_cause(error, MachineCancelled) or has_cause(error, MachineUnavailable):
        return Transient(message)
    if has_cause(error, MachineTerminated):
        return Restart(message)
    retryable = error.operation == RolloutOperation.START or has_cause(error, ExecSetupFailed)
    return Transient(message) if retryable else Restart(message)


@dataclass(frozen=True, slots=True)
class RolloutResource:
    engine: Engine
    model: Model
    config_digest: str
    adversary_model: Model | None = None
    workspace_root: str | None = None
    archive_limit: int = 0

    def fingerprint(self) -> Fingerprint:
        config = self.config_digest
        if self.workspace_root is not None:
            config = digest((config, "workspace", self.archive_limit))
        return Fingerprint("rollouts", config, ReplayPolicy.CACHE)

    async def run(self, event: SolverRollout) -> GradedRollout:
        spec, model = event.spec, self.model
        if event.adversary_brief:
            if self.adversary_model is not None:
                model = self.adversary_model
            model = partial(claim_turn, model, event.adversary_brief)
        try:
            rollout_id = f"{spec.task.id}:{event.trial}:{event.attempt}"
            if self.workspace_root is None or spec.task_machine is None:
                return await self.engine.run_task(spec, model, rollout_id=rollout_id)
            if self.archive_limit < 1:
                raise ValueError("Workspace capture requires a positive byte limit")
            with TemporaryDirectory() as folder:
                capture = CaptureWorkspace(
                    Path(folder), StoragePath(self.workspace_root), spec.task.output_paths, self.archive_limit
                )
                result = await self.engine.run_task(spec, model, rollout_id=rollout_id, workspace=capture.hooks)
            environment = spec.task.environment_requirements
            grader = spec.task.grader
            placement = grader.placement if isinstance(grader, ScriptGrader | VerifyitGrader) else None
            verifier = grader_environment(grader)
            judge = judge_spec(grader)
            connection = spec.judge_connection
            evidence = WorkspaceEvidence(
                task_spec_sha256=digest(spec),
                harness=spec.harness,
                rollout_id=rollout_id,
                image=environment.docker_image,
                setup_sha256=digest(environment.setup_commands),
                verifier_placement=type(placement).__name__,
                verifier_image=verifier.docker_image if verifier is not None else None,
                harness_version=WORKER_PI_VERSION if spec.harness == WORKER_PI_HARNESS else None,
                judge_spec_sha256=digest(judge) if judge is not None else None,
                judge_model=(judge.model or (connection.default_model if connection else None)) if judge else None,
                archive=capture.receipt,
                unsupported=(capture.reason or "No final workspace captured") if capture.receipt is None else None,
            )
            return replace(
                result,
                grade=replace(result.grade, diagnostics={**result.grade.diagnostics, "workspace": asdict(evidence)}),
            )
        except RolloutInterrupted as error:
            raise interruption(error) from error


async def run_rollout(event: SolverRollout, resource: RolloutResource, *, notify: Notify) -> GradedRollout:
    return await retry_effect(event, lambda: resource.run(event), notify)
