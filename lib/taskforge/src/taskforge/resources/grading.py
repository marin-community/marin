# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay a candidate through the solver's machines and verifier, without inference."""

import json
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import PurePosixPath

from rolloutengine.engine import WorkspaceHooks
from rolloutengine.models import ModelRequest, ModelTurn, RolloutInterrupted, TaskRolloutSpec, TraceMode
from taskcompendium.grading_result import GradeResult, GradingFailure
from taskcompendium.models import AssistantToolCalls, TaskSpec, TextMessage

from taskforge.effects.events import Event, Fingerprint, ReplayPolicy, event_digest
from taskforge.model.controls import CANDIDATE_REPLAY_HARNESS, Candidate
from taskforge.resources.execution import Notify, retry_effect
from taskforge.resources.rollouts import Engine, interruption
from taskforge.resources.workspace import RestoreWorkspace, WorkspaceReceipt


@dataclass(frozen=True, slots=True)
class GradeCandidate(Event[GradeResult]):
    spec: TaskRolloutSpec
    candidate: Candidate
    fresh_verifier: bool = False
    replay_attempt: int = 0
    workspace: WorkspaceReceipt | None = None

    def identity(self) -> object:
        if self.workspace is None:
            return {
                "spec": self.spec,
                "candidate": self.candidate,
                "fresh_verifier": self.fresh_verifier,
                "replay_attempt": self.replay_attempt,
            }
        return {
            "spec": self.spec,
            "reply": self.candidate.reply,
            "archive_sha256": self.workspace.archive_sha256,
            "manifest_sha256": self.workspace.manifest_sha256,
            "fresh_verifier": self.fresh_verifier,
            "replay_attempt": self.replay_attempt,
        }


@dataclass(frozen=True, slots=True)
class ScriptedModel:
    turns: tuple[Mapping[str, object], ...]
    context_assistant_turns: int

    async def __call__(self, request: ModelRequest) -> ModelTurn:
        served = sum(message["role"] == "assistant" for message in request.messages) - self.context_assistant_turns
        if served >= len(self.turns):
            raise RuntimeError("Candidate script exhausted before rollout ended")
        message = self.turns[served]
        return ModelTurn(dict(message), (), (), None, "tool_calls" if "tool_calls" in message else "stop")


def candidate_root(task: TaskSpec) -> PurePosixPath:
    """Where grading stages candidate files; their resource paths are relative to it."""
    return PurePosixPath(task.environment_requirements.working_directory or "/workspace")


def candidate_turns(candidate: Candidate, spec: TaskRolloutSpec) -> tuple[Mapping[str, object], ...]:
    turns: list[Mapping[str, object]] = []
    used = {
        call.call_id
        for event in spec.task.context.events
        if isinstance(event, AssistantToolCalls)
        for call in event.calls
    }
    for index, file in enumerate(sorted(candidate.files, key=lambda file: file.path)):
        call_id = f"file-{index}"
        while call_id in used:
            call_id += "-"
        target = candidate_root(spec.task) / file.path
        path, parent = shlex.quote(str(target)), shlex.quote(str(target.parent))
        source = shlex.quote(f"/.forge-candidates/{index}")
        command = f"mkdir -p {parent} && cp {source} {path} && chmod {file.mode or '644'} {path}"
        turns.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "shell", "arguments": json.dumps({"command": command})},
                    }
                ],
            }
        )
    return (*turns, {"role": "assistant", "content": candidate.reply})


@dataclass(frozen=True, slots=True)
class GradingResource:
    engine: Engine
    config_digest: str
    fresh_engine: Engine | None = None

    def fingerprint(self) -> Fingerprint:
        return Fingerprint("grading", self.config_digest, ReplayPolicy.CACHE)

    async def grade(self, event: GradeCandidate) -> GradeResult:
        spec = event.spec
        if event.candidate.files and spec.task_machine is None:
            raise ValueError("Candidate files require a task machine")
        staged = tuple(
            file.model_copy(update={"path": f".forge-candidates/{index}"})
            for index, file in enumerate(sorted(event.candidate.files, key=lambda file: file.path))
        )
        task = spec.task.model_copy(
            update={
                "resources": spec.task.resources.model_copy(update={"worker": (*spec.task.resources.worker, *staged)})
            }
        )
        # A scripted replay installs the supplied files without asking Pi to regenerate a candidate.
        updates: dict[str, object] = {"task": task}
        if spec.task_machine is not None:
            updates["harness"] = CANDIDATE_REPLAY_HARNESS
        spec = spec.model_copy(update=updates)
        turns = candidate_turns(event.candidate, spec)
        count = sum(
            isinstance(message, AssistantToolCalls) or (isinstance(message, TextMessage) and message.role == "assistant")
            for message in spec.task.context.events
        )
        model = ScriptedModel(turns, count)
        spec = spec.model_copy(
            update={"trace": TraceMode.MESSAGES, "limits": spec.limits.model_copy(update={"max_turns": len(turns)})}
        )
        engine = self.fresh_engine if event.fresh_verifier and self.fresh_engine is not None else self.engine
        hooks = None
        if event.workspace is not None:
            if not event.fresh_verifier or self.fresh_engine is None:
                raise ValueError("Workspace replay requires a fresh task machine")
            replay = RestoreWorkspace(event.workspace, spec.task.output_paths)
            hooks = WorkspaceHooks(replay.prepared, replay.finished)
        for attempt in range(2):
            try:
                rollout_id = f"{event_digest(event)}:grade:{attempt}"
                if hooks is None:
                    result = await engine.run_task(spec, model, rollout_id=rollout_id)
                else:
                    result = await engine.run_task(spec, model, rollout_id=rollout_id, workspace=hooks)
            except RolloutInterrupted as error:
                raise interruption(error) from error
            if result.grade.failure not in (GradingFailure.TIMEOUT, GradingFailure.GRADER_TIMEOUT) or attempt == 1:
                if event.fresh_verifier:
                    return replace(result.grade, diagnostics={**result.grade.diagnostics, "verifier_fresh": True})
                return result.grade
        raise RuntimeError("Candidate grading produced no result")


async def grade(event: GradeCandidate, resource: GradingResource, *, notify: Notify) -> GradeResult:
    return await retry_effect(event, lambda: resource.grade(event), notify)
