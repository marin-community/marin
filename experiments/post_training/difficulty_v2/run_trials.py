# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""D2: bounded, resumable direct-chat trials using canonical runtime grading."""

import asyncio
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from time import monotonic
from typing import Any, Protocol
from uuid import uuid4

from finestore.rl.difficulty import DifficultyGap
from marin.inference.openai_chat import OpenAIChatClient
from rigging.filesystem.storage_path import StoragePath
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.machine import MachineSpec
from taskcompendium.chat import assistant_message
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import ConversationTrace, GradingAttempt, TaskSpec
from taskcompendium.runtime.task_grading import grade_task
from taskcompendium.submission import chat_request
from taskcompendium.task_key import parse_task_key
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.atlas_v2.models import sha256_bytes
from experiments.post_training.atlas_v2.storage import ObjectStore
from experiments.post_training.difficulty_v2.db import DifficultyDb
from experiments.post_training.difficulty_v2.models import SolverConfig, Trial, TrialStatus

DEFAULT_LEASE_TTL = 3600


class ChatClient(Protocol):
    def complete(self, body: Mapping[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class RuntimeGrader:
    machines: ShellboxContext
    request: MachineSpec | None = None
    judge_connection: JudgeConnection | None = None

    def __call__(self, task: TaskSpec, attempt: GradingAttempt) -> GradeResult:
        return grade_task(
            task, attempt, machines=self.machines, request=self.request, judge_connection=self.judge_connection
        )


@dataclass(frozen=True)
class TrialExecution:
    status: TrialStatus
    reward: float | None
    gap: DifficultyGap | None
    evidence: dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0


def execute_trial(
    task: TaskSpec, config: SolverConfig, client: ChatClient, grader: Callable[[TaskSpec, GradingAttempt], GradeResult]
) -> TrialExecution:
    """Execute and grade one submission without publishing evidence or database state."""
    try:
        request = chat_request(task) | config.request
    except NotImplementedError as error:
        return TrialExecution(
            TrialStatus.INFRA_ERROR, None, DifficultyGap.PRODUCTION_HARBOR_TRIALS_PENDING, {"error": str(error)}
        )
    try:
        response = client.complete(request)
    except (ConnectionError, TimeoutError) as error:
        return TrialExecution(
            TrialStatus.INFRA_ERROR, None, DifficultyGap.HOSTED_DISPATCH_INTERRUPTED, {"error": str(error)}
        )
    choice = response["choices"][0]
    attempt = GradingAttempt(
        ConversationTrace(events=(*task.context.events, assistant_message(choice["message"]))),
        stop_reason=choice.get("finish_reason"),
    )
    result = grader(task, attempt)
    if result.status in {Outcome.GRADED, Outcome.SUBMISSION_FAILURE}:
        status, reward, gap = TrialStatus.SCORED, result.reward, None
        if result.status is Outcome.SUBMISSION_FAILURE:
            reward = 0.0
    elif result.status is Outcome.INFRA_ERROR:
        status, reward, gap = TrialStatus.INFRA_ERROR, None, DifficultyGap.NO_QUALIFIED_MEASUREMENT_RECORDED
    else:
        status, reward = TrialStatus.INVALID_TASK, None
        gap = (
            DifficultyGap.NO_EXECUTABLE_GRADER
            if result.status is Outcome.UNAVAILABLE
            else DifficultyGap.INVALID_REFERENCE
        )
    evidence = {
        "response": response,
        "grade": asdict(result),
        "conversation": attempt.conversation.model_dump(mode="json"),
    }
    usage = response.get("usage") or {}
    return TrialExecution(
        status, reward, gap, evidence, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
    )


def run_trials(
    db: DifficultyDb,
    store: ObjectStore,
    *,
    panel_id: str,
    config: SolverConfig,
    tasks: Mapping[str, TaskSpec],
    client: ChatClient,
    grader: Callable[[TaskSpec, GradingAttempt], GradeResult],
    trace_root: str,
    iris_job_id: str | None,
    lease_ttl: int = DEFAULT_LEASE_TTL,
) -> int:
    """Publish missing trials, preserving completed receipts and retrying infrastructure errors.

    An interruption after upload may leave an unreferenced immutable trace; its missing SQL slot
    remains safe to resume. Lease ownership is fenced when each SQL receipt commits.
    """
    panel = db.panel(panel_id)
    trace_path = StoragePath.parse(trace_root)
    written = 0
    with db.cell_lease(panel_id, config, str(uuid4()), iris_job_id, lease_ttl) as lease:
        for key, attempt_idx in db.missing(panel, config):
            task = tasks[key]
            if task.id != parse_task_key(key).task_id:
                raise ValueError("Task identity differs from selected panel member")
            started = monotonic()
            outcome = execute_trial(task, config, client, grader)
            evidence = outcome.evidence | {
                "panel_id": panel_id,
                "task_key": key,
                "solver": config.request,
                "solver_fingerprint": config.fingerprint,
                "attempt_idx": attempt_idx,
            }
            data = (json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
            digest = sha256_bytes(data)
            uri, trace_sha = store.write_bytes_immutable(str(trace_path / f"{digest}.jsonl"), data, digest)
            trial = Trial(
                panel_id,
                parse_task_key(key),
                config.solver_id,
                config.fingerprint,
                attempt_idx,
                outcome.status,
                outcome.reward,
                outcome.gap,
                uri,
                trace_sha,
                outcome.prompt_tokens,
                outcome.completion_tokens,
                round((monotonic() - started) * 1000),
            )
            db.write_trial(lease, trial, lease_ttl)
            written += 1
    return written


def run_with_runtime(
    db: DifficultyDb,
    store: ObjectStore,
    *,
    panel_id: str,
    config: SolverConfig,
    tasks: Mapping[str, TaskSpec],
    client: OpenAIChatClient,
    deployment: ShellboxConfig,
    trace_root: str,
    iris_job_id: str,
    judge_connection: JudgeConnection | None = None,
) -> int:
    """Own the canonical Shellbox runtime around one cell execution."""

    async def execute() -> int:
        async with deployment.context() as machines:
            # grade_task owns the sync/async grading boundary; the worker runs it off the context loop.
            return await asyncio.to_thread(
                run_trials,
                db,
                store,
                panel_id=panel_id,
                config=config,
                tasks=tasks,
                client=client,
                grader=RuntimeGrader(machines, judge_connection=judge_connection),
                trace_root=trace_root,
                iris_job_id=iris_job_id,
            )

    return asyncio.run(execute())
