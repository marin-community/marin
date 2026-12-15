# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""D2: bounded, resumable trials using canonical agent execution and grading."""

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from time import monotonic
from typing import Any
from uuid import uuid4

import openai
from finestore.rl.difficulty import DifficultyGap
from pydantic_core import to_jsonable_python
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat import ChatModel, _rejects_context_length
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.models import (
    ContextRejected,
    GradedRolloutInterrupted,
    RolloutOperation,
    TaskRolloutSpec,
    TraceMode,
)
from rolloutengine.validation import task_machine_reason
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.machine import UnsupportedMachineSpec
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import TaskSpec, VerifyitGrader, grader_environment, grades_with_judge
from taskcompendium.task_key import parse_task_key
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.atlas_v2.models import sha256_bytes
from experiments.post_training.atlas_v2.storage import ObjectStore
from experiments.post_training.difficulty_v2.db import DifficultyDb
from experiments.post_training.difficulty_v2.models import SolverConfig, Trial, TrialStatus

DEFAULT_LEASE_TTL = 3600
HARNESS = "shell"


@dataclass(frozen=True)
class TrialExecution:
    status: TrialStatus
    reward: float | None
    gap: DifficultyGap | None
    evidence: dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _is_context_rejection(error: BaseException | None) -> bool:
    if isinstance(error, ContextRejected):
        return True
    return isinstance(error, openai.BadRequestError) and _rejects_context_length(error)


def classified_execution(
    grade: GradeResult, evidence: dict[str, Any], prompt_tokens: int, completion_tokens: int
) -> TrialExecution:
    if grade.status in {Outcome.GRADED, Outcome.SUBMISSION_FAILURE}:
        return TrialExecution(
            TrialStatus.SCORED,
            0.0 if grade.status is Outcome.SUBMISSION_FAILURE else grade.reward,
            None,
            evidence,
            prompt_tokens,
            completion_tokens,
        )
    if grade.status is Outcome.INFRA_ERROR:
        return TrialExecution(
            TrialStatus.INFRA_ERROR,
            None,
            DifficultyGap.NO_QUALIFIED_MEASUREMENT_RECORDED,
            evidence,
            prompt_tokens,
            completion_tokens,
        )
    # A verifier's INVALID_TASK can cover missing resources or invalid configuration as well as a bad reference.
    gap = (
        DifficultyGap.NO_EXECUTABLE_GRADER
        if grade.status is Outcome.UNAVAILABLE
        else DifficultyGap.NO_QUALIFIED_MEASUREMENT_RECORDED
    )
    return TrialExecution(TrialStatus.INVALID_TASK, None, gap, evidence, prompt_tokens, completion_tokens)


@dataclass(frozen=True)
class RuntimeExecutor:
    machines: ShellboxContext
    client: openai.AsyncOpenAI
    config: SolverConfig
    judge_connection: JudgeConnection | None = None

    async def __call__(self, task: TaskSpec) -> TrialExecution:
        runtime = self.config.runtime
        if grades_with_judge(task.grader) and self.judge_connection is None:
            raise ValueError("Judge tasks require an explicit judge connection before solver dispatch")
        if self.judge_connection is not None and self.judge_connection.base_url != runtime.judge_base_url:
            raise ValueError("Judge route differs from the fingerprinted runtime configuration")
        host_judge = isinstance(task.grader, VerifyitGrader) and grades_with_judge(task.grader)
        spec = TaskRolloutSpec(
            task=task,
            harness=HARNESS,
            limits=runtime.limits,
            trace=TraceMode.MESSAGES,
            task_machine=runtime.machine if task_machine_reason(task) is not None else None,
            verifier_machine=runtime.machine if grader_environment(task.grader) is not None and not host_judge else None,
            judge_connection=self.judge_connection,
        )
        engine = RolloutEngine(self.machines, {HARNESS: ShellHarness(command_timeout=runtime.command_timeout)})
        model = ChatModel(
            client=self.client,
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            extra_body={"temperature": self.config.temperature},
        )
        interrupted_gap: DifficultyGap | None = None
        interrupted_status: TrialStatus | None = None
        try:
            result = await engine.run_task(spec, model)
            rollout, grade = result.rollout, result.grade
        except UnsupportedMachineSpec as error:
            grade = GradeResult(Outcome.UNAVAILABLE, None, str(error))
            return TrialExecution(
                TrialStatus.INVALID_TASK,
                None,
                DifficultyGap.SHARED_EXECUTOR_REQUIRED,
                {
                    "grade": to_jsonable_python(grade, bytes_mode="base64"),
                    "error": {"type": type(error).__name__, "message": str(error)},
                },
            )
        except GradedRolloutInterrupted as error:
            # Preserve partial transcripts, while an interrupted attempt never supplies a solver score.
            rollout = error.rollout
            if error.operation is RolloutOperation.MODEL and _is_context_rejection(error.__cause__):
                grade = GradeResult(Outcome.INVALID_TASK, None, str(error))
                interrupted_status = TrialStatus.INVALID_TASK
                interrupted_gap = DifficultyGap.PROTOCOL_INPUT_BUDGET_EXCEEDED
            else:
                grade = GradeResult(Outcome.INFRA_ERROR, None, str(error))
                interrupted_gap = (
                    DifficultyGap.HOSTED_DISPATCH_INTERRUPTED
                    if error.operation is RolloutOperation.MODEL
                    else DifficultyGap.NO_QUALIFIED_MEASUREMENT_RECORDED
                )
        evidence = {
            "grade": to_jsonable_python(grade, bytes_mode="base64"),
            "rollout": to_jsonable_python(rollout, bytes_mode="base64"),
        }
        turns = [step.turn for conversation in rollout.conversations for step in conversation.steps]
        execution = classified_execution(
            grade,
            evidence,
            sum(turn.usage.prompt_tokens for turn in turns if turn.usage is not None),
            sum(turn.usage.completion_tokens for turn in turns if turn.usage is not None),
        )
        if interrupted_gap is not None:
            execution = replace(execution, gap=interrupted_gap)
        if interrupted_status is not None:
            execution = replace(execution, status=interrupted_status)
        return execution


async def run_trials(
    db: DifficultyDb,
    store: ObjectStore,
    *,
    panel_id: str,
    config: SolverConfig,
    tasks: Mapping[str, TaskSpec],
    execute: Callable[[TaskSpec], Awaitable[TrialExecution]],
    trace_root: str,
    iris_job_id: str | None,
    lease_ttl: int = DEFAULT_LEASE_TTL,
    concurrency: int = 1,
) -> int:
    """Publish missing trials; persist evidence only while this worker owns the cell lease."""
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    runtime = config.runtime.limits
    if runtime.attempt_timeout is None or runtime.attempt_timeout + runtime.cleanup_timeout >= lease_ttl:
        raise ValueError("An explicit attempt and cleanup deadline must fit within the cell lease")
    panel = db.panel(panel_id)
    trace_path = StoragePath.parse(trace_root)
    written = 0
    with db.cell_lease(panel_id, config, str(uuid4()), iris_job_id, lease_ttl) as lease:
        pending = list(db.missing(panel, config))
        for key, _ in pending:
            task = tasks[key]
            if task.id != parse_task_key(key).task_id:
                raise ValueError("Task identity differs from selected panel member")

        write_lock = asyncio.Lock()

        async def run_one(key: str, attempt_idx: int) -> None:
            nonlocal written
            task = tasks[key]
            started = monotonic()
            outcome = await execute(task)
            evidence = outcome.evidence | {
                "panel_id": panel_id,
                "task_key": key,
                "solver": config.to_json(),
                "solver_fingerprint": config.fingerprint,
                "attempt_idx": attempt_idx,
            }
            data = (json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
            digest = sha256_bytes(data)
            uri, trace_sha = await asyncio.to_thread(
                store.write_bytes_immutable, str(trace_path / f"{digest}.jsonl"), data, digest
            )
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
            async with write_lock:
                await asyncio.to_thread(db.write_trial, lease, trial, lease_ttl)
                written += 1

        if concurrency == 1:
            for key, attempt_idx in pending:
                await run_one(key, attempt_idx)
        else:
            semaphore = asyncio.Semaphore(concurrency)

            async def bounded(key: str, attempt_idx: int) -> None:
                async with semaphore:
                    await run_one(key, attempt_idx)

            async with asyncio.TaskGroup() as group:
                for key, attempt_idx in pending:
                    group.create_task(bounded(key, attempt_idx))
    return written


def run_with_runtime(
    db: DifficultyDb,
    store: ObjectStore,
    *,
    panel_id: str,
    config: SolverConfig,
    tasks: Mapping[str, TaskSpec],
    client: openai.AsyncOpenAI,
    deployment: ShellboxConfig,
    trace_root: str,
    iris_job_id: str,
    judge_connection: JudgeConnection | None = None,
    concurrency: int = 1,
) -> int:
    """Own machines, agent tools, grading and cleanup on the same event loop."""

    async def execute() -> int:
        async with client, deployment.context() as machines:
            return await run_trials(
                db,
                store,
                panel_id=panel_id,
                config=config,
                tasks=tasks,
                execute=RuntimeExecutor(machines, client, config, judge_connection),
                trace_root=trace_root,
                iris_job_id=iris_job_id,
                concurrency=concurrency,
            )

    return asyncio.run(execute())
