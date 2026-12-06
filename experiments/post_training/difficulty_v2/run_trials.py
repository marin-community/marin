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
    """Run missing slots once, retry prior infrastructure errors, and fence every SQL receipt.

    Completed scores and invalid-task receipts are immutable. A process interrupted after trace upload
    may leave an unreferenced content-addressed object; its missing SQL slot is safe to resume.
    """
    panel = db.panel(panel_id)
    written = 0
    with db.cell_lease(panel_id, config, str(uuid4()), iris_job_id, lease_ttl) as lease:
        for key, attempt_idx in db.missing(panel, config):
            task = tasks[key]
            if task.id != parse_task_key(key).task_id:
                raise ValueError("Task identity differs from selected panel member")
            started = monotonic()
            response: dict[str, Any] = {}
            evidence: dict[str, Any] = {"task_key": key, "solver": config.request, "attempt_idx": attempt_idx}
            status, reward, gap = TrialStatus.INFRA_ERROR, None, DifficultyGap.PRODUCTION_HARBOR_TRIALS_PENDING
            try:
                request = chat_request(task) | config.request
            except NotImplementedError as error:
                evidence["error"] = str(error)
            else:
                try:
                    response = client.complete(request)
                except (ConnectionError, TimeoutError) as error:
                    status, gap = TrialStatus.INFRA_ERROR, DifficultyGap.HOSTED_DISPATCH_INTERRUPTED
                    evidence["error"] = str(error)
                else:
                    # Malformed provider responses abort the cell, leaving the slot retryable.
                    choice = response["choices"][0]
                    attempt = GradingAttempt(
                        ConversationTrace(events=(*task.context.events, assistant_message(choice["message"]))),
                        stop_reason=choice.get("finish_reason"),
                    )
                    result = grader(task, attempt)
                    evidence["grade"] = asdict(result)
                    if result.status in {Outcome.GRADED, Outcome.SUBMISSION_FAILURE}:
                        status, reward, gap = TrialStatus.SCORED, result.reward, None
                        if result.status is Outcome.SUBMISSION_FAILURE:
                            reward = 0.0
                    elif result.status is Outcome.INFRA_ERROR:
                        status, gap = TrialStatus.INFRA_ERROR, DifficultyGap.NO_QUALIFIED_MEASUREMENT_RECORDED
                    else:
                        status = TrialStatus.INVALID_TASK
                        gap = (
                            DifficultyGap.NO_EXECUTABLE_GRADER
                            if result.status is Outcome.UNAVAILABLE
                            else DifficultyGap.INVALID_REFERENCE
                        )
                    evidence["conversation"] = attempt.conversation.model_dump(mode="json")
            evidence["response"] = response
            data = (json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
            digest = sha256_bytes(data)
            uri, trace_sha = store.write_bytes_immutable(f"{trace_root.rstrip('/')}/{digest}.jsonl", data, digest)
            usage = response.get("usage") or {}
            trial = Trial(
                panel_id,
                parse_task_key(key),
                config.solver_id,
                config.fingerprint,
                attempt_idx,
                status,
                reward,
                gap,
                uri,
                trace_sha,
                int(usage.get("prompt_tokens", 0)),
                int(usage.get("completion_tokens", 0)),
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
