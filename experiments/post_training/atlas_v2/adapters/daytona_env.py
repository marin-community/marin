# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Concrete Stage 5 Daytona EnvBuilder and Stage 6 concurrent RuntimeControlExecutor adapters."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

from experiments.post_training.atlas_v2.models import ControlMode, TaskSpec
from experiments.post_training.atlas_v2.stages.build_env import EnvBuildResult, UniqueEnvSpec
from experiments.post_training.atlas_v2.stages.runtime_check import (
    ControlFailure,
    ControlRunResult,
)


@dataclass(frozen=True)
class DaytonaBuildOutcome:
    ok: bool
    build_seconds: float
    startup_seconds: float
    ghcr_uri: str | None = None
    error: str | None = None


class DaytonaBuildBackend(Protocol):
    """Low-level Daytona image build & cold-start timing backend."""

    def build_and_start(
        self,
        *,
        env_digest: str,
        dockerfile: str,
        declared_startup_timeout: float,
        push_ghcr: bool,
    ) -> DaytonaBuildOutcome: ...


class DaytonaEnvBuilder:
    """Stage 5 EnvBuilder adapter delegating to a DaytonaBuildBackend."""

    def __init__(self, backend: DaytonaBuildBackend) -> None:
        self._backend = backend

    def build_and_time(self, env: UniqueEnvSpec, *, push_ghcr: bool = False) -> EnvBuildResult:
        outcome = self._backend.build_and_start(
            env_digest=env.env_digest,
            dockerfile=env.dockerfile,
            declared_startup_timeout=env.declared_startup_timeout,
            push_ghcr=push_ghcr,
        )
        return EnvBuildResult(
            env_digest=env.env_digest,
            status="ready" if outcome.ok else "build_failed",
            build_seconds=outcome.build_seconds,
            startup_seconds=outcome.startup_seconds,
            declared_startup_timeout=env.declared_startup_timeout,
            ghcr_uri=outcome.ghcr_uri,
            error=outcome.error,
        )


@dataclass(frozen=True)
class GradeExecutionResult:
    reward: float | None
    exit_code: int
    stderr: str = ""
    traceback: str = ""
    backend_log: str = ""


class TaskGraderBackend(Protocol):
    """Executes one grading trial on the assigned backend (local, shellbox, or daytona)."""

    def grade(self, *, task: TaskSpec, submission: str, backend: str) -> GradeExecutionResult: ...


@dataclass(frozen=True)
class _SingleTaskControlOutcome:
    noop_false_positive: bool
    oracle_passed: bool
    failures: list[ControlFailure]


class ConcurrentRuntimeControlExecutor:
    """Stage 6 RuntimeControlRunner executing no-op + oracle controls concurrently up to max_concurrency."""

    def __init__(self, grader_backend: TaskGraderBackend) -> None:
        self._grader = grader_backend

    def _run_one(
        self,
        task: TaskSpec,
        *,
        backend: str,
        control_mode: ControlMode,
    ) -> _SingleTaskControlOutcome:
        noop_fp = False
        oracle_passed = False
        failures: list[ControlFailure] = []

        try:
            res = self._grader.grade(task=task, submission="", backend=backend)
            if res.exit_code != 0 or res.reward is None:
                failures.append(
                    ControlFailure(
                        task_id=task.task_id,
                        control_kind="infra",
                        reward=res.reward,
                        exit_code=res.exit_code,
                        stderr=res.stderr,
                        traceback=res.traceback,
                        backend_log=res.backend_log,
                    )
                )
            elif res.reward != 0.0:
                noop_fp = True
                failures.append(
                    ControlFailure(
                        task_id=task.task_id,
                        control_kind="noop",
                        reward=res.reward,
                        exit_code=res.exit_code,
                        stderr=res.stderr or f"no-op submission scored {res.reward} != 0.0",
                        backend_log=res.backend_log,
                    )
                )
        except Exception as exc:
            failures.append(
                ControlFailure(
                    task_id=task.task_id,
                    control_kind="infra",
                    reward=None,
                    exit_code=-1,
                    stderr=str(exc),
                    traceback=repr(exc),
                )
            )

        if control_mode == ControlMode.NOOP_AND_ORACLE and task.reference_solution is not None:
            try:
                res = self._grader.grade(task=task, submission=task.reference_solution, backend=backend)
                if res.exit_code != 0 or res.reward is None:
                    failures.append(
                        ControlFailure(
                            task_id=task.task_id,
                            control_kind="infra",
                            reward=res.reward,
                            exit_code=res.exit_code,
                            stderr=res.stderr,
                            traceback=res.traceback,
                            backend_log=res.backend_log,
                        )
                    )
                elif res.reward < 1.0:
                    failures.append(
                        ControlFailure(
                            task_id=task.task_id,
                            control_kind="oracle",
                            reward=res.reward,
                            exit_code=res.exit_code,
                            stderr=res.stderr or f"oracle submission scored {res.reward} < 1.0",
                            backend_log=res.backend_log,
                        )
                    )
                else:
                    oracle_passed = True
            except Exception as exc:
                failures.append(
                    ControlFailure(
                        task_id=task.task_id,
                        control_kind="infra",
                        reward=None,
                        exit_code=-1,
                        stderr=str(exc),
                        traceback=repr(exc),
                    )
                )

        return _SingleTaskControlOutcome(
            noop_false_positive=noop_fp,
            oracle_passed=oracle_passed,
            failures=failures,
        )

    def run_controls(
        self,
        *,
        tasks: list[TaskSpec],
        env_output: dict[str, Any],
        backend: str,
        control_mode: ControlMode,
        max_concurrency: int,
    ) -> ControlRunResult:
        if not tasks:
            return ControlRunResult(
                controls_tested=0,
                noop_false_positives=0,
                oracle_tested=0,
                oracle_pass_rate=None,
                failures=[],
            )

        workers = max(1, min(max_concurrency, len(tasks)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(
                pool.map(
                    lambda t: self._run_one(t, backend=backend, control_mode=control_mode),
                    tasks,
                )
            )

        noop_fps = sum(1 for o in outcomes if o.noop_false_positive)
        oracle_eligible = [
            t for t in tasks if control_mode == ControlMode.NOOP_AND_ORACLE and t.reference_solution is not None
        ]
        oracle_passed = sum(1 for o in outcomes if o.oracle_passed)
        all_failures = [f for o in outcomes for f in o.failures]
        oracle_pass_rate = (oracle_passed / len(oracle_eligible)) if oracle_eligible else None

        return ControlRunResult(
            controls_tested=len(tasks),
            noop_false_positives=noop_fps,
            oracle_tested=len(oracle_eligible),
            oracle_pass_rate=oracle_pass_rate,
            failures=all_failures,
        )
