# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Concrete Stage 5 Daytona EnvBuilder and Stage 6 concurrent RuntimeControlExecutor adapters."""

import asyncio
import tempfile
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from rigging.task_errors import ErrorCategory, ErrorIdentity, RetryDisposition, exception_identity
from shellbox.image import DockerfileSource, RegistryImage
from shellbox.machine import Backend, ExitReason, MachineOperationFailed, UnsupportedMachineSpec, finish_setup
from shellbox.task import MachineFactory
from shellbox.task_errors import ERROR_CATEGORIES
from taskcompendium.runtime.environment import resolve_host_environment, setup_commands

from experiments.post_training.atlas_v2.models import ControlMode, TaskSpec
from experiments.post_training.atlas_v2.stages.build_env import (
    INFRA_FAILURE_CLASS,
    BackendStartProbeResult,
    BackendStartTarget,
    EnvBuildResult,
    UniqueEnvSpec,
)
from experiments.post_training.atlas_v2.stages.runtime_check import (
    ControlFailure,
    ControlRunResult,
)


@dataclass(frozen=True)
class DaytonaBuildOutcome:
    ok: bool
    build_seconds: float
    startup_seconds: float
    snapshot_name: str | None = None
    error: str | None = None


class DaytonaBuildBackend(Protocol):
    """Low-level Daytona image build & cold-start timing backend."""

    def build_and_start(
        self,
        *,
        dockerfile: str,
        declared_startup_timeout: float,
    ) -> DaytonaBuildOutcome: ...


class DaytonaSandboxClient(Protocol):
    """Minimal AsyncDaytona surface required for Stage 5 build & cold-start timing."""

    async def create(self, params: Any, *, timeout: float) -> Any: ...

    async def delete(self, sandbox: Any) -> Any: ...


type SnapshotEnsurer = Callable[[DaytonaSandboxClient, DockerfileSource], Awaitable[str]]


async def _shellbox_ensure_snapshot(
    client: DaytonaSandboxClient,
    source: DockerfileSource | RegistryImage,
    *,
    cpu: int,
    memory: int,
    disk: int,
) -> str:
    # Optional runtime dependency: daytona SDK is installed on Daytona workers, not default local venvs.
    from daytona import Resources  # noqa: PLC0415  # type: ignore[import-not-found]
    from shellbox.backends.daytona.snapshot import SnapshotRequest, ensure_snapshot  # noqa: PLC0415

    request = SnapshotRequest(source=source, resources=Resources(cpu=cpu, memory=memory, disk=disk))
    return await ensure_snapshot(client, request)  # type: ignore[arg-type]


def _build_snapshot_sandbox_params(snapshot_name: str) -> Any:
    # Optional runtime dependency: daytona SDK is installed on Daytona workers, not default local venvs.
    from daytona import CreateSandboxFromSnapshotParams  # noqa: PLC0415  # type: ignore[import-not-found]

    return CreateSandboxFromSnapshotParams(snapshot=snapshot_name)


class DaytonaSdkBuildBackend:
    """Build a Dockerfile as a Daytona snapshot and time a cold start."""

    def __init__(
        self,
        *,
        client_factory: Callable[[], AbstractAsyncContextManager[DaytonaSandboxClient]],
        cpu: int = 2,
        memory: int = 4,
        disk: int = 10,
        snapshot_ensurer: SnapshotEnsurer | None = None,
        params_factory: Callable[[str], Any] = _build_snapshot_sandbox_params,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client_factory = client_factory
        self._cpu = cpu
        self._memory = memory
        self._disk = disk
        self._ensure_snapshot = snapshot_ensurer
        self._params_factory = params_factory
        self._clock = clock

    async def _build_and_start_async(self, *, dockerfile: str, declared_startup_timeout: float) -> DaytonaBuildOutcome:
        with tempfile.TemporaryDirectory() as tmp_dir:
            context_dir = Path(tmp_dir)
            dockerfile_path = context_dir / "Dockerfile"
            dockerfile_path.write_text(dockerfile, encoding="utf-8")
            source = DockerfileSource(context_dir, dockerfile_path)

            t0 = self._clock()
            async with self._client_factory() as client:
                try:
                    if self._ensure_snapshot is not None:
                        snapshot_name = await self._ensure_snapshot(client, source)
                    else:
                        snapshot_name = await _shellbox_ensure_snapshot(
                            client, source, cpu=self._cpu, memory=self._memory, disk=self._disk
                        )
                except (RuntimeError, UnsupportedMachineSpec) as exc:
                    return DaytonaBuildOutcome(
                        ok=False,
                        build_seconds=max(0.0, self._clock() - t0),
                        startup_seconds=0.0,
                        error=str(exc),
                    )
                build_seconds = max(0.0, self._clock() - t0)

                t_start = self._clock()
                sandbox = await client.create(self._params_factory(snapshot_name), timeout=declared_startup_timeout)
                try:
                    return DaytonaBuildOutcome(
                        ok=True,
                        build_seconds=build_seconds,
                        startup_seconds=max(0.0, self._clock() - t_start),
                        snapshot_name=snapshot_name,
                    )
                finally:
                    await client.delete(sandbox)

    def build_and_start(
        self,
        *,
        dockerfile: str,
        declared_startup_timeout: float,
    ) -> DaytonaBuildOutcome:
        return asyncio.run(
            self._build_and_start_async(dockerfile=dockerfile, declared_startup_timeout=declared_startup_timeout)
        )


class DaytonaEnvBuilder:
    """Report Daytona build and cold-start timing for an Atlas environment."""

    def __init__(self, backend: DaytonaBuildBackend) -> None:
        self._backend = backend

    def build_and_time(self, env: UniqueEnvSpec) -> EnvBuildResult:
        outcome = self._backend.build_and_start(
            dockerfile=env.dockerfile,
            declared_startup_timeout=env.declared_startup_timeout,
        )
        return EnvBuildResult(
            env_digest=env.env_digest,
            status="ready" if outcome.ok else "build_failed",
            build_seconds=outcome.build_seconds,
            startup_seconds=outcome.startup_seconds,
            declared_startup_timeout=env.declared_startup_timeout,
            snapshot_name=outcome.snapshot_name,
            error=outcome.error,
        )


def _classify_environment_defect(message: str) -> str | None:
    """Return the environment defect a provider message names, if any."""
    lowered = message.lower()
    if "exceeds maximum allowed size" in lowered or "snapshot size" in lowered:
        return "snapshot_size_exceeded"
    if "manifest" in lowered or "pull" in lowered or "not found" in lowered or "no matching manifest" in lowered:
        return "image_pull_failed"
    return None


def _provider_identity(error: BaseException) -> ErrorIdentity:
    if isinstance(error, MachineOperationFailed) and error.failure is not None:
        return error.failure
    return exception_identity(error, categories=ERROR_CATEGORIES)


def _classify_start_probe_failure(error: BaseException) -> str:
    """Name the probe failure class; provider and transport failures are INFRA rather than task defects."""
    identity = _provider_identity(error)
    if identity.category is ErrorCategory.INFRASTRUCTURE or identity.retry_disposition is RetryDisposition.TRANSIENT:
        return INFRA_FAILURE_CLASS
    return _classify_environment_defect(str(error)) or INFRA_FAILURE_CLASS


class DaytonaStartProber:
    """Measure the admitted Daytona machine through Shellbox and TaskCompendium setup."""

    def __init__(self, factory: MachineFactory, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._factory = factory
        self._clock = clock

    async def _probe_async(self, target: BackendStartTarget) -> BackendStartProbeResult:
        result = BackendStartProbeResult.unprobed(target)
        if target.backend != Backend.DAYTONA.value:
            return result

        started = self._clock()
        spec = replace(target.machine_spec, startup_timeout=target.declared_startup_timeout)
        machine = None
        try:
            async with asyncio.timeout(target.declared_startup_timeout):
                spec = await asyncio.to_thread(resolve_host_environment, target.requirements, spec, {})
                machine = await self._factory.create(spec)
                for index, command in enumerate(
                    setup_commands(target.requirements, spec, timeout=spec.startup_timeout, env=spec.env)
                ):
                    completed = await machine.run(command)
                    if completed.reason == ExitReason.TIMED_OUT:
                        raise TimeoutError("Setup exceeded the declared startup timeout")
                    if completed.exit_code != 0:
                        return replace(
                            result,
                            status="setup_failed",
                            startup_seconds=self._clock() - started,
                            failure_class="setup_command_failed",
                            error=f"setup_commands[{index}] exited {completed.exit_code}",
                        )
                await finish_setup(machine, spec)
                return replace(result, status="ready", startup_seconds=self._clock() - started)
        except TimeoutError as error:
            if machine is None:
                # The provider never started a sandbox, so nothing about the task or environment was measured.
                return replace(
                    result,
                    status="start_failed",
                    startup_seconds=self._clock() - started,
                    failure_class=INFRA_FAILURE_CLASS,
                    error=str(error) or "Daytona never started the sandbox within the declared startup timeout",
                )
            return replace(
                result,
                status="timeout_undersized",
                startup_seconds=self._clock() - started,
                failure_class="startup_timeout",
                error=str(error) or "Daytona startup exceeded the declared timeout",
            )
        except (RuntimeError, UnsupportedMachineSpec) as error:
            return replace(
                result,
                status="start_failed",
                startup_seconds=self._clock() - started,
                failure_class=_classify_start_probe_failure(error),
                error=str(error),
            )
        finally:
            if machine is not None:
                await machine.close()

    def probe_start(self, target: BackendStartTarget) -> BackendStartProbeResult:
        return asyncio.run(self._probe_async(target))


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
