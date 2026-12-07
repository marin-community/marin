# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Concrete Stage 5 Daytona EnvBuilder and Stage 6 concurrent RuntimeControlExecutor adapters."""

import asyncio
import math
import shlex
import tempfile
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from shellbox.image import DockerfileSource, RegistryImage
from shellbox.machine import Backend
from taskcompendium.runtime.environment import UnsupportedMachineSpec

from experiments.post_training.atlas_v2.models import ControlMode, TaskSpec
from experiments.post_training.atlas_v2.stages.build_env import (
    DEFAULT_DAYTONA_RUNTIME,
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


class DaytonaSandboxClient(Protocol):
    """Minimal AsyncDaytona surface required for Stage 5 build & cold-start timing."""

    async def create(self, params: Any) -> Any: ...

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
    """Concrete DaytonaBuildBackend reusing shellbox.backends.daytona.snapshot.ensure_snapshot."""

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

    async def _build_and_start_async(self, *, dockerfile: str) -> DaytonaBuildOutcome:
        with tempfile.TemporaryDirectory() as tmp_dir:
            context_dir = Path(tmp_dir)
            dockerfile_path = context_dir / "Dockerfile"
            dockerfile_path.write_text(dockerfile, encoding="utf-8")
            source = DockerfileSource(context_dir, dockerfile_path)

            t0 = self._clock()
            build_seconds = 0.0
            try:
                async with self._client_factory() as client:
                    if self._ensure_snapshot is not None:
                        snapshot_name = await self._ensure_snapshot(client, source)
                    else:
                        snapshot_name = await _shellbox_ensure_snapshot(
                            client, source, cpu=self._cpu, memory=self._memory, disk=self._disk
                        )
                    build_seconds = max(0.0, self._clock() - t0)

                    t_start = self._clock()
                    sandbox = await client.create(self._params_factory(snapshot_name))
                    startup_seconds = max(0.0, self._clock() - t_start)
                    try:
                        return DaytonaBuildOutcome(
                            ok=True,
                            build_seconds=build_seconds,
                            startup_seconds=startup_seconds,
                            snapshot_name=snapshot_name,
                            ghcr_uri=None,
                        )
                    finally:
                        await client.delete(sandbox)
            except (RuntimeError, ValueError, UnsupportedMachineSpec) as exc:
                # RuntimeError = Daytona BUILD_FAILED/ERROR; ValueError/UnsupportedMachineSpec = shellbox rejection.
                elapsed = max(0.0, self._clock() - t0)
                return DaytonaBuildOutcome(
                    ok=False,
                    build_seconds=build_seconds or elapsed,
                    startup_seconds=0.0,
                    error=str(exc),
                )

    def build_and_start(
        self,
        *,
        env_digest: str,
        dockerfile: str,
        declared_startup_timeout: float,
        push_ghcr: bool,
    ) -> DaytonaBuildOutcome:
        return asyncio.run(self._build_and_start_async(dockerfile=dockerfile))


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
            snapshot_name=outcome.snapshot_name,
            ghcr_uri=outcome.ghcr_uri,
            error=outcome.error,
        )


def _classify_start_probe_error(message: str) -> str:
    lowered = message.lower()
    if "exceeds maximum allowed size" in lowered or "snapshot size" in lowered:
        return "snapshot_size_exceeded"
    if "manifest" in lowered or "pull" in lowered or "not found" in lowered or "no matching manifest" in lowered:
        return "image_pull_failed"
    if "timeout" in lowered or "timed out" in lowered:
        return "startup_timeout"
    return "start_error"


type RegistrySnapshotEnsurer = Callable[[DaytonaSandboxClient, RegistryImage, int, int, int], Awaitable[str]]
type SandboxCommandRunner = Callable[[Any, str], Awaitable[tuple[int, str]]]


async def _daytona_exec_command(sandbox: Any, command: str) -> tuple[int, str]:
    response = await sandbox.process.exec(command)
    exit_code = int(getattr(response, "exit_code", 0))
    output = str(getattr(response, "result", "") or "")
    return exit_code, output


class DaytonaSdkStartProber:
    """Stage 5 BackendStartProber verifying Daytona snapshot start + setup commands for admitted targets."""

    def __init__(
        self,
        *,
        client_factory: Callable[[], AbstractAsyncContextManager[DaytonaSandboxClient]],
        snapshot_ensurer: RegistrySnapshotEnsurer | None = None,
        params_factory: Callable[[str], Any] = _build_snapshot_sandbox_params,
        command_runner: SandboxCommandRunner = _daytona_exec_command,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client_factory = client_factory
        self._snapshot_ensurer = snapshot_ensurer
        self._params_factory = params_factory
        self._command_runner = command_runner
        self._clock = clock

    async def _probe_async(self, target: BackendStartTarget) -> BackendStartProbeResult:
        if target.backend != Backend.DAYTONA.value or "@sha256:" not in target.image:
            return BackendStartProbeResult(
                signature_digest=target.signature_digest,
                image=target.image,
                backend=target.backend,
                machine_role=target.machine_role,
                status="ready",
                startup_seconds=0.0,
                declared_startup_timeout=target.declared_startup_timeout,
            )

        cpu = target.cpus or DEFAULT_DAYTONA_RUNTIME.cpus or 2
        memory = math.ceil((target.memory_mb or DEFAULT_DAYTONA_RUNTIME.memory_mb or 4096) / 1024)
        disk = math.ceil((target.storage_mb or DEFAULT_DAYTONA_RUNTIME.storage_mb or 10240) / 1024)
        t0 = self._clock()
        snapshot_name: str | None = None
        try:
            async with self._client_factory() as client:
                image = RegistryImage(target.image)
                if self._snapshot_ensurer is not None:
                    snapshot_name = await self._snapshot_ensurer(client, image, cpu, memory, disk)
                else:
                    snapshot_name = await _shellbox_ensure_snapshot(client, image, cpu=cpu, memory=memory, disk=disk)
                sandbox = await client.create(self._params_factory(snapshot_name))
                try:
                    for idx, script in enumerate(target.setup_commands):
                        exit_code, output = await self._command_runner(sandbox, f"sh -c {shlex.quote(script)}")
                        if exit_code != 0:
                            elapsed = max(0.0, self._clock() - t0)
                            return BackendStartProbeResult(
                                signature_digest=target.signature_digest,
                                image=target.image,
                                backend=target.backend,
                                machine_role=target.machine_role,
                                status="setup_failed",
                                startup_seconds=elapsed,
                                declared_startup_timeout=target.declared_startup_timeout,
                                failure_class="setup_command_failed",
                                snapshot_name=snapshot_name,
                                error=f"setup_commands[{idx}] exited {exit_code}: {output.strip()[:512]}",
                            )
                    elapsed = max(0.0, self._clock() - t0)
                    return BackendStartProbeResult(
                        signature_digest=target.signature_digest,
                        image=target.image,
                        backend=target.backend,
                        machine_role=target.machine_role,
                        status="ready",
                        startup_seconds=elapsed,
                        declared_startup_timeout=target.declared_startup_timeout,
                        snapshot_name=snapshot_name,
                    )
                finally:
                    await client.delete(sandbox)
        except (RuntimeError, ValueError, TimeoutError, UnsupportedMachineSpec) as exc:
            elapsed = max(0.0, self._clock() - t0)
            msg = str(exc)
            return BackendStartProbeResult(
                signature_digest=target.signature_digest,
                image=target.image,
                backend=target.backend,
                machine_role=target.machine_role,
                status="start_failed",
                startup_seconds=elapsed,
                declared_startup_timeout=target.declared_startup_timeout,
                failure_class=_classify_start_probe_error(msg),
                snapshot_name=snapshot_name,
                error=msg,
            )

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
