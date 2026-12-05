# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execute original TaskSpecs within Harbor's trial lifecycle and verdict contract."""

import asyncio
import importlib.metadata
import hashlib
import json
import os
import sys
import time
from collections.abc import Mapping
from tempfile import TemporaryDirectory
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Literal

from upath import UPath

from rigging.filesystem.storage_path import StoragePath
from rolloutengine.machines import grading_machine_factory, prepare_machine, task_machine
from rolloutengine.models import MachineRuntimeSpec, RolloutLimits
from shellbox.backends.daytona.machine import DaytonaDeclarativeMachineFactory
from shellbox.backends.daytona.provider import ProviderWaitPolicy
from shellbox.backends.local.machine import SYSTEM_DIRECTORIES, LocalMachineFactory
from shellbox.image import DockerfileSource, RegistryImage
from shellbox.machine import (
    Backend,
    ExitReason,
    DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES,
    Command,
    HostImage,
    Machine,
    MachineFactory,
    MachineSpec,
    NetworkPolicy,
    ProcessMachine,
    ProcessSession,
    ResourceLimit,
    ResourceLimitExceeded,
    UnsupportedMachineSpec,
)
from taskcompendium.grading import parse_grade_result
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome, verdict_bytes
from taskcompendium.harbor.adapter import (
    TASK_SPEC_FILE,
    actor_machine_required,
    require_trial_budget,
    unsupported_harbor_contract,
)
from taskcompendium.identity import canonical_sha256, task_spec_json, task_spec_sha256
from taskcompendium.integrity import MultiSweDeliveryContract, RootDeliveryContract
from taskcompendium.harbor.protected_runtime import (
    RUNTIME_OBSERVATION_TIMEOUT,
    RuntimeRole,
    read_runtime_binding,
)
from taskcompendium.harbor.runtime import TaskNetworkPolicyReceipt, TaskSpecRuntimeBinding, read_source_runtime
from taskcompendium.pipeline.resource_calibration import INITIAL_REQUIREMENTS
from taskcompendium.models import (
    DockerBuildExecution,
    ExecutionRequirements,
    ScriptGrader,
    TaskSpec,
    VerifyitGrader,
    judge_spec,
)
from taskcompendium.runtime.grading import (
    VERDICT_PATH,
    grade_empty_in_sandbox,
    grade_in_sandbox,
)
from taskcompendium.runtime.docker_build import materialize_docker_build
from taskcompendium.runtime.output_capture import captured_output_files
from taskcompendium.runtime.oracle import oracle_actor_required, oracle_environment
from verifyit.modes.grade_judge import (
    API_KEY_ENV,
    BASE_URL_ENV,
    MODEL_ENV,
    JudgeConnection,
    JudgeEndpointLocation,
)

from harbor.agents.taskcompendium import (
    TaskSpecAgent,
    TaskSpecChatAgent,
    TaskSpecEmptyAgent,
    TaskSpecOracleAgent,
    empty_attempt,
)
from harbor.environments.base import SandboxDiskFullError
from harbor.environments.local import local_disk_pool, local_machine_factory
from harbor.environments.daytona_admission import admit_create
from harbor.environments.resource_policies import validate_local_resources
from harbor.host_capabilities import MODEL_CREDENTIALS, MODEL_RELAY_PORT
from harbor.environments.model_relay import ModelRelay, start_model_relay, start_model_relays
from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.result import TimingInfo
from harbor.models.verifier.result import VerifierResult
from harbor.resource_usage import (
    MachineResourceCounters,
    resource_counters,
    write_resource_usage,
)
from harbor.runtime_observation import observe_runtime
from harbor.trial.errors import (
    AgentTimeoutError,
    EnvironmentStartTimeoutError,
    RuntimeServiceError,
    VerifierTimeoutError,
)
from harbor.trial.hooks import TrialEvent
from harbor.trial.trial import Trial
from harbor.utils.artifact_writer import get_artifact_writer
from harbor.verifier.verifier import VerifierRuntimeError, structured_rewards


class _MeasuredMachine:
    """Retain the grader's actual structured verdict as a production trial artifact."""

    def __init__(
        self,
        machine: Machine,
        verdicts: list[bytes],
        usage_path,
        initial: dict[str, int],
        download_evidence_dir: UPath | None = None,
    ):
        self.machine, self.verdicts = machine, verdicts
        self.usage_path, self.initial = usage_path, initial
        self.started = time.monotonic()
        self.usage_written = False
        self.download_evidence_dir = download_evidence_dir
        self.download_evidence: list[dict] = []

    @classmethod
    async def start(cls, machine: Machine, verdicts: list[bytes], usage_path, download_evidence_dir: UPath | None = None):
        initial = await resource_counters(MachineResourceCounters(machine))
        return cls(machine, verdicts, usage_path, initial, download_evidence_dir)

    async def finish_usage(self) -> None:
        if self.usage_written:
            return
        self.usage_written = True
        await write_resource_usage(
            MachineResourceCounters(self.machine),
            self.usage_path,
            self.initial,
            self.started,
        )

    async def run(self, command: Command):
        try:
            return await self.machine.run(command)
        except ResourceLimitExceeded as error:
            if error.resource == ResourceLimit.DISK:
                raise SandboxDiskFullError(str(error)) from error
            raise

    async def upload(self, source: Path, target: str) -> None:
        await self.machine.upload(source, target)

    async def open_process(self, command: Command) -> ProcessSession:
        if not isinstance(self.machine, ProcessMachine):
            raise UnsupportedMachineSpec("The wrapped machine does not support persistent processes")
        return await self.machine.open_process(command)

    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)
        if self.download_evidence_dir is not None:
            data = target.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            name = digest + (".tar" if source.endswith(".tar") else ".bin")
            await _persist(self.download_evidence_dir / name, data)
            self.download_evidence.append({"source": source, "file": name, "sha256": digest, "bytes": len(data)})
            await _persist(self.download_evidence_dir / "index.json", json.dumps(self.download_evidence, indent=2) + "\n")
        if source == VERDICT_PATH:
            self.verdicts.append(target.read_bytes())

    async def close(self) -> None:
        try:
            await self.finish_usage()
        finally:
            await self.machine.close()


class _CleanupTrackedMachine:
    """Keep failed or interrupted nested teardown visible to Trial finalization."""

    def __init__(self, machine: Machine, trial: "TaskSpecTrial"):
        self.machine, self.trial = machine, trial
        trial._open_machines.add(self)

    async def run(self, command: Command):
        return await self.machine.run(command)

    async def upload(self, source: Path, target: str) -> None:
        await self.machine.upload(source, target)

    async def open_process(self, command: Command) -> ProcessSession:
        if not isinstance(self.machine, ProcessMachine):
            raise UnsupportedMachineSpec("The wrapped machine does not support persistent processes")
        return await self.machine.open_process(command)

    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)

    async def close(self) -> None:
        await self.machine.close()
        self.trial._open_machines.discard(self)


class _NetworkFactory:
    def __init__(
        self, factory: MachineFactory, trial: "TaskSpecTrial", role: Literal["task_machine", "verifier_machine"]
    ):
        self.factory, self.trial, self.role = factory, trial, role

    @property
    def backend(self):
        return self.factory.backend

    def check_environment(self, requirements, spec):
        self.factory.check_environment(requirements, spec)

    async def create(self, spec: MachineSpec) -> Machine:
        try:
            machine = _CleanupTrackedMachine(await self.factory.create(spec), self.trial)
        except BaseException:
            self.trial._environment_cleanup_failed = True
            raise
        try:
            field = "actor_effective" if self.role == "task_machine" else "verifier_effective"
            self.trial.network_policy = self.trial.network_policy.model_copy(update={field: spec.network})
            await _persist(
                self.trial.paths.trial_dir / "network-policy.json", self.trial.network_policy.model_dump_json()
            )
        except BaseException:
            async with asyncio.timeout(self.trial.config.trial_cleanup_grace_sec):
                await machine.close()
            raise
        return machine


class _TrialMachineFactory:
    def __init__(
        self,
        factory: MachineFactory,
        trial: "TaskSpecTrial",
        relay: ModelRelay | None,
        stack: AsyncExitStack,
        observation_role: RuntimeRole | None,
        usage_path: UPath | None,
    ):
        self.factory, self.trial, self.relay, self.stack = factory, trial, relay, stack
        self.observation_role = observation_role
        self.usage_path = usage_path

    @property
    def backend(self):
        return self.factory.backend

    def check_environment(self, requirements, spec):
        self.factory.check_environment(requirements, spec)

    async def create(self, spec: MachineSpec) -> Machine:
        machine = await self.factory.create(spec)
        try:
            assert self.trial._service_tasks is not None
            await start_model_relays(
                machine,
                self.stack,
                self.trial._service_tasks,
                judge=self.relay,
                candidate=None,
            )
            if self.observation_role is not None:
                await self.trial._observe_runtime(machine, self.observation_role)
            if self.usage_path is None:
                return machine
            measured = await _MeasuredMachine.start(
                machine,
                self.trial.verdicts,
                self.usage_path,
            )
            self.stack.push_async_callback(measured.finish_usage)
        except BaseException:
            async with asyncio.timeout(self.trial.config.trial_cleanup_grace_sec):
                await machine.close()
            raise
        return measured


async def _persist(path, payload: str | bytes) -> None:
    writer = get_artifact_writer()
    future = await writer.submit_required(path, lambda: payload, description="TaskSpec trial artifact")
    await writer.await_write(future)


async def _local_grader_factory(trial: "TaskSpecTrial", options: Mapping[str, Any]) -> LocalMachineFactory:
    """The host-side local factory trusted grader machines run in.

    A Daytona trial's actor and image-backed grader machines run remotely, but its
    framework worker mounts the host's own interpreter read-only and a lock-only grader
    environment installs its packages on the host; both are host-bound by construction
    and Daytona only accepts registry images and build contexts. The 2026-12-04
    Daytona-only grading ruling removed LOCAL for task machines (umoci unpack
    contention), not for these host-bound grader shapes, which unpack no images.

    ``options`` carries the LOCAL factory options (``disk_root``, ``cgroup_parent``,
    ``image_cache``, ``registry_authfile``); an empty mapping fails closed, preserving
    the pre-fix behavior for deployments without host-local options.
    """
    if not options:
        raise UnsupportedMachineSpec(
            "Trusted grader machines are host-bound; this Daytona trial carries no local factory options"
        )
    disk_root = options.get("disk_root")
    if disk_root is None:
        raise ValueError("A host-local trusted grader machine requires an explicit disk_root")
    if trial.local_grader_factory is None:
        factory_kwargs = dict(options)
        del factory_kwargs["disk_root"]
        factory_kwargs["disk_pool"] = await trial._await_phase(
            local_disk_pool(
                trial.task.config.environment,
                disk_root=Path(disk_root),
                cpu_enforcement_policy=trial.config.environment.cpu_enforcement_policy,
                memory_enforcement_policy=trial.config.environment.memory_enforcement_policy,
            ),
            timeout_sec=trial._environment_build_timeout_sec,
            timeout_error=EnvironmentStartTimeoutError("TaskSpec trusted grader disk qualification timed out"),
        )
        factory = local_machine_factory(**factory_kwargs)
        if factory.cgroup_parent is None:
            raise ValueError("Declared TaskSpec CPU and memory require cgroup enforcement")
        trial.local_grader_factory = factory
    return trial.local_grader_factory


class TaskSpecTrial(Trial):
    """Keep TaskSpec execution separate from native Harbor directory lowering."""

    def _init_agent(self) -> None:
        config = self.config.agent
        if config.name not in {"oracle", "nop"}:
            super()._init_agent()
            return
        if config.model_name or config.env or config.skills or config.mcp_servers:
            raise ValueError("TaskSpec controls do not accept candidate settings")
        if config.name == "oracle":
            self.agent = TaskSpecOracleAgent(
                logs_dir=self.paths.agent_dir,
                task_dir=self.task.paths.task_dir,
                protected_values=self.host_capabilities.protected_values,
            )
        else:
            self.agent = TaskSpecEmptyAgent(logs_dir=self.paths.agent_dir)

    def _init_agent_environment(self) -> None:
        self.specification = TaskSpec.model_validate_json((self.task.paths.task_dir / TASK_SPEC_FILE).read_text())
        if isinstance(self.agent, TaskSpecOracleAgent) and self.agent.command is not None:
            self.agent.command.require_task(self.specification)
        self.runtime_binding = read_runtime_binding(self.task.paths.task_dir)
        if self.runtime_binding is not None:
            self.runtime_binding.require_task(self.specification)
        self.source_runtime = read_source_runtime(self.task.paths.task_dir)
        if self.config.task.source_runtime is not None:
            configured_runtime = TaskSpecRuntimeBinding.model_validate(self.config.task.source_runtime)
            if self.source_runtime is not None and configured_runtime != self.source_runtime:
                raise ValueError("Configured source runtime differs from the preserved packet")
            self.source_runtime = configured_runtime
        if self.source_runtime is not None:
            self.source_runtime.require_task(self.specification)
        if self.source_runtime is not None:
            bindings = [self.runtime_binding]
            if isinstance(self.agent, TaskSpecOracleAgent):
                bindings.append(self.agent.command)
            for binding in bindings:
                if binding is not None and binding.runtime_sha256 != self.source_runtime.runtime_sha256:
                    raise ValueError("Oracle/protected runtime differs from the preserved source runtime")
        actor_network = self.source_runtime.network("task_machine") if self.source_runtime else None
        verifier_network = self.source_runtime.network("verifier_machine") if self.source_runtime else None
        required_actor = actor_machine_required(self.specification)
        if isinstance(self.agent, TaskSpecOracleAgent) and self.agent.command is not None:
            required_actor = oracle_actor_required(self.specification)
        self.network_policy = TaskNetworkPolicyReceipt(
            source_runtime_sha256=self.source_runtime.runtime_sha256 if self.source_runtime else None,
            actor_required=required_actor,
            actor_declared=actor_network,
            verifier_declared=verifier_network,
            actor_effective=None,
            verifier_effective=None,
        )
        self.docker_build_execution = (
            DockerBuildExecution.DECLARATIVE
            if self.config.environment.type == EnvironmentType.DAYTONA
            and self.config.environment.kwargs.get("provisioning") == "declarative"
            else DockerBuildExecution.REJECT
        )
        unsupported = unsupported_harbor_contract(self.specification, docker_build=self.docker_build_execution)
        if unsupported is not None:
            raise ValueError(unsupported)
        if not isinstance(self.agent, TaskSpecAgent):
            raise ValueError("Use a harbor.agents.taskcompendium agent for a TaskSpec payload")
        self._owned = AsyncExitStack()
        self._open_machines: set[_CleanupTrackedMachine] = set()
        self._resources_qualified = False
        self._build_sources: dict[str, DockerfileSource] = {}
        self._local_grader_options: Mapping[str, Any] = {}
        self.local_grader_factory: LocalMachineFactory | None = None
        self.machine: _MeasuredMachine | None = None
        self.verdicts: list[bytes] = []
        self.attempt = empty_attempt(self.specification)
        self.shape = ExecutionRequirements(
            cpus=self.task.config.environment.cpus,
            memory_mb=self.task.config.environment.memory_mb,
            storage_mb=self.task.config.environment.storage_mb,
            agent_timeout_sec=self.task.config.agent.timeout_sec,
            verifier_timeout_sec=self.task.config.verifier.timeout_sec,
        )
        require_trial_budget(self.specification, self.shape)
        configuration = self.config.environment
        if configuration.type == EnvironmentType.LOCAL:
            validate_local_resources(
                self.task.config.environment.model_copy(update={"storage_mb": None}),
                cpu_enforcement_policy=configuration.cpu_enforcement_policy,
                memory_enforcement_policy=configuration.memory_enforcement_policy,
            )
        elif self.docker_build_execution != DockerBuildExecution.DECLARATIVE:
            raise ValueError("TaskSpec trials require LOCAL or explicit Daytona declarative provisioning")
        if any(
            value is not None
            for value in (
                configuration.override_cpus,
                configuration.override_memory_mb,
                configuration.override_storage_mb,
                configuration.override_gpus,
                configuration.override_tpu,
            )
        ):
            raise ValueError("TaskSpec trials do not accept resource overrides")
        if configuration.force_build or configuration.mounts or configuration.env:
            raise ValueError("TaskSpec trials do not accept environment or file overrides")
        if (self.config.agent.env.keys() | self.config.verifier.env.keys()) - set(MODEL_CREDENTIALS):
            raise ValueError("TaskSpec transport accepts only host credential declarations")
        if (
            self.config.artifacts
            or self.config.extra_instruction_paths
            or self.config.agent.skills
            or self.config.agent.mcp_servers
        ):
            raise ValueError("TaskSpec trials do not accept additional instructions, tools or artifacts")
        if (
            self._agent_timeout_sec != self.shape.agent_timeout_sec
            or self._verifier_timeout_sec != self.shape.verifier_timeout_sec
        ):
            raise ValueError("TaskSpec trials do not accept timeout overrides or multipliers")
        runtime = MachineRuntimeSpec(
            backend="local" if configuration.type == EnvironmentType.LOCAL else "daytona",
            network=actor_network if actor_network is not None else NetworkPolicy.DENY,
            cpus=self.shape.cpus,
            memory_mb=self.shape.memory_mb,
            storage_mb=self.shape.storage_mb,
            gpus=0,
            user=None,
            startup_timeout=self._environment_build_timeout_sec,
            cleanup_timeout=self.config.trial_cleanup_grace_sec,
        )
        self.runtime = runtime.model_copy(
            update=self.source_runtime.resource_limits("task_machine") if self.source_runtime else {}
        )
        configured_verifier = self.config.task.verifier_execution_requirements
        verifier_shape = self.specification.verifier_execution_requirements
        if configured_verifier is not None:
            configured_verifier = ExecutionRequirements.model_validate(configured_verifier)
            if verifier_shape is not None and verifier_shape != configured_verifier:
                raise ValueError("Verifier transport differs from the published TaskSpec allocation")
            verifier_shape = configured_verifier
        if verifier_shape is None:
            verifier_shape = INITIAL_REQUIREMENTS.model_copy(update={
                **(self.source_runtime.resource_limits("verifier_machine") if self.source_runtime else {}),
                "agent_timeout_sec": self.shape.agent_timeout_sec,
                "verifier_timeout_sec": self.shape.verifier_timeout_sec,
            })
        if any(getattr(verifier_shape, name) != getattr(self.shape, name)
               for name in ("agent_timeout_sec", "verifier_timeout_sec")):
            raise ValueError("Verifier allocation differs from the canonical phase deadlines")
        if self.source_runtime is not None and any(
            getattr(verifier_shape, name) != value
            for name, value in self.source_runtime.resource_limits("verifier_machine").items()
        ):
            raise ValueError("Verifier allocation overrides an original source declaration")
        grader = self.specification.grader
        grader_environment = grader.environment if isinstance(grader, (ScriptGrader, VerifyitGrader)) else None
        implicit_verifier_network = (
            NetworkPolicy.ALLOW
            if grader_environment is not None and "network" in grader_environment.capabilities
            else NetworkPolicy.DENY
        )
        self.verifier_runtime = runtime.model_copy(update={
            "cpus": verifier_shape.cpus,
            "memory_mb": verifier_shape.memory_mb,
            "storage_mb": verifier_shape.storage_mb,
            "network": verifier_network if verifier_network is not None else implicit_verifier_network,
        })
        self.verifier_shape = verifier_shape
        self.config = self.config.model_copy(update={"task": self.config.task.model_copy(update={
            "verifier_execution_requirements": verifier_shape.model_dump(mode="json")
        })})
        self.limits = RolloutLimits(
            max_turns=None,
            max_total_tokens=None,
            model_turn_timeout=None,
            tool_turn_timeout=None,
            total_turn_timeout=self.shape.agent_timeout_sec,
            attempt_timeout=None,
            verifier_timeout=self.shape.verifier_timeout_sec,
            cleanup_timeout=self.config.trial_cleanup_grace_sec,
        )

    def _empty_control_collects_workspace(self) -> bool:
        """Whether the liveness control must collect grader inputs from the prepared workspace.

        An empty submission otherwise grades in a fresh machine with no task machine. When the
        script grader declares the collect commands or artifact copies that bridge the agent
        workspace into grading, those declarations run against the prepared workspace exactly as
        an oracle control's grading collects them, so the control needs the task machine.
        """
        task = self.specification
        return (
            isinstance(self.agent, TaskSpecEmptyAgent)
            and not isinstance(task.integrity_contract, (RootDeliveryContract, MultiSweDeliveryContract))
            and isinstance(task.grader, ScriptGrader)
            and bool(task.grader.collect or task.grader.artifacts)
        )

    async def _prepare(self) -> None:
        task = self.specification
        self.result.environment_setup = TimingInfo(started_at=self._now())
        await _persist(self.paths.trial_dir / "network-policy.json", self.network_policy.model_dump_json())
        if task.environment_requirements.tool_providers:
            await _persist(
                self.paths.trial_dir / "tool-providers.json",
                json.dumps(
                    {
                        "task_sha256": task_spec_sha256(task),
                        "providers": {
                            name: requirement.model_dump(mode="json")
                            for name, requirement in task.environment_requirements.tool_providers.items()
                        },
                    }
                ),
            )
        # A missing original lock is a source repair gate, before candidate generation or allocation.
        for environment in (task.environment_requirements, task.grader.environment):
            if environment is not None and environment.packages_lock is not None:
                if not await asyncio.to_thread(StoragePath(environment.packages_lock).exists):
                    raise FileNotFoundError(f"Original package lock is unavailable: {environment.packages_lock}")
        kwargs = dict(self.config.environment.kwargs)
        self.judge_endpoint = kwargs.pop("model_endpoint", None)
        self.grader_machine_image = kwargs.pop("grader_machine_image", None)
        supplied_model = kwargs.pop("model_name", None)
        judge = judge_spec(task.grader)
        self.judge_model = None
        if judge is not None:
            if judge.model.strip():
                if supplied_model is not None and supplied_model != judge.model:
                    raise ValueError("Judge model conflicts with the original TaskSpec")
                self.judge_model = judge.model
            else:
                if supplied_model is None or not supplied_model.strip():
                    raise ValueError("TaskSpec judge requires an explicit model_name when its declared model is blank")
                self.judge_model = supplied_model
        if self.config.environment.type == EnvironmentType.LOCAL:
            disk_root = kwargs.pop("disk_root", None)
            if disk_root is None:
                raise ValueError("Declared TaskSpec disk requires an explicit disk_root")
            kwargs["disk_pool"] = await self._await_phase(
                local_disk_pool(
                    self.task.config.environment,
                    disk_root=Path(disk_root),
                    cpu_enforcement_policy=self.config.environment.cpu_enforcement_policy,
                    memory_enforcement_policy=self.config.environment.memory_enforcement_policy,
                ),
                timeout_sec=self._environment_build_timeout_sec,
                timeout_error=EnvironmentStartTimeoutError("TaskSpec disk qualification timed out"),
            )
            self.factory = local_machine_factory(**kwargs)
            if self.factory.cgroup_parent is None:
                raise ValueError("Declared TaskSpec CPU and memory require cgroup enforcement")
            self.local_grader_factory = self.factory
        else:
            kwargs.pop("provisioning")
            # trial_attempt_timeout_sec selects the JOB provider wait policy in the
            # shellbox Daytona path; the TaskSpec path pins that policy unconditionally,
            # so consume the argument instead of rejecting it.
            kwargs.pop("trial_attempt_timeout_sec", None)
            command = kwargs.pop("create_admission_command", None)
            # Host-bound trusted grader machines (the framework worker and lock-only
            # grader environments) run in a host-side LOCAL factory, not on Daytona.
            local_grader = kwargs.pop("local_grader", None) or {}
            if not isinstance(local_grader, dict):
                raise ValueError("local_grader requires a mapping of LOCAL factory options")
            unknown = kwargs.keys() - {"ttl_minutes", "create_timeout"}
            if unknown:
                raise ValueError(f"Unsupported TaskSpec Daytona arguments: {sorted(unknown)}")
            unknown = local_grader.keys() - {
                "disk_root", "cgroup_parent", "image_cache", "registry_authfile", "signature_policy",
            }
            if unknown:
                raise ValueError(f"Unsupported local grader factory arguments: {sorted(unknown)}")
            self._local_grader_options = local_grader
            connection = self.host_capabilities.daytona
            if connection is None:
                raise ValueError("TaskSpec Daytona execution requires an explicit connection")
            self.factory = DaytonaDeclarativeMachineFactory(
                connection.client_factory(), provider_wait_policy=ProviderWaitPolicy.JOB,
                create_admission=partial(admit_create, tuple(command)) if command is not None else None,
                **kwargs
            )
            contexts = Path(self._owned.enter_context(TemporaryDirectory(prefix="task-spec-build-")))
            for role, environment in (("actor", task.environment_requirements), ("verifier", task.grader.environment)):
                if environment is not None and environment.docker_build is not None:
                    self._build_sources[role] = await asyncio.to_thread(
                        materialize_docker_build, environment.docker_build, contexts / role
                    )
        self._resources_qualified = True
        if self.network_policy.actor_required or self._empty_control_collects_workspace():
            factory = _NetworkFactory(self.factory, self, "task_machine")
            if (
                isinstance(self.agent, TaskSpecOracleAgent)
                and self.runtime_binding is not None
                and RuntimeRole.ORACLE_CONTROL in self.runtime_binding.roles
            ):
                factory = _TrialMachineFactory(
                    factory, self, None, self._owned,
                    observation_role=RuntimeRole.ORACLE_CONTROL, usage_path=None,
                )
            machine = await self._await_phase(
                self._owned.enter_async_context(
                    task_machine(
                        task,
                        factory,
                        self.runtime,
                        cleanup_timeout=self.config.trial_cleanup_grace_sec,
                        docker_build_source=self._build_sources.get("actor"),
                    )
                ),
                timeout_sec=self._environment_build_timeout_sec,
                timeout_error=EnvironmentStartTimeoutError("TaskSpec actor setup timed out"),
            )
            self.machine = await _MeasuredMachine.start(
                machine, self.verdicts, self.paths.agent_dir / "resource-usage.json",
                download_evidence_dir=(
                    self.paths.verifier_dir / "source-artifacts"
                    if isinstance(task.integrity_contract, (RootDeliveryContract, MultiSweDeliveryContract)) else None
                ),
            )
            self._owned.push_async_callback(self.machine.finish_usage)
        self.result.environment_setup.finished_at = self._now()

    async def _run(self) -> None:
        task = self.specification
        await self._emit(TrialEvent.AGENT_START)
        self.result.agent_execution = TimingInfo(started_at=self._now())
        try:
            async with self._oracle_machine() as machine:
                self.attempt = await self._await_phase(
                    self.agent.run_task(task, machine, self.limits),
                    timeout_sec=self.shape.agent_timeout_sec,
                    timeout_error=AgentTimeoutError("TaskSpec agent deadline expired"),
                )
        except AgentTimeoutError as error:
            self.attempt = self.agent.attempt or self.attempt
            await self._record_exception(error)
        finally:
            self.attempt = self.agent.attempt or self.attempt
            self.result.agent_execution.finished_at = self._now()
            if self.machine is not None:
                await self.machine.finish_usage()
            if isinstance(self.agent, TaskSpecOracleAgent):
                if self.agent.exit_code is not None:
                    await _persist(
                        self.paths.agent_dir / "exit-code.txt",
                        str(self.agent.exit_code),
                    )
                await _persist(self.paths.agent_dir / "oracle.txt", self.agent.output)
                if self.agent.answer is not None:
                    await _persist(self.paths.agent_dir / "answer.bin", self.agent.answer)
        if self.machine is not None and task.output_paths:
            files = await captured_output_files(
                self.machine,
                task.output_paths,
                timeout=self.shape.verifier_timeout_sec,
                limit_bytes=DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES,
            )
            self.attempt = replace(self.attempt, files=files)
        await self._recover_outputs()
        if self.config.verifier.disable:
            return
        self._reached_verifier = True
        await self._emit(TrialEvent.VERIFICATION_START)
        self.result.verifier = TimingInfo(started_at=self._now())
        try:
            grade = await self._grade()
            payload = self.verdicts[-1] if self.verdicts else verdict_bytes(grade)
            await _persist(self.paths.verifier_dir / "verdict.json", payload)
            if grade.failure == GradingFailure.TIMEOUT:
                raise VerifierTimeoutError("TaskSpec verifier command deadline expired")
            if grade.status not in {Outcome.GRADED, Outcome.SUBMISSION_FAILURE}:
                raise VerifierRuntimeError(f"TaskSpec grader did not score the candidate: {grade}")
            rewards = structured_rewards(payload)
            self.result.verifier_result = VerifierResult(rewards=rewards)
        finally:
            self.result.verifier.finished_at = self._now()
            await self._emit(TrialEvent.VERIFICATION_END)

    @asynccontextmanager
    async def _oracle_machine(self):
        """Use the declared grader environment for an actor-less source OracleCommand."""
        task = self.specification
        if self.machine is not None or not isinstance(self.agent, TaskSpecOracleAgent) or self.agent.command is None:
            yield self.machine
            return
        environment = oracle_environment(task, self.agent.command.submission)
        async with AsyncExitStack() as stack:
            machine = await self._await_phase(
                stack.enter_async_context(
                    prepare_machine(
                        environment,
                        task.resources.all + task.resources.worker,
                        _TrialMachineFactory(
                            _NetworkFactory(self.factory, self, "verifier_machine"), self, None, stack,
                            observation_role=RuntimeRole.ORACLE_CONTROL, usage_path=None,
                        ),
                        self.verifier_runtime,
                        cleanup_timeout=self.config.trial_cleanup_grace_sec,
                        docker_build_source=self._build_sources.get("verifier"),
                    )
                ),
                timeout_sec=self._environment_build_timeout_sec,
                timeout_error=EnvironmentStartTimeoutError("TaskSpec oracle environment setup timed out"),
            )
            measured = await _MeasuredMachine.start(machine, self.verdicts, self.paths.agent_dir / "resource-usage.json")
            try:
                yield measured
            finally:
                await measured.finish_usage()

    async def _observe_runtime(self, machine: Machine, role: RuntimeRole) -> None:
        if self.runtime_binding is None:
            return
        expected = self.runtime_binding.roles.get(role)
        if expected is None:
            return
        if role is RuntimeRole.ORACLE_CONTROL:
            directory = self.paths.agent_dir
            deadline = self.shape.agent_timeout_sec
        else:
            directory = self.paths.verifier_dir
            deadline = self.shape.verifier_timeout_sec
        timeout = min(RUNTIME_OBSERVATION_TIMEOUT, deadline)
        try:
            await self._await_phase(
                observe_runtime(machine, expected, role, directory / "protected-runtime.json", timeout),
                timeout_sec=timeout,
                timeout_error=RuntimeServiceError(f"Protected {role.value} runtime observation timed out"),
            )
        except RuntimeServiceError as error:
            await _persist(
                directory / "protected-runtime-failure.json",
                json.dumps({"role": role.value, "status": "infrastructure_pending", "timeout_sec": timeout,
                            "detail": str(error), "stdout": None, "stderr": None}),
            )
            raise

    async def _grade(self) -> GradeResult:
        task, grader = self.specification, self.specification.grader
        judge = judge_spec(grader)
        connection = None
        relay = None
        if judge is not None:
            if not self.judge_endpoint:
                raise ValueError("TaskSpec judge requires model_endpoint with its declared model")
            assert self.judge_model is not None
            relay = ModelRelay.from_endpoint(
                self.judge_endpoint,
                self.judge_model,
                authentication=self.host_capabilities.model_authentication,
            )
            connection = JudgeConnection(
                f"http://127.0.0.1:{MODEL_RELAY_PORT}/v1", "EMPTY", default_model=self.judge_model,
                location=JudgeEndpointLocation.GRADING_MACHINE,
            )
        if isinstance(grader, VerifyitGrader) and (grader.environment is None or judge is not None):
            return await self._grade_in_process(relay, connection)
        assert grader.environment is not None
        source = grader.environment.package_spec or HostImage()
        if self.grader_machine_image is not None:
            # The harness resolved this frozen lock-only grader environment to its composed
            # toolchain image; deliver the grader machine from it instead of the host. The image
            # bakes the environment's own lock, so prepare_machine_spec must not mount a
            # lock runtime over it.
            source = RegistryImage(self.grader_machine_image)
        elif "verifier" in self._build_sources:
            source = self._build_sources["verifier"]
        elif grader.environment.docker_image is not None:
            source = RegistryImage(grader.environment.docker_image)
        spec = MachineSpec(
            source,
            cpus=self.verifier_runtime.cpus,
            memory_mb=self.verifier_runtime.memory_mb,
            storage_mb=self.verifier_runtime.storage_mb,
            network=self.verifier_runtime.network,
            startup_timeout=self._environment_build_timeout_sec,
            lock_satisfied_by_image=self.grader_machine_image is not None,
        )
        # A lock-only grader environment resolves to a host-built machine: its packages
        # install on this host, so Daytona cannot run it. Host-bound grader machines run
        # host-side when local factory options are configured; image-backed machines
        # (composed toolchain and declared registry images) stay on Daytona.
        host_bound = isinstance(source, HostImage)
        if host_bound and self.factory.backend != Backend.LOCAL:
            base = await _local_grader_factory(self, self._local_grader_options)
        else:
            base = self.factory
        async with AsyncExitStack() as stack:
            factory = await stack.enter_async_context(
                grading_machine_factory(
                    _TrialMachineFactory(
                        _NetworkFactory(base, self, "verifier_machine"), self, relay, stack,
                        observation_role=RuntimeRole.SOURCE_GRADER,
                        usage_path=self.paths.verifier_dir / "resource-usage.json",
                    ),
                    self.verifier_runtime.model_copy(update={"backend": base.backend.value}),
                    cleanup_timeout=self.config.trial_cleanup_grace_sec,
                )
            )
            if isinstance(self.agent, TaskSpecEmptyAgent) and not isinstance(
                task.integrity_contract, (RootDeliveryContract, MultiSweDeliveryContract)
            ):
                return await grade_empty_in_sandbox(
                    task,
                    factory,
                    spec,
                    timeout=self.shape.verifier_timeout_sec,
                    judge_connection=connection,
                    # A collect-graded control collects the prepared workspace, so the
                    # grading needs the task machine exactly as an oracle control does.
                    task_machine=self.machine if self._empty_control_collects_workspace() else None,
                )
            return await grade_in_sandbox(
                task,
                self.attempt,
                factory,
                spec,
                task_machine=self.machine,
                timeout=self.shape.verifier_timeout_sec,
                judge_connection=connection,
            )

    async def _grade_in_process(self, relay: ModelRelay | None, connection: JudgeConnection | None) -> GradeResult:
        # Production Verifyit judges use the host judge service. Keep its interpreter
        # in a bounded framework worker, leaving the task lock and actor environment untouched.
        directories = {
            Path(path).resolve() for path in (sys.prefix, sys.base_prefix, *sys.path) if path and Path(path).is_dir()
        }
        # Iris installs wheel files as symlinks into its uv archive cache. Mount
        # each distribution's resolved archive, rather than the whole cache.
        for distribution in importlib.metadata.distributions():
            metadata = next(
                (path for path in distribution.files or () if path.name == "METADATA" and path.parent.suffix == ".dist-info"),
                None,
            )
            if metadata is not None:
                directories.add(Path(distribution.locate_file(metadata)).resolve().parent.parent)
        roots = tuple(
            path
            for path in sorted(directories)
            if not any(path.is_relative_to(root) for root in SYSTEM_DIRECTORIES)
            and not any(parent in directories for parent in path.parents)
        )
        image = HostImage(read_only=roots, bin_dirs=(Path(sys.executable).parent,))
        framework_env = {"PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
        spec = MachineSpec(
            image,
            cpus=self.verifier_runtime.cpus,
            memory_mb=self.verifier_runtime.memory_mb,
            storage_mb=self.verifier_runtime.storage_mb,
            network=self.verifier_runtime.network,
            startup_timeout=self._environment_build_timeout_sec,
            env=framework_env,
        )
        async with AsyncExitStack() as stack:
            # The framework worker mounts this host's own interpreter read-only, so it
            # cannot run on Daytona: a Daytona trial runs it host-side when local
            # factory options are configured, and fails closed otherwise.
            if self.factory.backend == Backend.LOCAL:
                base = self.factory
            else:
                base = await _local_grader_factory(self, self._local_grader_options)
            factory = await stack.enter_async_context(
                grading_machine_factory(
                    _TrialMachineFactory(
                        _NetworkFactory(base, self, "verifier_machine"), self, None, stack, observation_role=None,
                        usage_path=self.paths.verifier_dir / "resource-usage.json",
                    ),
                    self.verifier_runtime.model_copy(update={"backend": base.backend.value}),
                    cleanup_timeout=self.config.trial_cleanup_grace_sec,
                )
            )
            machine = await factory.create(spec)
            stack.push_async_callback(machine.close)
            env = {}
            if relay is not None:
                assert connection is not None and self._service_tasks is not None
                # ALLOW graders share host loopback. Allocate while binding instead
                # of racing concurrent graders for the fixed actor relay port.
                endpoint = await start_model_relay(machine, stack, self._service_tasks, relay, port=0)
                env = {
                    BASE_URL_ENV: endpoint + "/v1",
                    API_KEY_ENV: connection.api_key,
                    MODEL_ENV: connection.default_model,
                }
            with TemporaryDirectory(prefix="task-spec-grader-") as directory:
                local = Path(directory)
                payload = local / "task.json"
                payload.write_text(task_spec_json(self.specification))
                await machine.upload(payload, "/tests/task-spec.json")
                conversation = local / "conversation.json"
                conversation.write_text(self.attempt.conversation.model_dump_json())
                await machine.upload(conversation, "/tests/conversation.json")
                command = [
                    sys.executable,
                    "-m",
                    "taskcompendium.harbor.in_process",
                    "--task",
                    "/tests/task-spec.json",
                    "--conversation",
                    "/tests/conversation.json",
                    "--output",
                    VERDICT_PATH,
                ]
                if self.attempt.stop_reason is not None:
                    command.extend(("--stop-reason", self.attempt.stop_reason))
                result = await machine.run(Command(tuple(command), env=env, timeout=self.shape.verifier_timeout_sec))
                if result.reason == ExitReason.TIMED_OUT:
                    raise VerifierTimeoutError("Trusted TaskSpec grader deadline expired")
                if result.exit_code != 0:
                    raise RuntimeError(f"Trusted TaskSpec grader failed: {result.stderr.decode(errors='replace')}")
                verdict = local / "verdict.json"
                await machine.download(VERDICT_PATH, verdict)
                return parse_grade_result(None, verdict.read_bytes())

    async def _recover_outputs(self) -> None:
        await _persist(
            self.paths.agent_dir / "conversation.json",
            self.attempt.conversation.model_dump_json(),
        )
        if isinstance(self.agent, TaskSpecChatAgent) and self.agent.model_input is not None:
            await _persist(self.paths.agent_dir / "model-input.json", self.agent.model_input.model_dump_json())

    async def _collect_runtime_logs(self) -> None:
        pass

    async def _cleanup_agents(self) -> None:
        pass

    async def _stop_agent_environment(self) -> None:
        await self._owned.aclose()
        if self._open_machines or not self._resources_qualified:
            raise RuntimeServiceError("TaskSpec machine cleanup is unconfirmed")
        self._is_agent_environment_stopped = True
