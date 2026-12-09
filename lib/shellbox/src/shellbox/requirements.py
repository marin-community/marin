# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Portable declarations of the machine a task requires."""

from collections.abc import Iterable
from dataclasses import replace
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict, Field, model_validator

from shellbox.image import DockerBuildContext, DockerfileSource, RegistryImage, TaskResource
from shellbox.machine import (
    DEFAULT_MACHINE_WORKDIR,
    Backend,
    CommandSemantics,
    HostImage,
    MachineCapability,
    MachineSpec,
    NetworkPolicy,
    PackageSpec,
    UnsupportedMachineSpec,
)

DOCKER_IMAGE_PATTERN = r"^[^\s@]+@sha256:[0-9a-f]{64}$"

# Inside container backends, `nproc`, `os.cpu_count()` and similar counts report the host's CPUs,
# not the machine's CPU limit. Runtimes, test runners and build tools read these variables to size
# their worker and thread pools.
CPU_LIMIT_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "PYTHON_CPU_COUNT",
    "NUMBA_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
    "POLARS_MAX_THREADS",
    "PYTEST_XDIST_AUTO_NUM_WORKERS",
    "DJANGO_TEST_PROCESSES",
    "GOMAXPROCS",
    "CARGO_BUILD_JOBS",
    "RAYON_NUM_THREADS",
    "RUST_TEST_THREADS",
    "UV_THREADPOOL_SIZE",
    "CMAKE_BUILD_PARALLEL_LEVEL",
)


def validate_workspace_path(path: str) -> PurePosixPath:
    """Require an absolute POSIX workspace path interpreted by the runtime."""
    workspace = PurePosixPath(path)
    if not workspace.is_absolute():
        raise ValueError(f"Workspace path must be absolute: {path!r}")
    return workspace


SERVICE_NAME_PATTERN = r"^[a-z][a-z0-9_-]{0,62}$"


class EndpointRequirement(BaseModel):
    """A named TCP port a service listens on, addressed as ``<service>:<port>`` from its group."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    port: int = Field(gt=0, lt=65536)


class ReadinessRequirement(BaseModel):
    """A command repeated until it exits zero, after ``start_period`` and within ``timeout`` overall.

    ``command_timeout`` bounds one attempt; ``attempts`` bounds the failed attempts.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    argv: tuple[str, ...] = Field(min_length=1)
    command_timeout: float | None = Field(default=None, gt=0)
    timeout: float = Field(gt=0)
    interval: float = Field(gt=0)
    start_period: float = Field(default=0, ge=0)
    attempts: int | None = Field(default=None, gt=0)


class ServiceRequirement(BaseModel):
    """A sidecar container sharing the task's network and lifetime with the primary environment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=SERVICE_NAME_PATTERN)
    docker_image: str | None = Field(default=None, pattern=DOCKER_IMAGE_PATTERN)
    docker_build: DockerBuildContext | None = None
    working_directory: str | None = None
    environment_variables: dict[str, str] = Field(default_factory=dict)
    entrypoint: tuple[str, ...] | None = Field(default=None, min_length=1)
    command: tuple[str, ...] | None = Field(default=None, min_length=1)
    endpoints: tuple[EndpointRequirement, ...] = ()
    readiness: ReadinessRequirement | None = None

    @model_validator(mode="after")
    def validate_service(self) -> "ServiceRequirement":
        if (self.docker_image is None) == (self.docker_build is None):
            raise ValueError("A service requires exactly one of a pinned image or a build context")
        if self.working_directory is not None:
            validate_workspace_path(self.working_directory)
        if len({endpoint.name for endpoint in self.endpoints}) != len(self.endpoints):
            raise ValueError("Service endpoint names must be unique")
        return self


class MachineRequirements(BaseModel):
    """Portable requirements for a Shellbox machine and its optional services."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    capabilities: tuple[str, ...] = ()
    required_backend: Backend | None = Field(default=None, exclude_if=lambda value: value is None)
    command_semantics: CommandSemantics | None = None
    docker_image: str | None = Field(default=None, pattern=DOCKER_IMAGE_PATTERN)
    docker_build: DockerBuildContext | None = None
    working_directory: str | None = None
    execution_user: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    network: NetworkPolicy | None = Field(default=None, exclude_if=lambda value: value is None)
    cpus: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    memory_mb: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    storage_mb: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    gpus: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    environment_variables: dict[str, str] = Field(default_factory=dict)
    packages_lock: str | None = Field(default=None, min_length=1)
    package_spec: PackageSpec | None = None
    services: tuple[ServiceRequirement, ...] = Field(default=(), exclude_if=lambda value: not value)
    readiness: ReadinessRequirement | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_environment(self) -> "MachineRequirements":
        if (
            sum(
                value is not None
                for value in (self.docker_image, self.docker_build, self.packages_lock, self.package_spec)
            )
            > 1
        ):
            raise ValueError("Docker image, build context, packages lock and package spec are mutually exclusive")
        if any(value is not None for value in (self.docker_image, self.docker_build, self.packages_lock)):
            if self.command_semantics != CommandSemantics.LINUX_PROCESS:
                raise ValueError("Native environment dependencies require Linux process semantics")
        if self.package_spec is not None and self.command_semantics is None:
            raise ValueError("Package requirements need explicit command semantics")
        if any(not capability for capability in self.capabilities):
            raise ValueError("Capabilities must be nonempty names")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("Capabilities must be unique")
        if self.working_directory is not None:
            validate_workspace_path(self.working_directory)
        if self.services:
            if self.docker_image is None and self.docker_build is None:
                raise ValueError("Services require a primary image or build context")
            if len({service.name for service in self.services}) != len(self.services):
                raise ValueError("Service names must be unique")
            ports = [endpoint.port for service in self.services for endpoint in service.endpoints]
            if len(set(ports)) != len(ports):
                raise ValueError("Services sharing a network must use distinct endpoint ports")
        return self


class MachineRuntimeSpec(BaseModel):
    """Resource, network and lifecycle settings for a Shellbox request."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    network: NetworkPolicy
    cpus: int | None = Field(gt=0)
    memory_mb: int | None = Field(gt=0)
    storage_mb: int | None = Field(gt=0)
    gpus: int = Field(ge=0)

    startup_timeout: float | None = Field(gt=0)
    cleanup_timeout: float | None = Field(gt=0)


def apply_machine_requirements(requirements: MachineRequirements, spec: MachineSpec) -> MachineSpec:
    """Translate a task environment into a Shellbox request."""
    if requirements.services or requirements.readiness is not None:
        raise UnsupportedMachineSpec("Service groups and readiness checks require a multi-container task runtime")
    if requirements.docker_build is not None and not isinstance(spec.source, DockerBuildContext | DockerfileSource):
        raise UnsupportedMachineSpec("A Docker build context requires a machine built from its Dockerfile")
    if requirements.command_semantics is None:
        raise UnsupportedMachineSpec("Machine execution requires explicit command semantics")
    if requirements.network is NetworkPolicy.ALLOW and spec.network is NetworkPolicy.DENY:
        raise UnsupportedMachineSpec("The task requires network access and this request denies it")
    capabilities = MachineCapability.from_names((*requirements.capabilities, requirements.command_semantics.value))
    if requirements.network is NetworkPolicy.ALLOW:
        capabilities |= MachineCapability.NETWORK
    return replace(
        spec,
        source=requirements.package_spec if requirements.package_spec is not None else spec.source,
        network=spec.network if requirements.network is None else requirements.network,
        cpus=spec.cpus if requirements.cpus is None else requirements.cpus,
        memory_mb=spec.memory_mb if requirements.memory_mb is None else requirements.memory_mb,
        storage_mb=spec.storage_mb if requirements.storage_mb is None else requirements.storage_mb,
        gpus=spec.gpus if requirements.gpus is None else requirements.gpus,
        required_command_user=requirements.execution_user,
        capabilities=spec.capabilities | capabilities,
        required_image=requirements.docker_image,
        required_backend=requirements.required_backend,
    )


def resource_capabilities(resources: Iterable[TaskResource]) -> MachineCapability:
    """Return the filesystem capabilities required to install the resources."""
    if any(resource.mtime_ns is not None for resource in resources):
        return MachineCapability.FILE_MTIME
    return MachineCapability.NONE


def machine_spec(
    requirements: MachineRequirements,
    runtime: MachineRuntimeSpec | None = None,
    *,
    package_workspace: str = DEFAULT_MACHINE_WORKDIR,
    required_capabilities: MachineCapability = MachineCapability.NONE,
    resources: Iterable[TaskResource] = (),
) -> MachineSpec:
    """Bind the task requirements and deployment settings into one request.

    A CPU limit sets each of ``CPU_LIMIT_ENV_VARS`` to the limit in the machine environment.
    """
    if requirements.docker_image is not None:
        source = RegistryImage(requirements.docker_image)
    elif requirements.docker_build is not None:
        source = requirements.docker_build
    elif requirements.packages_lock is not None:
        source = HostImage()
    elif requirements.package_spec is not None:
        source = requirements.package_spec
    elif requirements.command_semantics == CommandSemantics.SHELL_SIMULATOR:
        source = PackageSpec()
    else:
        raise UnsupportedMachineSpec("Machine execution requires explicit semantics and native dependencies")
    workdir = requirements.working_directory
    if workdir is None:
        workdir = "" if isinstance(source, RegistryImage | DockerBuildContext) else package_workspace
    if runtime is None:
        spec = MachineSpec(source=source, workdir=workdir, network=requirements.network or NetworkPolicy.DENY)
    else:
        spec = MachineSpec(
            source=source,
            workdir=workdir,
            network=runtime.network,
            memory_mb=runtime.memory_mb,
            cpus=runtime.cpus,
            storage_mb=runtime.storage_mb,
            gpus=runtime.gpus,
            startup_timeout=runtime.startup_timeout,
        )
    capabilities = required_capabilities | resource_capabilities(resources)
    spec = apply_machine_requirements(requirements, replace(spec, capabilities=capabilities))
    if spec.cpus is None:
        return spec
    return replace(spec, env={**dict.fromkeys(CPU_LIMIT_ENV_VARS, str(spec.cpus)), **spec.env})
