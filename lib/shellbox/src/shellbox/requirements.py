# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Portable declarations of the machine a task requires."""

import base64
import binascii
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from rigging.filesystem.path_validation import validate_relative_file_path, validate_relative_file_paths

from shellbox.image import DockerfileSource, RegistryImage
from shellbox.machine import (
    DEFAULT_MACHINE_WORKDIR,
    CommandSemantics,
    HostImage,
    MachineCapability,
    MachineSpec,
    NetworkPolicy,
    PackageSpec,
    UnsupportedMachineSpec,
)

DOCKER_IMAGE_PATTERN = r"^[^\s@]+@sha256:[0-9a-f]{64}$"


class InlineFile(BaseModel):
    """File bytes encoded as canonical base64, including UTF-8 text files."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["inline_file"] = "inline_file"
    content_base64: str

    @field_validator("content_base64")
    @classmethod
    def validate_base64(cls, value: str) -> str:
        try:
            payload = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error) as error:
            raise ValueError("Invalid base64 resource content") from error
        if base64.b64encode(payload).decode("ascii") != value:
            raise ValueError("Base64 resource content must be canonical")
        return value


class TaskResource(BaseModel):
    """One inline regular file in a workspace or build context."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    source: InlineFile
    mode: str | None = Field(default=None, pattern=r"^[0-7]{3,4}$")
    mtime_ns: int | None = Field(default=None, strict=True)

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        validate_relative_file_path(value)
        return value


DOCKERFILE = "Dockerfile"
"""The path of a Docker build context's Dockerfile."""


class DockerBuildContext(BaseModel):
    """Unresolved Docker build inputs, preserved as data without executing the recipe.

    Paths are relative to the context root, including ``Dockerfile``. Retaining the
    recipe does not pin mutable base images or downloads made during a build.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    files: tuple[TaskResource, ...]

    @model_validator(mode="after")
    def validate_files(self) -> "DockerBuildContext":
        validate_relative_file_paths(resource.path for resource in self.files)
        if not any(resource.path == DOCKERFILE for resource in self.files):
            raise ValueError("A Docker build context requires Dockerfile")
        return self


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
    command_semantics: CommandSemantics | None = None
    docker_image: str | None = Field(default=None, pattern=DOCKER_IMAGE_PATTERN)
    docker_build: DockerBuildContext | None = None
    working_directory: str | None = None
    execution_user: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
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
    if requirements.docker_build is not None and not isinstance(spec.source, DockerfileSource):
        raise UnsupportedMachineSpec("A Docker build context requires a machine built from its Dockerfile")
    if requirements.command_semantics is None:
        raise UnsupportedMachineSpec("Machine execution requires explicit command semantics")
    return replace(
        spec,
        source=requirements.package_spec if requirements.package_spec is not None else spec.source,
        required_command_user=requirements.execution_user,
        capabilities=spec.capabilities
        | MachineCapability.from_names((*requirements.capabilities, requirements.command_semantics.value)),
        required_image=requirements.docker_image,
    )


@contextmanager
def machine_spec(
    requirements: MachineRequirements,
    runtime: MachineRuntimeSpec | None = None,
    *,
    package_workspace: str = DEFAULT_MACHINE_WORKDIR,
) -> Iterator[MachineSpec]:
    """Resolve declared software and keep any Docker build context alive for admission and startup."""
    with ExitStack() as stack:
        if requirements.docker_image is not None:
            source = RegistryImage(requirements.docker_image)
        elif requirements.docker_build is not None:
            context = Path(stack.enter_context(TemporaryDirectory(prefix="task-build-")))
            source = DockerfileSource(context, write_build_context(requirements.docker_build, context))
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
            workdir = "" if isinstance(source, RegistryImage | DockerfileSource) else package_workspace
        spec = apply_machine_requirements(requirements, MachineSpec(source=source, workdir=workdir))
        if runtime is not None:
            spec = replace(
                spec,
                network=runtime.network,
                memory_mb=runtime.memory_mb,
                cpus=runtime.cpus,
                storage_mb=runtime.storage_mb,
                gpus=runtime.gpus,
                startup_timeout=runtime.startup_timeout,
            )
        yield spec


def write_build_context(context: DockerBuildContext, directory: Path) -> Path:
    """Write a build context's files under ``directory`` with their modes and timestamps; return its Dockerfile."""
    for resource in context.files:
        target = directory / resource.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(resource.source.content_base64))
        target.chmod(0o644 if resource.mode is None else int(resource.mode, 8))
        if resource.mtime_ns is not None:
            os.utime(target, ns=(resource.mtime_ns, resource.mtime_ns))
    return directory / DOCKERFILE
