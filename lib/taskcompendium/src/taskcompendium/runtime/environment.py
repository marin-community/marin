# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate selected machines and prepare their required software without acquiring them."""

import hashlib
import re
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from shellbox.backends.local.python_environment import DEFAULT_PYTHON_VERSION
from shellbox.context import ShellboxContext
from shellbox.image import DockerfileSource, RegistryImage
from shellbox.machine import (
    Backend,
    CommandSemantics,
    HostImage,
    MachineCapability,
    MachineFactory,
    MachineSpec,
    PackageSpec,
    UnsupportedMachineSpec,
)

from taskcompendium.identity import canonical_sha256
from taskcompendium.models import DEFAULT_WORKSPACE, EnvironmentRequirements, TaskSpec, grader_environment
from taskcompendium.runtime.local import local_factory, local_runtime
from taskcompendium.runtime.resources import write_build_context

_TEMPLATE_PATTERN = re.compile(r"\$\{([^}:]+)(?::-(.*))?\}")


def environment_identity(requirements: EnvironmentRequirements) -> tuple[str | None, str | None]:
    """Return the image identity and space-separated setup command digests.

    Each is None when the task has no corresponding image or setup commands.
    """
    image = requirements.docker_image
    if requirements.docker_build is not None:
        image = "build:sha256:" + canonical_sha256(requirements.docker_build.model_dump(mode="json"))
    setup = " ".join(hashlib.sha256(command.encode()).hexdigest() for command in requirements.setup_commands)
    return image, setup or None


def setup_user(backend: Backend) -> str | None:
    """Use the host user for local writable roots and root for image-owned directories."""
    return None if backend == Backend.LOCAL else "0"


def host_variables(environment: Mapping[str, str]) -> frozenset[str]:
    """The host variables that whole-value ``${NAME}`` and ``${NAME:-default}`` references read."""
    return frozenset(match[1] for value in environment.values() if (match := _TEMPLATE_PATTERN.fullmatch(value)))


def resolve_env_vars(environment: Mapping[str, str], host_environment: Mapping[str, str]) -> dict[str, str]:
    """Resolve whole-value ``${NAME}`` and ``${NAME:-default}`` references."""
    resolved = {}
    for key, value in environment.items():
        match = _TEMPLATE_PATTERN.fullmatch(value)
        if match is None:
            resolved[key] = value
            continue
        name, default = match.groups()
        if name in host_environment:
            resolved[key] = host_environment[name]
        elif default is not None:
            resolved[key] = default
        else:
            raise ValueError(f"Environment variable '{name}' not found in host environment")
    return resolved


class Sandbox(NamedTuple):
    """The deployment context and machine request for one task environment."""

    context: ShellboxContext
    spec: MachineSpec


@dataclass(frozen=True)
class LocalGraderMachines:
    """A local-only deployment for grading package and lock environments."""

    @staticmethod
    def identity() -> dict[str, str]:
        return {"backend": Backend.LOCAL.value, "python": DEFAULT_PYTHON_VERSION}

    @contextmanager
    def context(self, environment: EnvironmentRequirements, _memory_mb: int, /) -> Iterator[Sandbox]:
        if environment.packages_lock is None and environment.package_spec is None:
            raise ValueError("A local grader requires a package spec or packages lock")
        with declared_machine(environment, package_workspace=DEFAULT_WORKSPACE) as spec:
            yield Sandbox(ShellboxContext((local_factory(),)), spec)


def machine_requirements(requirements: EnvironmentRequirements, spec: MachineSpec) -> MachineSpec:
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
def declared_machine(requirements: EnvironmentRequirements, *, package_workspace: str) -> Iterator[MachineSpec]:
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
        yield machine_requirements(requirements, MachineSpec(source=source, workdir=workdir))


def sandbox_context(task: TaskSpec, factory: MachineFactory, spec: MachineSpec) -> Sandbox:
    """Describe a grading request in a deployment with one factory."""
    requirements = grader_environment(task.grader)
    if requirements is None:
        raise TypeError("This grader requires a fresh machine placement")
    return Sandbox(ShellboxContext((factory,)), machine_requirements(requirements, spec))


def prepare_machine_spec(
    requirements: EnvironmentRequirements,
    spec: MachineSpec,
    host_environment: Mapping[str, str],
) -> MachineSpec:
    """Bind required software, working directory and variables to a selected machine.

    Lock preparation performs I/O. Async callers run it off-thread under their startup deadline.
    Resource installation, setup commands, machine creation and cleanup remain with the caller.
    """
    required_variables = resolve_env_vars(requirements.environment_variables, host_environment)
    variables: Mapping[str, str] = {}
    if requirements.packages_lock is not None:
        source = spec.source
        if not isinstance(source, HostImage):
            raise UnsupportedMachineSpec("Package locks require a HostImage source")
        runtime = local_runtime(requirements.packages_lock)
        runtime.ensure_built()
        spec = replace(
            spec,
            source=HostImage(
                read_only=tuple(dict.fromkeys((*source.read_only, runtime.root))),
                bin_dirs=tuple(dict.fromkeys((runtime.bin_dir, *source.bin_dirs))),
                mounts=(*source.mounts, *runtime.mounts),
            ),
        )
        variables = runtime.env
    return replace(
        spec,
        workdir=requirements.working_directory if requirements.working_directory is not None else spec.workdir,
        env={**variables, **spec.env, **required_variables},
    )
