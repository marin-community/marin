# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve host variables and lock files used by task environments."""

import hashlib
import re
from collections.abc import Iterator, Mapping
from dataclasses import replace

from shellbox.machine import (
    Command,
    HostImage,
    MachineSpec,
    UnsupportedMachineSpec,
)
from shellbox.users import setup_user

from taskcompendium.identity import canonical_sha256
from taskcompendium.models import EnvironmentRequirements
from taskcompendium.runtime.checkout_guard import checkout_leak_check_command, requires_checkout_leak_guard
from taskcompendium.runtime.local import local_runtime

_TEMPLATE_PATTERN = re.compile(r"\$\{([^}:]+)(?::-(.*))?\}")
# Task scripts are often written for Bash, but minimal images may provide only sh. The script is passed once,
# as "$1", so that a long script does not appear twice in the remote argv.
TASK_SHELL_PREFIX = (
    "/bin/sh",
    "-c",
    'if [ -x /bin/bash ]; then exec /bin/bash -c "$1"; else exec /bin/sh -c "$1"; fi',
    "task-command",
)
"""The argv before a task script that runs through Bash when the machine has it, else ``sh``."""


def task_shell(script: str) -> tuple[str, ...]:
    return (*TASK_SHELL_PREFIX, script)


def setup_commands(
    requirements: EnvironmentRequirements,
    spec: MachineSpec,
    *,
    timeout: float | None,
    env: dict[str, str] | None = None,
) -> Iterator[Command]:
    """Build setup commands in the machine workspace with its setup identity."""
    user = setup_user(spec)
    for script in requirements.setup_commands:
        yield Command(task_shell(script), cwd=spec.workdir or None, env=env or {}, timeout=timeout, user=user)


def solver_setup_commands(
    requirements: EnvironmentRequirements,
    spec: MachineSpec,
    *,
    timeout: float | None,
    env: dict[str, str] | None = None,
) -> Iterator[Command]:
    """Build solver machine setup commands followed by the fail-closed Git checkout leak check."""
    yield from setup_commands(requirements, spec, timeout=timeout, env=env)
    if requires_checkout_leak_guard(requirements, spec):
        yield checkout_leak_check_command(spec, timeout=timeout, user=requirements.execution_user, env=env)


def environment_identity(requirements: EnvironmentRequirements) -> tuple[str | None, str | None]:
    """Return the image identity and space-separated setup command digests.

    Each is None when the task has no corresponding image or setup commands.
    """
    image = requirements.docker_image
    if requirements.docker_build is not None:
        image = "build:sha256:" + canonical_sha256(requirements.docker_build.model_dump(mode="json"))
    setup = " ".join(hashlib.sha256(command.encode()).hexdigest() for command in requirements.setup_commands)
    return image, setup or None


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


def resolve_host_environment(
    requirements: EnvironmentRequirements,
    spec: MachineSpec,
    host_environment: Mapping[str, str],
) -> MachineSpec:
    """Resolve host variables and build the task's locked Python environment when required.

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
