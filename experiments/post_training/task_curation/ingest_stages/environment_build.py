# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a declared task environment into a digest-pinned image before backend controls.

A declared setup may install Debian or Python packages (the TaskTrove archives lower
``apt-get`` and locked ``pip install`` steps into setup commands), and the control
sandboxes run with the network denied: a machine that replays those commands at startup
cannot start. The census builds such environments into images before measuring; this
module is the ingest chain's equivalent (ruling 2026-11-28): the declared environment
bytes are kept intact, the setup is baked into a digest-pinned image in-region through
the maintained taskforge Iris image builder, the controls run on that image offline, and
the artifact digest is recorded in the receipt.
"""

import asyncio
import re
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from iris.rpc import job_pb2
from rigging.timing import Duration
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import EnvironmentRequirements, TaskResource, TaskSpec
from taskcompendium.runtime.resources import resource_bytes
from taskforge.sandbox.image_builder import (
    REGISTRY_CREDENTIAL_ENV,
    TARGET_CLUSTER,
    ImageJobPolicy,
    IrisImageBuilder,
    RegistryCredential,
)

__all__ = [
    "REGISTRY_CREDENTIAL_ENV",
    "TARGET_CLUSTER",
    "bake_environment",
    "environment_image",
    "rewrite_baked",
    "write_context",
]
from taskforge.sandbox.images import BUILD_LIMITS, docker_build_from_directory

BUILD_TIMEOUT_SECONDS = 3600
BUILD_SCHEDULING_TIMEOUT_SECONDS = 7200
ROLLOUT_REPOSITORY = "marin-community/rollout-images"
"""The repository under ghcr.io/marin-community/ that task images push to."""

LOCK_INSTALL = re.compile(r"--require-hashes\s+-r\s+(\S+)")
"""The hashed-lock install a declared setup carries; its lock file rides the task's
resources and is baked into the build context at the referenced absolute path."""


def referenced_lock_paths(environment: EnvironmentRequirements) -> tuple[str, ...]:
    """The absolute lock-file paths the environment's setup commands install from."""
    paths = []
    for command in environment.setup_commands:
        paths.extend(match.group(1) for match in LOCK_INSTALL.finditer(command))
    return tuple(paths)


def setup_resource_files(task: TaskSpec, environment: EnvironmentRequirements, *, grader: bool) -> dict[str, bytes]:
    """The task resources' bytes at the guest paths the declared setup references.

    The setup replays on the machine the runtime prepares for the role: the actor's
    machine stages ``all`` and worker resources at their declared paths below ``/``,
    and the grader's machine stages the verifier resources below ``/tests``. A declared
    setup may read any of them — a hashed-lock install or a staged setup script alike —
    so the build context carries every staged resource whose absolute guest path a
    setup command names.
    """
    staged: dict[str, TaskResource] = {}
    if grader:
        for resource in task.resources.verifier:
            staged[f"/tests/{resource.path}"] = resource
    else:
        for resource in (*task.resources.all, *task.resources.worker):
            staged[f"/{resource.path}"] = resource
    commands = "\n".join(environment.setup_commands)
    files: dict[str, bytes] = {}
    for guest, resource in sorted(staged.items()):
        if guest in commands and guest not in files:
            files[guest] = resource_bytes(resource)
    return files


def write_context(environment: EnvironmentRequirements, files: Mapping[str, bytes], directory: Path) -> str:
    """Write the build context: the declared base, the lock files, the declared setup."""
    if environment.docker_image is None:
        raise ValueError("An environment image builds from the task's declared pinned base")
    if "@" not in environment.docker_image:
        raise ValueError(f"The declared base must be digest-pinned: {environment.docker_image}")
    directory.mkdir(parents=True, exist_ok=True)
    for path, data in files.items():
        target = directory / Path(path).name
        target.write_bytes(data)
    lines = [f"FROM {environment.docker_image}"]
    for path in sorted(files):
        lines.append(f"COPY {Path(path).name} {path}")
    for command in environment.setup_commands:
        lines.append(f"RUN {command}")
    if not environment.setup_commands:
        lines.append("RUN true")
    dockerfile = "\n".join(lines) + "\n"
    (directory / "Dockerfile").write_text(dockerfile)
    return dockerfile


def _publish_with_builder(context: Path, repository: str, *, controller_url: str, credential: RegistryCredential) -> str:
    """Publish a build context through the maintained Iris image builder.

    The build and push child jobs inherit the enclosing task's cluster placement
    (``target_cluster=None``): a pin of the enclosing cluster is refused by its own
    peer controller as a non-peer federation target.
    """
    policy = ImageJobPolicy(
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
        timeout=Duration.from_seconds(BUILD_TIMEOUT_SECONDS),
        scheduling_timeout=Duration.from_seconds(BUILD_SCHEDULING_TIMEOUT_SECONDS),
    )
    builder = IrisImageBuilder(
        controller_url=controller_url,
        target_cluster=None,
        credential=credential,
        policy=policy,
    )
    build = docker_build_from_directory(context, BUILD_LIMITS)
    return asyncio.run(builder.publish(build, repository))


def environment_image(
    environment: EnvironmentRequirements,
    files: Mapping[str, bytes],
    *,
    repository: str,
    controller_url: str,
    credential: RegistryCredential,
) -> tuple[str, str]:
    """Build ``environment``'s declared setup into a digest-pinned image.

    ``files`` are the build-context files at their absolute guest paths (the lock
    files the setup commands install from). The Dockerfile keeps the declared base
    and replays the declared setup commands verbatim, so the image is exactly the
    environment the task declares, with its setup already applied. Returns the
    pushed digest-pinned reference and the build context's identity digest.
    """
    with TemporaryDirectory(prefix="atlas-env-build-") as directory:
        context = Path(directory)
        dockerfile = write_context(environment, files, context)
        reference = _publish_with_builder(context, repository, controller_url=controller_url, credential=credential)
    identity = canonical_sha256({"dockerfile": dockerfile, "files": {path: files[path].hex() for path in sorted(files)}})
    return reference, identity


def bake_environment(
    task: TaskSpec,
    *,
    grader: bool,
    controller_url: str,
    credential: RegistryCredential,
    repository: str = ROLLOUT_REPOSITORY,
) -> tuple[TaskSpec, dict]:
    """Build one of the task's declared environments into its digest-pinned image.

    The task's environment is rewritten to the built image with its setup cleared
    (the setup is baked), and the receipt entry carries the image reference and
    identity digest. The declared bytes ride unchanged inside the build.
    """
    environment = task.grader.environment if grader else task.environment_requirements
    if environment is None or not environment.setup_commands:
        return task, {}
    files = setup_resource_files(task, environment, grader=grader)
    reference, identity = environment_image(
        environment, files, repository=repository, controller_url=controller_url, credential=credential
    )
    task = rewrite_baked(task, grader=grader, reference=reference)
    return task, {"role": "grader" if grader else "actor", "identity": identity, "image": reference}


def rewrite_baked(task: TaskSpec, *, grader: bool, reference: str) -> TaskSpec:
    """Point one of the task's environments at an already-built image, setup cleared."""
    baked = (task.grader.environment if grader else task.environment_requirements).model_copy(
        update={"docker_image": reference, "setup_commands": ()}
    )
    if grader:
        return task.model_copy(update={"grader": task.grader.model_copy(update={"environment": baked})})
    return task.model_copy(update={"environment_requirements": baked})
