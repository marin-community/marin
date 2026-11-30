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

import re
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from iris.rpc import job_pb2
from rigging.timing import Duration
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import EnvironmentRequirements, TaskSpec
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
"""TaskTrove environments install multi-gigabyte ML stacks (torch, CUDA, tensorflow):
the builder's default 4 GiB memory OOM-kills kaniko's final snapshot of the installed
stack (the silent death at afa7ec3ecb57) and the default 20 GiB disk cannot hold the
uncompressed image.tar the push job uploads, so the ingest route raises both."""
BUILD_MEMORY_BYTES = 32 * 1024**3
BUILD_DISK_BYTES = 80 * 1024**3
ROLLOUT_REPOSITORY = "marin-community/rollout-images"
"""The repository under ghcr.io/marin-community/ that task images push to."""

LOCK_INSTALL = re.compile(r"--require-hashes\s+-r\s+(\S+)")
"""The hashed-lock install a declared setup carries; its lock file rides the task's
resources and is baked into the build context at the referenced absolute path."""

APT_INVOCATION = re.compile(r"(?<![\w-])apt(?:-get)?(?![\w-])")
"""A declared setup command that invokes apt or apt-get (as a shell word, so
``adapt`` or ``snappy`` never match)."""


def referenced_lock_paths(environment: EnvironmentRequirements) -> tuple[str, ...]:
    """The absolute lock-file paths the environment's setup commands install from."""
    paths = []
    for command in environment.setup_commands:
        paths.extend(match.group(1) for match in LOCK_INSTALL.finditer(command))
    return tuple(paths)


def setup_resource_files(task: TaskSpec, *, grader: bool) -> dict[str, bytes]:
    """The staged resources the declared setup replays against, at their guest paths.

    The setup replays on the machine the runtime prepares for the role: the actor's
    machine stages ``all`` and worker resources at their declared paths below ``/``,
    and the grader's machine stages the same resources again — a workspace grader
    replays the actor's setup, and the actor lock rides as a worker resource both
    machines see — plus its verifier resources below ``/tests``.
    """
    files: dict[str, bytes] = {}
    for resource in (*task.resources.all, *task.resources.worker):
        files[f"/{resource.path}"] = resource_bytes(resource)
    if grader:
        for resource in task.resources.verifier:
            files[f"/tests/{resource.path}"] = resource_bytes(resource)
    return files


def write_context(environment: EnvironmentRequirements, files: Mapping[str, bytes], directory: Path) -> str:
    """Write the build context: the declared base, the lock files, the declared setup."""
    if environment.docker_image is None:
        raise ValueError("An environment image builds from the task's declared pinned base")
    if "@" not in environment.docker_image:
        raise ValueError(f"The declared base must be digest-pinned: {environment.docker_image}")
    directory.mkdir(parents=True, exist_ok=True)
    mirrors: dict[str, str] = {}
    for path, data in files.items():
        mirror = Path(path).relative_to("/").as_posix()
        mirrors[path] = mirror
        target = directory / mirror
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    lines = [f"FROM {environment.docker_image}"]
    if any(APT_INVOCATION.search(command) for command in environment.setup_commands):
        # The bake runs noninteractively: a declared apt step that prompts on a conffile
        # (tzdata and friends) would otherwise hang the non-tty in-region build until the
        # timeout. ARG keeps the default build-scoped — the declared command bytes replay
        # verbatim and the pushed image's runtime env carries no added variable; a setup
        # that assigns its own DEBIAN_FRONTEND still overrides it inline.
        lines.append("ARG DEBIAN_FRONTEND=noninteractive")
    has_pip = any("pip install" in command for command in environment.setup_commands)
    if has_pip:
        # Locked installs upgrade distro-owned packages on Debian bases (python:3.10-slim
        # ships wheel without a RECORD); pip refuses the uninstall and the declared setup
        # exits 1. The bake installs the declared locks over them, byte-verbatim commands
        # unchanged; after baking the setup is cleared, so nothing replays at runtime.
        lines.append("ENV PIP_IGNORE_INSTALLED=1")
    for path in sorted(files):
        lines.append(f"COPY {mirrors[path]} {path}")
    for command in environment.setup_commands:
        lines.append(f"RUN {command}")
    if not environment.setup_commands:
        lines.append("RUN true")
    dockerfile = "\n".join(lines) + "\n"
    (directory / "Dockerfile").write_text(dockerfile)
    return dockerfile


def publish_with_builder(context: Path, repository: str, *, controller_url: str, credential: RegistryCredential) -> str:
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
    return builder.publish_with_timings(
        build, repository, memory_bytes=BUILD_MEMORY_BYTES, disk_bytes=BUILD_DISK_BYTES
    ).image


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
        reference = publish_with_builder(context, repository, controller_url=controller_url, credential=credential)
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
    files = setup_resource_files(task, grader=grader)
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
