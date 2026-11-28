# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a declared task environment into a digest-pinned image before backend controls.

A declared setup may install Debian or Python packages (the TaskTrove archives lower
``apt-get`` and locked ``pip install`` steps into setup commands), and the control
sandboxes run with the network denied: a machine that replays those commands at startup
cannot start. The census builds such environments into images before measuring; this
module is the ingest chain's equivalent (ruling 2026-11-28): the declared environment
bytes are kept intact, the setup is baked into a digest-pinned image in-region, the
controls run on that image offline, and the artifact digest is recorded in the receipt.

The build reuses the census image machinery: the same internal push namespace, the same
linux/amd64 buildx route, the same identity scheme (a content digest of the build
context), so two builds of one declared environment push the same reference.
"""

import re
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from taskcompendium.identity import canonical_sha256
from taskcompendium.models import EnvironmentRequirements, TaskSpec

from experiments.post_training.task_curation.images.build import (
    DEFAULT_REPOSITORY,
    _push_image,
    image_tag,
)

LOCK_INSTALL = re.compile(r"--require-hashes\s+-r\s+(\S+)")
"""The hashed-lock install a declared setup carries; its lock file rides the task's
resources and is baked into the build context at the referenced absolute path."""


def referenced_lock_paths(environment: EnvironmentRequirements) -> tuple[str, ...]:
    """The absolute lock-file paths the environment's setup commands install from."""
    paths = []
    for command in environment.setup_commands:
        paths.extend(match.group(1) for match in LOCK_INSTALL.finditer(command))
    return tuple(paths)


def environment_image(
    environment: EnvironmentRequirements, files: Mapping[str, bytes], repository: str = DEFAULT_REPOSITORY
) -> tuple[str, str]:
    """Build ``environment``'s declared setup into a digest-pinned image.

    ``files`` are the build-context files at their absolute guest paths (the lock
    files the setup commands install from). The Dockerfile keeps the declared base
    and replays the declared setup commands verbatim, so the image is exactly the
    environment the task declares, with its setup already applied. Returns the
    pushed image reference and the build context's identity digest.
    """
    if environment.docker_image is None:
        raise ValueError("An environment image builds from the task's declared pinned base")
    if "@" not in environment.docker_image:
        raise ValueError(f"The declared base must be digest-pinned: {environment.docker_image}")
    lines = [f"FROM {environment.docker_image}"]
    for path in sorted(files):
        lines.append(f"COPY {Path(path).name} {path}")
    for command in environment.setup_commands:
        lines.append(f"RUN {command}")
    if not environment.setup_commands:
        lines.append("RUN true")
    dockerfile = "\n".join(lines) + "\n"
    identity = canonical_sha256({"dockerfile": dockerfile, "files": {path: files[path].hex() for path in sorted(files)}})
    with TemporaryDirectory(prefix="atlas-env-build-") as directory:
        context = Path(directory)
        (context / "Dockerfile").write_text(dockerfile)
        for path, data in files.items():
            target = context / Path(path).name
            target.write_bytes(data)
        tag = image_tag(repository, identity)
        reference = f"{repository}@{_push_image(context, tag)}"
    return reference, identity


def lock_bytes_for(task: TaskSpec, paths: tuple[str, ...]) -> dict[str, bytes]:
    """The task resources' bytes at the absolute paths the setup commands reference.

    A locked setup installs from ``/locks/actor.lock`` (a worker resource) and
    ``/tests/locks/grader.lock`` (a verifier resource); the build context needs
    those bytes at the referenced paths.
    """
    wanted = set(paths)
    files: dict[str, bytes] = {}
    for resource in (*task.resources.worker, *task.resources.verifier, *task.resources.all):
        for absolute in (f"/{resource.path}", f"/tests/{resource.path}"):
            if absolute in wanted and absolute not in files:
                from taskcompendium.runtime.resources import resource_bytes  # noqa: PLC0415

                files[absolute] = resource_bytes(resource)
    missing = sorted(wanted - set(files))
    if missing:
        raise ValueError(f"The task's resources do not carry the setup's lock files: {missing}")
    return files


def bake_environment(task: TaskSpec, *, grader: bool, repository: str = DEFAULT_REPOSITORY) -> tuple[TaskSpec, dict]:
    """Build one of the task's declared environments into its digest-pinned image.

    The task's environment is rewritten to the built image with its setup cleared
    (the setup is baked), and the receipt entry carries the image reference and
    identity digest. The declared bytes ride unchanged inside the build.
    """
    environment = task.grader.environment if grader else task.environment_requirements
    if environment is None or not environment.setup_commands:
        return task, {}
    files = lock_bytes_for(task, referenced_lock_paths(environment))
    reference, identity = environment_image(environment, files, repository)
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
