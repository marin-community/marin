# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source image recipes with the checked-out Verifyit package."""

import gzip
import io
import re
import shlex
import tarfile
from functools import cache
from pathlib import Path

from shellbox.image import DockerBuildContext, TaskResource
from taskcompendium.runtime.local import context_paths
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import DOCKERFILE, UV_IMAGE

VERIFYIT_CONTEXT = "taskcompendium-verifyit"
VERIFYIT_ARCHIVE = f"{VERIFYIT_CONTEXT}.tar.gz"
VERIFYIT_INSTALL_DIRECTORY = "/opt/taskcompendium-verifyit"
VERIFYIT_INSTALL = (
    "# --- verifyit ---\n"
    "RUN command -v git >/dev/null || (apt-get update && apt-get install -y --no-install-recommends git"
    " && rm -rf /var/lib/apt/lists/*)\n"
    f"COPY --from={UV_IMAGE} /uv /usr/local/bin/uv\n"
    f"COPY {VERIFYIT_ARCHIVE} /tmp/{VERIFYIT_ARCHIVE}\n"
    f"RUN mkdir -p {VERIFYIT_INSTALL_DIRECTORY} && tar -xzf /tmp/{VERIFYIT_ARCHIVE} -C {VERIFYIT_INSTALL_DIRECTORY}"
    f" && rm /tmp/{VERIFYIT_ARCHIVE}\n"
    'RUN UV_TOOL_BIN_DIR=/usr/local/bin uv tool install --python ">=3.11" {package}\n'
)


def is_verifyit_context_path(path: str) -> bool:
    """Whether a build-context path carries the bundled verifier."""
    return path == VERIFYIT_ARCHIVE or path.startswith(VERIFYIT_CONTEXT + "/")


def verifyit_source_paths(package: Path) -> tuple[Path, ...]:
    return (package / "pyproject.toml", package / "README.md", *context_paths(package / "src/verifyit"))


def _verifyit_archive(package: Path) -> bytes:
    """One reproducible gzipped tar of the verifier sources, with sorted entries and no owner or times.

    The checked-out package is 83 files; carrying them as loose build-context files put ~850 KB into
    every task's spec, which is most of a multi-gigabyte converted corpus. One archive is a quarter the
    bytes and one context file.
    """
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for path in sorted(verifyit_source_paths(package)):
                data = path.read_bytes()
                info = tarfile.TarInfo(path.relative_to(package).as_posix())
                info.size = len(data)
                info.mode = 0o644
                info.mtime = 0
                archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


@cache
def verifyit_build_files(package: Path) -> tuple[TaskResource, ...]:
    """Bundle the checked-out package used by the source recipe as one archive."""
    return (inline_resource(VERIFYIT_ARCHIVE, _verifyit_archive(package)),)


def _context_files(dockerfile: str, archive_resources: tuple[TaskResource, ...]) -> tuple[TaskResource, ...]:
    recipe = inline_resource("Dockerfile", dockerfile.encode())
    original = next((resource for resource in archive_resources if resource.path == DOCKERFILE), None)
    if original is not None:
        recipe = original.model_copy(update={"path": "Dockerfile", "source": recipe.source})
    files = (
        recipe,
        *(
            resource.model_copy(update={"path": resource.path.removeprefix("environment/")})
            for resource in archive_resources
            if resource.path.startswith("environment/") and resource.path != DOCKERFILE
        ),
    )
    if any(resource.path.startswith(VERIFYIT_CONTEXT) for resource in files):
        raise ValueError("Source build context occupies the bundled verifier path")
    return files


def plain_build_context(dockerfile: str, archive_resources: tuple[TaskResource, ...]) -> DockerBuildContext:
    """The source actor build context without the verifier install."""
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(line.rstrip() for line in dockerfile.splitlines())).strip("\n")
    return DockerBuildContext(files=_context_files(body, archive_resources))


def verifyit_build_context(
    dockerfile: str, archive_resources: tuple[TaskResource, ...], *, package: Path, extras: tuple[str, ...] = ()
) -> DockerBuildContext:
    """Retain source environment files and append the bundled verifier installation."""
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(line.rstrip() for line in dockerfile.splitlines())).strip("\n")
    target = VERIFYIT_INSTALL_DIRECTORY + (f"[{','.join(extras)}]" if extras else "")
    dockerfile = body + "\n\n" + VERIFYIT_INSTALL.format(package=shlex.quote(target))
    return DockerBuildContext(files=(*_context_files(dockerfile, archive_resources), *verifyit_build_files(package)))
