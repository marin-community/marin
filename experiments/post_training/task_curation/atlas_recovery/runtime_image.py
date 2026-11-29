# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a bounded runtime context for the maintained in-region Iris image builder."""

import argparse
import json
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

from iris.cluster.client.bundle import collect_workspace_files
from iris.version import iris_tree_date
from taskforge.sandbox.images import BUILD_LIMITS, build_context_archive, build_digest, docker_build_from_directory

from experiments.post_training.task_curation.atlas_recovery.runtime_contract import RuntimeContext

POSTGRES_BASE = "docker.io/pgvector/pgvector@sha256:eb2a451bbc37d71947fafac0bb76d2992c6aafb305942a708e0d6c567eb42985"
UV_BASE = "ghcr.io/astral-sh/uv@sha256:a12ede1e6dc90d3b3e600d0901731e71f0ab0f4d72683ea097b76c19c43cc8df"
PYTHON_VERSION = "3.12.15"
RUNTIME_PACKAGES = ("iris", "finestore", "rigging", "finelog", "taskcompendium", "verifyit", "shellbox")


def dockerfile(revision: str, iris_date: str) -> str:
    """Return Dockerfile text for the pinned PostgreSQL 16 runtime and Python dependencies.

    Args:
        revision: Marin checkout Git revision recorded in the image's code-revision label.
        iris_date: Iris tree's last commit date (YYYY-MM-DD), stored in IRIS_REVISION_DATE.
    """
    return f"""FROM {UV_BASE} AS uv
FROM {POSTGRES_BASE}
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_PROJECT_ENVIRONMENT=/opt/atlas/.venv UV_LINK_MODE=copy
ENV PATH=/opt/atlas/.venv/bin:/usr/lib/postgresql/16/bin:/usr/local/bin:/usr/bin:/bin
ENV IRIS_REVISION_DATE={iris_date}
LABEL atlas.code_revision={revision}
WORKDIR /opt/atlas
COPY . .
RUN uv python install {PYTHON_VERSION} \\
    && uv sync --frozen --no-dev --no-editable --package marin-iris --python {PYTHON_VERSION} \\
    && uv sync --frozen --no-dev --no-editable --inexact --package marin-finestore --extra postgres \\
    && uv sync --frozen --no-dev --no-editable --inexact --package marin-taskcompendium \\
    && uv cache clean
RUN python -c "import cryptography, pg8000, pyarrow, finestore.atlas.schema, iris.client, taskcompendium.models" \\
    && command -v gosu \\
    && postgres --version | grep -E '^postgres \\(PostgreSQL\\) 16\\.'
RUN mkdir /workspace
WORKDIR /workspace
ENTRYPOINT []
CMD []
"""


def write_context(repository: Path, destination: Path, archive: Path) -> RuntimeContext:
    """Seal only reviewed source and lock bytes; never build or download an image locally."""
    repository = repository.resolve()
    destination = destination.resolve()
    if destination.is_relative_to(repository) or destination.exists() or archive.exists():
        raise ValueError("use fresh output paths outside the source checkout")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=repository):
        raise ValueError("runtime builds require a clean reviewed source checkout")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    iris_date = iris_tree_date(repository / "lib" / "iris")
    if not iris_date:
        raise ValueError("the runtime must retain the maintained Iris client revision date")
    prefixes = tuple(f"lib/{name}/" for name in RUNTIME_PACKAGES)
    files = tuple(
        path
        for path in collect_workspace_files(repository)
        if path.name == "pyproject.toml"
        or path.relative_to(repository).as_posix() in ("uv.lock", "LICENSE", "README.md")
        or path.relative_to(repository).as_posix().startswith((*prefixes, "config/"))
    )
    if any(path.is_symlink() for path in files):
        raise ValueError("a runtime context cannot dereference source symlinks")
    destination.mkdir(parents=True)
    for path in files:
        target = destination / path.relative_to(repository)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    (destination / "Dockerfile").write_text(dockerfile(revision, iris_date))
    build = docker_build_from_directory(destination, BUILD_LIMITS)
    content = build_context_archive(build)
    archive.write_bytes(content)
    return RuntimeContext(
        code_revision=revision,
        uv_lock_sha256=sha256((repository / "uv.lock").read_bytes()).hexdigest(),
        build_digest=build_digest(build),
        archive_sha256=sha256(content).hexdigest(),
        archive_bytes=len(content),
        file_count=len(build.files),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    receipt = write_context(args.repository, args.directory, args.archive)
    print(json.dumps(receipt.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
