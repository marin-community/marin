# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resume an existing sealed execution without changing its worker or population identity."""

import re
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution
from experiments.post_training.task_curation.ingest_stages.ingest_config import GIT_REVISION
from experiments.post_training.task_curation.ingest_stages.planning import execution_root
from experiments.post_training.task_curation.release_stages.plan_derivation import _freeze_artifact_version


def frozen_execution(current: IngestExecution, revision: str, repo_root: Path) -> IngestExecution:
    """Require an existing execution at the exact reviewed policy and worker revision."""
    if re.fullmatch(GIT_REVISION, revision) is None:
        raise ValueError("execution revision must be a full immutable Git revision")
    root = execution_root(current.policy, revision)
    path = StoragePath(root) / "execution.json"
    if not path.exists():
        raise ValueError("resume requires an existing sealed execution")
    execution = IngestExecution.model_validate_json(path.read_bytes())
    if (
        execution.policy != current.policy
        or execution.source_revision != revision
        or execution.worker_argv != current.worker_argv
        or execution.artifact_root != root
        or execution.artifact_version != _freeze_artifact_version(repo_root, revision)
    ):
        raise ValueError("saved execution differs from the reviewed policy, code or canonical location")
    return execution


@contextmanager
def execution_checkout(execution: IngestExecution, repo_root: Path) -> Iterator[Path]:
    """Keep host orchestration current while bundling the original immutable worker."""
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    if head == execution.source_revision:
        yield repo_root
        return
    with TemporaryDirectory(prefix=".atlas-ingest-resume-", dir=repo_root.parent) as temporary:
        checkout = Path(temporary) / "checkout"
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(checkout), execution.source_revision],
            cwd=repo_root,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        try:
            (checkout / ".venv").symlink_to(repo_root / ".venv", target_is_directory=True)
            yield checkout
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(checkout)],
                cwd=repo_root,
                check=True,
                stdout=subprocess.DEVNULL,
            )
