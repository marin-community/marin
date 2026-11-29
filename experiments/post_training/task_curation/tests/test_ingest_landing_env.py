# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ephemeral ingest worktrees build their own environments at their heads."""

import subprocess
from pathlib import Path

import pytest

from experiments.post_training.task_curation.ingest_stages.landing import (
    prepare_landing_environment,
)

# The canonical CI pytest environment shape (all-packages, no default groups, cpu+dedup
# extras, the test group for pytest-xdist); pinned literally so a drift fails here.
CANONICAL_SYNC = (
    "uv",
    "sync",
    "--all-packages",
    "--no-default-groups",
    "--extra",
    "cpu",
    "--extra",
    "dedup",
    "--group",
    "test",
)


def test_landing_worktree_builds_its_own_environment(monkeypatch, tmp_path):
    """The worktree's uv environment is built at its head, never symlinked.

    The shared host editable install resolved imports through the HOST's revision, so
    any library change another lane landed between the host's rebase and this
    worktree's gates broke them (the ExclusionReason.DELIVERY_CONTRACT_MISSING
    AttributeError). The worktree's own sync always matches the code the gates
    validate.
    """
    checkout = tmp_path / "repair-census"
    (checkout / ".venv").mkdir(parents=True)
    target = tmp_path / "atlas-ingest-landing-0123456789abcdef"
    target.mkdir()
    invoked = []

    def sync(command, cwd, check):
        invoked.append((command, Path(cwd)))
        (Path(cwd) / ".venv").mkdir()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", sync)
    prepare_landing_environment(target)

    assert invoked == [(CANONICAL_SYNC, target)]
    assert (target / ".venv").is_dir()
    assert not (target / ".venv").is_symlink()


def test_failed_environment_build_aborts_the_landing(monkeypatch, tmp_path):
    """A failed sync stops the landing instead of running gates without an environment."""
    target = tmp_path / "target"
    target.mkdir()

    def failing_sync(command, cwd, check):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", failing_sync)
    with pytest.raises(subprocess.CalledProcessError):
        prepare_landing_environment(target)
