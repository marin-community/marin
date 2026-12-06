# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared staging for the vendored-family mode tests.

The grade boundary both families' tests exercise: a converter stages the family's scorers below
``tests/scorers`` and the row's grading fields as ``tests/contract.json``; the mode loads the
staged modules and reads the contract from there.
"""

import shutil
from pathlib import Path

import pytest

from verifyit.vendored import vendored_path


def _staged_family(family: str, tmp_path: Path) -> tuple[Path, Path]:
    """Stage one vendored family below ``tmp_path``'s tests directory, and its workspace."""
    tests = tmp_path / "tests"
    (tests / "scorers").mkdir(parents=True)
    shutil.copytree(vendored_path(family) / "scorers", tests / "scorers", dirs_exist_ok=True)
    workspace = tmp_path / "app"
    workspace.mkdir()
    return tests, workspace


@pytest.fixture
def cascade_staged(tmp_path: Path) -> tuple[Path, Path]:
    """A staged tests directory holding the Cascade family's scorers, and the agent's workspace."""
    return _staged_family("cascade", tmp_path)


@pytest.fixture
def litmus_staged(tmp_path: Path) -> tuple[Path, Path]:
    """A staged tests directory holding the Litmus family's scorer, and the agent's workspace."""
    return _staged_family("litmus", tmp_path)
