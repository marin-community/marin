# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared staging for mode tests: a tests directory, an agent workspace, and its helpers."""

from pathlib import Path

import pytest


@pytest.fixture
def staged(tmp_path: Path):
    """A staged tests directory and the agent's workspace."""
    tests = tmp_path / "tests"
    tests.mkdir()
    workspace = tmp_path / "app"
    workspace.mkdir()
    return tests, workspace
