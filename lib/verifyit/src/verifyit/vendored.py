# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Locations of the vendored source grader families a converter ships as task resources.

Each family's directory holds its scorers below ``scorers/``, plus ``LICENSE`` and ``VENDORED.md``.
The scorers are grader resources, not importable modules: they stay outside ``src/verifyit``, out
of the published wheel and of the staged grading runtime. A converter stages a family below a
task's ``tests`` directory; the registered mode for that family loads the staged modules from there
at grade time, each loader resolving the module from its staged path.
"""

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

from verifyit.file_ops.read import read_text
from verifyit.grade import InvalidTask

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent
"""The package root holding the vendored families: ``lib/verifyit`` in a checkout."""

VENDORED_DIRECTORY = _PACKAGE_ROOT / "vendored"
"""The vendored grader families below the package root."""


def vendored_path(family: str) -> Path:
    """The directory of the vendored grader ``family``, holding its scorers below ``scorers``."""
    directory = VENDORED_DIRECTORY / family
    if not directory.is_dir():
        raise ValueError(f"unknown vendored grader family: {family}")
    return directory


def load_vendored_module(directory: Path, name: str) -> ModuleType:
    """Import the vendored scorer module ``name`` from ``directory`` without registering it.

    Each call re-executes the staged bytes, so two tasks staging different copies never share
    module state.
    """
    source = directory / f"{name}.py"
    if not source.is_file():
        raise FileNotFoundError(f"vendored module not found: {source}")
    spec = importlib.util.spec_from_file_location(name, source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def staged_scorer(directory: Path, name: str) -> ModuleType:
    """The vendored scorer module ``name`` staged under ``directory``.

    Raises ``InvalidTask`` when the staged module is absent or fails to import, so a task that
    ships its scorer incompletely is a task defect rather than an infrastructure failure.
    """
    try:
        return load_vendored_module(directory, name)
    except (FileNotFoundError, ImportError) as error:
        raise InvalidTask(f"cannot load the vendored {name} scorer: {error}") from error


def staged_contract(path: Path) -> dict[str, Any]:
    """The staged JSON grading contract at ``path``. Raises ``InvalidTask`` when absent or malformed."""
    try:
        contract = json.loads(read_text(path))
        json.dumps(contract, allow_nan=False)
    except (OSError, ValueError) as error:
        raise InvalidTask(f"grading contract is not finite JSON: {path}") from error
    if not isinstance(contract, dict):
        raise InvalidTask(f"grading contract is not an object: {path}")
    return contract
