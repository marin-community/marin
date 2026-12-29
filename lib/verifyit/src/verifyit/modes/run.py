# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode-specific execution setup and required-test grading helpers."""

import shlex
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from verifyit.execution.command import Completed, run_command
from verifyit.grade import InvalidTask, Reward, scored
from verifyit.spec import DEFAULT_WORKSPACE, GotestSpec, JunitSpec, PytestSpec, StdioSpec

STDERR_TAIL = 2000
"""Characters of stderr kept in a reward detail."""


def workdir(spec: StdioSpec | PytestSpec | JunitSpec | GotestSpec, workspace: Path) -> Path:
    """The directory a command runs in.

    A spec that left ``workspace`` at the container default defers to the caller's workspace, so a
    local gate can grade a task in a temporary directory.
    """
    declared = Path(spec.workspace)
    if spec.workspace == DEFAULT_WORKSPACE and workspace != declared:
        return workspace
    return declared


def run_setup(command: str, tests_dir: Path, workspace: Path, timeout: float) -> Completed:
    """Run a spec's ``setup`` shell command in the workspace with the tests directory in its environment."""
    env = {"VERIFYIT_TESTS_DIR": str(tests_dir), "VERIFYIT_WORKSPACE": str(workspace)}
    return run_command(["bash", "-lc", command], workspace, timeout, env=env)


def split_command(command: str) -> list[str]:
    """Parse an executable command into argv without shell interpretation."""
    argv = shlex.split(command)
    if not argv:
        raise InvalidTask("command is empty")
    return argv


def check_ids(
    outcomes: Mapping[str, bool],
    must_pass: Sequence[str],
    must_not_break: Sequence[str],
    **detail: object,
) -> Reward:
    """Score a run of a test framework.

    ``outcomes`` maps a test id to whether it passed and omits tests that neither passed nor failed,
    such as skipped ones. When ``must_pass`` or ``must_not_break`` names ids, every one of them must
    be present and passing; an id the run never reported counts as failed. When both lists are empty
    the whole suite must pass and at least one test must have run.
    """
    required = [*must_pass, *must_not_break]
    if required:
        failures = [test_id for test_id in required if not outcomes.get(test_id, False)]
        return _reward(len(required) - len(failures), len(required), failures, detail)
    if not outcomes:
        return scored(0.0, reason="no_tests", passed=0, total=0, **detail)
    failures = [test_id for test_id, passed in outcomes.items() if not passed]
    return _reward(len(outcomes) - len(failures), len(outcomes), failures, detail)


def name_only_outcomes(outcomes: Mapping[str, bool], required: Sequence[str]) -> dict[str, bool]:
    """Resolve a required id that names only the test against the ids a framework reported.

    A report prefixes every id with its package or class, so a bare required id such as ``TestAdd``
    matches each reported id whose own name is ``TestAdd``. One trailing empty ``()`` and runs of
    whitespace are ignored because reporters disagree about whether they print them. A required id
    that carries a prefix must still match the report's id, and a bare name the report repeats across
    packages or classes passes only when every reported occurrence passed.

    A prefix ends in a dot, so every suffix after one of a reported id's dots is the id as it looks
    without that prefix; a ``go test`` case whose own name holds dots, such as
    ``TestLookup/module github.com/x/y``, therefore resolves against
    ``example.com/m/pkg.TestLookup/module github.com/x/y``.
    """
    reported = dict(outcomes)
    for test_id, passed in outcomes.items():
        reported.setdefault(_normalized_id(test_id), passed)
    owners: dict[str, list[str]] = defaultdict(list)
    for test_id in reported:
        normalized = _normalized_id(test_id)
        for index, character in enumerate(normalized):
            if character == ".":
                owners[normalized[index + 1 :]].append(test_id)
    resolved = dict(reported)
    for reference in required:
        normalized = _normalized_id(reference)
        if normalized in reported:
            resolved[reference] = reported[normalized]
        elif "." not in _function_segment(normalized):
            matches = owners.get(normalized)
            if matches:
                resolved[reference] = all(reported[test_id] for test_id in matches)
    return resolved


def _normalized_id(test_id: str) -> str:
    """The id with runs of whitespace collapsed and one trailing empty ``()`` removed."""
    collapsed = " ".join(test_id.split())
    return collapsed[:-2] if collapsed.endswith("()") else collapsed


def _function_segment(test_id: str) -> str:
    """The id before its first subtest separator, where a released prefix would sit."""
    return test_id.partition("/")[0]


def _reward(passed: int, total: int, failures: Sequence[str], detail: dict) -> Reward:
    if failures:
        return scored(0.0, passed=passed, total=total, first_failure=failures[0], **detail)
    return scored(1.0, passed=passed, total=total, **detail)
