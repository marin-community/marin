# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a task's script grader in the test process, with the sandbox's paths pointed at a temp root."""

import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import resource_bytes
from verifyit.spec import DEFAULT_OUTPUT


def run_grade_script(task: TaskSpec, reply: str, root: Path, edits: Mapping[str, str] | None = None) -> float:
    """Stage ``task``'s verifier resources and ``reply`` under ``root`` and return the printed reward.

    The grader script expects the sandbox layout, so its absolute ``/tests`` and ``/app`` paths are
    rewritten to the staging root before it runs. ``edits`` replaces literal script text first.
    """
    for resource in task.resources.verifier:
        path = root / "tests" / resource.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resource_bytes(resource))
    answer = root / DEFAULT_OUTPUT.lstrip("/")
    answer.parent.mkdir(parents=True, exist_ok=True)
    answer.write_text(reply)
    script = (root / "tests/grade.py").read_text().replace('"/tests', f'"{root}/tests').replace('"/app', f'"{root}/app')
    for literal, replacement in (edits or {}).items():
        script = script.replace(literal, replacement)
    result = subprocess.run((sys.executable, "-I", "-c", script), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return float(result.stdout.splitlines()[-1])
