# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The grader contract the three chip-layout sources share.

Each source's grader is a script at ``/tests/grade.py`` that runs on the agent's own machine, where
the image already carries the tools the task needs, and prints its reward as the last line. The
task's hidden data travels as ``/tests/config.json``.
"""

import json
from typing import Any

from taskcompendium.models import AgentMachine, ScriptGrader

GRADE_ARGV = ("python3", "/tests/grade.py")


def json_bytes(value: Any) -> bytes:
    """A compact, key-sorted JSON document as a task resource's bytes."""
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


def workspace_grader(timeout: float) -> ScriptGrader:
    """Grade with ``/tests/grade.py`` on the machine the agent worked on."""
    return ScriptGrader(
        argv=GRADE_ARGV,
        cwd="/",
        placement=AgentMachine(),
        answer_path=None,
        timeout=timeout,
    )
