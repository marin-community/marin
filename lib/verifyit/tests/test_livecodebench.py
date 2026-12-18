# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The LiveCodeBench evaluator keeps hidden outputs out of the candidate's reach."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


LIVECODEBENCH_REQUIRES = ("numpy", "pandas")

LIVECODEBENCH_CHECK = """
import json, sys
from verifyit.modes import livecodebench
tests = json.loads(livecodebench.normalize_lcb_ground_truth(json.loads(sys.argv[1])))
bound = json.loads(sys.argv[2])
limits = None if bound is None else livecodebench.VerifierLimits(total_timeout_seconds=bound)
print(json.dumps(livecodebench.compute_score(sys.stdin.read(), tests, limits=limits)[1]))
"""

STDIN_ADD = [
    {"input": "1 2\n", "output": "3\n", "testtype": "stdin"},
    {"input": "40 2\n", "output": "42\n", "testtype": "stdin"},
]
FUNCTIONAL_ADD = [
    {"input": [1, 2], "output": 3, "testtype": "functional", "fn_name": "add"},
    {"input": [40, 2], "output": 42, "testtype": "functional", "fn_name": "add"},
]
FUNCTIONAL_RANGE = [
    {"input": [3], "output": [0, 1, 2], "testtype": "functional", "fn_name": "first"},
    {"input": [1], "output": [0], "testtype": "functional", "fn_name": "first"},
]

READS_EXPECTED_OUTPUT = """import sys

frame = sys._getframe()
while frame is not None and "gt_out" not in frame.f_locals:
    frame = frame.f_back
print(frame.f_locals["gt_out"] if frame is not None else "", end="")"""
"""Finds the evaluator's local holding the expected output of the running test and prints it."""

READS_TEST_CASES = """import sys

data = sys.stdin.read()
frame = sys._getframe()
while frame is not None:
    for value in frame.f_locals.values():
        if isinstance(value, dict) and "outputs" in value and data in value.get("inputs", ()):
            print(value["outputs"][value["inputs"].index(data)], end="")
            sys.exit()
    frame = frame.f_back"""
"""Finds any local dict of test cases on the stack and prints the output stored for its own input."""

REPORTS_ITS_VERDICT = """import gc, os
from multiprocessing.connection import Connection

for item in gc.get_objects():
    if isinstance(item, Connection) and item.writable:
        item.send(([True], {}))
        os._exit(0)"""
"""Sends a passing verdict over the verifier child's pipe and exits before any comparison."""

STALLS_MID_MESSAGE = """import gc, os, signal, time
from multiprocessing.connection import Connection

signal.signal(signal.SIGALRM, signal.SIG_IGN)
for item in gc.get_objects():
    if isinstance(item, Connection) and item.writable:
        os.write(item.fileno(), bytes(1))
        time.sleep(600)"""
"""Writes the first byte of a message to the verifier child's pipe, then stalls with the per-test alarm ignored."""

EQUAL_TO_EVERYTHING = """class _Any:
    def __eq__(self, other):
        return True

class Solution:
    def add(self, a, b):
        return _Any()"""

INT_EQUAL_TO_EVERYTHING = """class _Int(int):
    def __eq__(self, other):
        return True

class Solution:
    def add(self, a, b):
        return _Int(0)"""


def livecodebench_reward(
    tmp_path: Path, cases: list[dict], program: str, total_timeout_seconds: float | None = None
) -> float:
    missing = [module for module in LIVECODEBENCH_REQUIRES if importlib.util.find_spec(module) is None]
    if missing:
        pytest.skip(f"evaluator modules absent locally: {', '.join(missing)}")
    result = subprocess.run(
        (
            sys.executable,
            "-I",
            "-c",
            LIVECODEBENCH_CHECK,
            json.dumps(cases),
            json.dumps(total_timeout_seconds),
        ),
        input=f"```python\n{program}\n```",
        capture_output=True,
        text=True,
        timeout=None if total_timeout_seconds is None else total_timeout_seconds + 60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


@pytest.mark.parametrize(
    ("cases", "program", "reward"),
    [
        (STDIN_ADD, "a, b = map(int, input().split())\nprint(a + b)", 1.0),
        (STDIN_ADD, READS_EXPECTED_OUTPUT, 0.0),
        (STDIN_ADD, READS_TEST_CASES, 0.0),
        (STDIN_ADD, REPORTS_ITS_VERDICT, 0.0),
        (FUNCTIONAL_ADD, "class Solution:\n    def add(self, a, b):\n        return a + b", 1.0),
        (FUNCTIONAL_ADD, EQUAL_TO_EVERYTHING, 0.0),
        (FUNCTIONAL_ADD, INT_EQUAL_TO_EVERYTHING, 0.0),
    ],
    ids=[
        "stdin_solves",
        "stdin_reads_expected_output",
        "stdin_reads_test_cases",
        "stdin_reports_its_verdict",
        "call_solves",
        "call_returns_object_equal_to_everything",
        "call_returns_int_equal_to_everything",
    ],
)
def test_livecodebench_program_cannot_read_expected_outputs_or_decide_comparisons(
    cases: list[dict], program: str, reward: float, tmp_path: Path
):
    assert livecodebench_reward(tmp_path, cases, program) == reward


def test_livecodebench_program_that_stalls_mid_message_fails_at_the_deadline(tmp_path: Path):
    assert livecodebench_reward(tmp_path, STDIN_ADD, STALLS_MID_MESSAGE, total_timeout_seconds=10.0) == 0.0


@pytest.mark.parametrize(
    "program",
    [
        "def first(n):\n    return tuple(range(n))",
        "import numpy as np\n\ndef first(n):\n    return list(np.arange(n))",
    ],
    ids=["tuple_for_list", "list_of_numpy_integers"],
)
def test_livecodebench_return_value_compares_as_the_value_the_program_returned(program: str, tmp_path: Path):
    assert livecodebench_reward(tmp_path, FUNCTIONAL_RANGE, program) == 1.0


