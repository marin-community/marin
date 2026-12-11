# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import json
import pickle
import subprocess
import sys
import zlib
from pathlib import Path

import pytest
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.models import ImportRejection
from taskcompendium.runtime.resources import resource_bytes

from experiments.evaluation.benchmarks.livecodebench import source
from experiments.post_training.task_curation.tests.conversion import convert_row

CORRECT = "class Solution:\n    def add(self, a: int, b: int) -> int:\n        return a + b"
PUBLIC_ONLY = "class Solution:\n    def add(self, a: int, b: int) -> int:\n        return 3"


def encoded_private_tests(payload: object) -> str:
    """Encode a payload the way LiveCodeBench stores ``private_test_cases``."""
    return base64.b64encode(zlib.compress(pickle.dumps(payload))).decode()


def source_row(private_test_cases: str) -> dict:
    return {
        "question_title": "Add",
        "question_content": "Return the sum of a and b.",
        "platform": "leetcode",
        "question_id": "9001",
        "contest_id": "weekly-contest-1",
        "contest_date": "2025-01-04T00:00:00",
        "starter_code": "class Solution:\n    def add(self, a: int, b: int) -> int:\n        ",
        "difficulty": "easy",
        "public_test_cases": json.dumps([{"input": "1\n2", "output": "3", "testtype": "functional"}]),
        "private_test_cases": private_test_cases,
        "metadata": json.dumps({"func_name": "add"}),
    }


def converted(row: dict) -> TaskSpec | ImportRejection:
    dataset = source().config
    assert dataset is not None
    return convert_row(dataset.recipe, row)


def grade(task: TaskSpec, program: str, tmp_path: Path, **config: object) -> tuple[float, dict | None]:
    """Run the task's grade script on a reply, as the grader machine does; return the reward and any failure."""
    for module in ("numba", "numpy", "pandas"):
        pytest.importorskip(module)
    for resource in task.resources.verifier:
        path = tmp_path / resource.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resource_bytes(resource))
    answer = tmp_path / "answer.txt"
    answer.write_text(program)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({**json.loads(config_path.read_text()), "answer_path": str(answer), **config}))
    result = subprocess.run((sys.executable, tmp_path / "grade.py"), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    *failure, reward = result.stdout.splitlines()
    return float(reward), json.loads(failure[0])["failure"] if failure else None


def fenced(program: str) -> str:
    return f"```python\n{program}\n```"


@pytest.fixture
def functional_task() -> TaskSpec:
    private = json.dumps([{"input": "-5\n5", "output": "0", "testtype": "functional"}])
    task = converted(source_row(encoded_private_tests(private)))
    assert isinstance(task, TaskSpec)
    return task


def stdin_task(test_input: str, output: str) -> TaskSpec:
    row = {
        **source_row(encoded_private_tests("[]")),
        "starter_code": "",
        "public_test_cases": json.dumps([{"input": test_input, "output": output, "testtype": "stdin"}]),
        "metadata": "{}",
    }
    task = converted(row)
    assert isinstance(task, TaskSpec)
    return task


@pytest.mark.parametrize(
    ("reply", "reward"),
    [
        (fenced(CORRECT), 1.0),
        (f"Draft:\n{fenced(PUBLIC_ONLY)}\nFixed:\n{fenced(CORRECT)}", 1.0),
        (f"Draft:\n{fenced(CORRECT)}\nFinal:\n{fenced(PUBLIC_ONLY)}", 0.0),
    ],
)
def test_grader_scores_the_last_program_on_public_and_private_tests(functional_task, reply, reward, tmp_path):
    assert grade(functional_task, reply, tmp_path)[0] == reward


ADD = "class Solution:\n    def add(self, a, b):\n        "


@pytest.mark.parametrize(
    ("reply", "reason", "test", "error"),
    [
        ("no program here", "no_code", None, None),
        (fenced("def add(a, b:"), "load_error", None, "SyntaxError"),
        (fenced("import absent_package\n" + CORRECT), "load_error", None, "ModuleNotFoundError"),
        (fenced("while True: pass"), "time_limit", None, "TimeoutException"),
        (fenced(PUBLIC_ONLY), "wrong_answer", 1, None),
        (fenced(ADD + "return a + b + 0 * (1 // (a + b))"), "runtime_error", 1, "ZeroDivisionError"),
        (fenced(ADD + "while a < 0: pass\n        return a + b"), "time_limit", 1, "TimeoutException"),
        (fenced("import os\n" + ADD + "os._exit(3)"), "process_exit", None, "exit code 3"),
    ],
)
def test_failed_reply_reports_why_and_where(functional_task, reply, reason, test, error, tmp_path):
    reward, failure = grade(functional_task, reply, tmp_path, per_test_timeout=1)
    assert reward == 0.0
    assert failure is not None
    assert (failure["reason"], failure["test"]) == (reason, test)
    assert failure["error"] is None if error is None else failure["error"].startswith(error)


@pytest.mark.parametrize(("digits", "reward"), [(50_000, 1.0), (51_000, 0.0)])
def test_programs_print_integers_up_to_the_official_digit_limit(digits, reward, tmp_path):
    task = stdin_task(f"{digits}\n", "9" * digits)
    assert grade(task, fenced("print(10 ** int(input()) - 1)"), tmp_path)[0] == reward


# Numba formats a source location, and so calls os.getcwd, when an index is not a compile-time constant.
NUMBA_SUM = """import numpy as np
import numba

@numba.njit
def total(values):
    result = 0
    for i in range(len(values)):
        result += values[i]
    return result

print(total(np.array(input().split(), dtype=np.int64)))"""


@pytest.mark.timeout(120)
def test_numba_programs_run_under_the_scorers_guard(tmp_path):
    reward, failure = grade(stdin_task("1 2 39\n", "42"), fenced(NUMBA_SUM), tmp_path, per_test_timeout=30)
    assert (reward, failure) == (1.0, None)


class _ReferencesGlobal:
    def __reduce__(self):
        return (print, ("payload executed",))


def test_private_tests_that_reference_a_global_are_rejected_without_running(capsys):
    result = converted(source_row(encoded_private_tests(_ReferencesGlobal())))
    assert isinstance(result, ImportRejection)
    assert "payload executed" not in capsys.readouterr().out
