# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a LiveCodeBench reply as the official harness does: 1 when the extracted program passes every test.

``extract_code`` is LiveCodeBench's chat-model extraction (``lcb_runner/utils/extraction_utils.py``):
the program between the last two lines that contain a code fence. The vendored scorer runs it against
``tests.json.zlib`` with the official per-test alarm and the process deadline from ``config.json``: the
official ``(per_test_timeout + 1) * tests + 5`` seconds, capped below the run's grading timeout, instead
of the scorer's 300-second training cap.

The scorer spawns a child that runs the program, and the child imports this script again before it
applies the scorer's guard. The module-level settings below therefore reach the program. They live here
because RL training tasks ship the same scorer.

A failing reply prints a JSON line with a ``failure`` object before the reward. Grading stops at the
first failing test, as the official harness does, so the object describes that test alone.
The scorer's child shares this script's stdout, so stdout points at stderr while it runs and carries
only the failure and the reward.
"""

import importlib.util
import json
import os
import sys
import zlib
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import livecodebench

TESTS = Path(__file__).parent
INT_MAX_STR_DIGITS = 50_000
"""The official harness's limit (``lcb_runner/evaluation/compute_code_generation_metrics.py``)."""
sys.set_int_max_str_digits(INT_MAX_STR_DIGITS)

_scorer_guard = livecodebench.reliability_guard
_scorer_program_method = livecodebench._program_method


def _guard_keeping_getcwd(maximum_memory_bytes: int | None = None) -> None:
    """Apply the scorer's guard but keep ``os.getcwd``, which Numba calls while it compiles a function."""
    getcwd = os.getcwd
    _scorer_guard(maximum_memory_bytes)
    os.getcwd = getcwd


def _program_method_with_error_type(code: str, fn_name: str | None, timeout: int):
    """Load the program, naming the exception type in any error; the scorer reports only its message."""
    try:
        return _scorer_program_method(code, fn_name, timeout)
    except Exception as error:
        raise RuntimeError(repr(error)) from error


livecodebench.reliability_guard = _guard_keeping_getcwd
livecodebench._program_method = _program_method_with_error_type


class FailureReason(StrEnum):
    NO_CODE = "no_code"
    """The reply has no fenced program."""
    LOAD_ERROR = "load_error"
    """The program did not compile, import its modules or define the tested function."""
    TIME_LIMIT = "time_limit"
    """Loading or one test outlasted the per-test alarm."""
    RUNTIME_ERROR = "runtime_error"
    WRONG_ANSWER = "wrong_answer"
    PROCESS_TIMEOUT = "process_timeout"
    """All tests together outlasted the process deadline."""
    PROCESS_EXIT = "process_exit"
    """The process running the program died, for example on a memory fault."""


SCORER_REASONS = {
    -2: FailureReason.WRONG_ANSWER,
    -3: FailureReason.TIME_LIMIT,
    -4: FailureReason.RUNTIME_ERROR,
}
SETUP_ERROR_PREFIX = "Error during testing: "


@dataclass(frozen=True)
class Failure:
    reason: FailureReason
    test: int | None = None
    """Index of the failing test; ``None`` when the failure belongs to no single test."""
    error: str | None = None
    """The exception's ``repr``, the scorer's message or the process exit code, truncated."""


def extract_code(model_output: str) -> str:
    lines = model_output.split("\n")
    fences = [index for index, line in enumerate(lines) if "```" in line]
    if len(fences) < 2:
        return ""
    return "\n".join(lines[fences[-2] + 1 : fences[-1]])


def first_failure(answer: str, cases: list[dict], per_test_timeout: int, deadline: float) -> Failure | None:
    """Why the reply's program fails, or ``None`` when it passes every test."""
    code = extract_code(answer)
    if not code.strip():
        return Failure(FailureReason.NO_CODE)
    limits = livecodebench.VerifierLimits(
        max_memory_bytes=livecodebench.DEFAULT_LIMITS.max_memory_bytes, total_timeout_seconds=deadline
    )
    results, metadata = livecodebench.lcb_execution_result(
        cases,
        code,
        timeout=per_test_timeout,
        execution_mode=livecodebench.TestExecutionMode.stop_on_failure,
        limits=limits,
    )
    if all(result is True for result in results):
        return None
    if "execution_error" in metadata:
        if metadata["execution_error"] == "process_timeout":
            return Failure(FailureReason.PROCESS_TIMEOUT)
        return Failure(FailureReason.PROCESS_EXIT, error=f"exit code {metadata['exit_code']}")
    message = metadata["error_message"]
    if message.startswith(SETUP_ERROR_PREFIX):
        error = livecodebench.truncatefn(message.removeprefix(SETUP_ERROR_PREFIX))
        timed_out = error == repr(livecodebench.TimeoutException())
        return Failure(FailureReason.TIME_LIMIT if timed_out else FailureReason.LOAD_ERROR, error=error)
    error = livecodebench.truncatefn(metadata["error"]) if "error" in metadata else None
    return Failure(SCORER_REASONS[metadata["error_code"]], test=len(results) - 1, error=error)


def main() -> None:
    # Programs may import Numba, so an environment without it cannot score a reply.
    if importlib.util.find_spec("numba") is None:
        raise ModuleNotFoundError("The grader environment has no numba")
    config = json.loads((TESTS / "config.json").read_text())
    cases = json.loads(zlib.decompress((TESTS / "tests.json.zlib").read_bytes()))
    answer = Path(config["answer_path"]).read_text()
    stdout = os.dup(1)
    os.dup2(2, 1)
    failure = first_failure(answer, cases, config["per_test_timeout"], config["deadline"])
    sys.stdout.flush()
    os.dup2(stdout, 1)
    if failure is not None:
        print(json.dumps({"failure": asdict(failure)}))
    print(1.0 if failure is None else 0.0)


if __name__ == "__main__":
    main()
