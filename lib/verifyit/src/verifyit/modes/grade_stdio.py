# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode stdio: run the agent's program on ``input_<n>.txt`` and compare stdout to ``output_<n>.txt``.

The cases directory holds numbered pairs, either flat or split into ``inputs``/``outputs``
subdirectories. Every case must pass; the reward is all or nothing, as it is for the competitive
programming graders this mode replaces.

A ``PYTHON_CASES`` task instead reads one LiveCodeBench case document and grades the program in the
answer file, whose functional cases call a named function with decoded JSON arguments. The document
is removed before the program runs, so it cannot read the answers it is graded against.
"""

import json
import math
import re
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import NamedTuple

from verifyit.execution.command import Completed, run_command
from verifyit.file_ops.read import read_text
from verifyit.grade import GradingInfraError, InvalidTask, Reward, read_output, scored
from verifyit.modes.extract import last_line
from verifyit.modes.run import STDERR_TAIL, split_command, workdir
from verifyit.spec import DEFAULT_FLOAT_TOLERANCE, Compare, ProgramRunner, StdioSpec

INPUT_PATTERN = re.compile(r"^input_(.+)\.txt$")
JUDGE_ACCEPT = "1"


def grade(spec: StdioSpec, tests_dir: Path, workspace: Path) -> Reward:
    if spec.runner is ProgramRunner.PYTHON_CASES:
        return _grade_python_cases(spec, tests_dir, workspace)
    if spec.runner is not ProgramRunner.SHELL:
        raise InvalidTask(f"unknown stdio runner {spec.runner!r}")
    if not spec.command.strip():
        raise InvalidTask("a shell stdio task requires a command")
    if spec.output is not None:
        raise InvalidTask("a shell stdio task reads no answer file")
    _validate_comparison(spec)
    cases = _cases(tests_dir / spec.cases)
    if len(cases) < spec.min_cases:
        raise InvalidTask(f"stdio needs at least {spec.min_cases} cases, found {len(cases)}")
    if spec.compare == Compare.DECIMAL_LINES:
        for case in cases:
            _decimal_reference(read_text(case.expected, errors="replace"))
    directory = workdir(spec, workspace)
    argv = split_command(spec.command)
    judge = tests_dir / spec.special_judge if spec.special_judge else None
    if judge is not None and not judge.is_file():
        raise InvalidTask(f"special judge {spec.special_judge!r} is not in the tests directory")
    if spec.build:
        build = run_command(["bash", "-lc", spec.build], directory, spec.per_case_timeout * len(cases))
        if build.timed_out or build.returncode != 0:
            return scored(0.0, reason="build_failed", stderr=build.stderr[-STDERR_TAIL:], passed=0, total=len(cases))

    with tempfile.TemporaryDirectory(prefix="tasktrove-stdio-") as scratch:
        got_path = Path(scratch) / "got.txt"
        for index, (number, input_path, expected_path) in enumerate(cases):
            try:
                result = run_command(argv, directory, spec.per_case_timeout, read_text(input_path, errors="replace"))
            except (FileNotFoundError, NotADirectoryError, PermissionError) as error:
                return scored(0.0, reason="command_failed", error=str(error), passed=0, total=len(cases))
            if result.timed_out:
                return scored(0.0, reason="timeout", passed=index, total=len(cases), first_failure=number)
            if result.returncode != 0:
                return scored(
                    0.0,
                    reason="runtime_error",
                    returncode=result.returncode,
                    stderr=result.stderr[-STDERR_TAIL:],
                    passed=index,
                    total=len(cases),
                    first_failure=number,
                )
            expected = read_text(expected_path, errors="replace")
            if judge is None:
                accepted = grade_stdio_candidate(spec, result.stdout, expected).reward == 1.0
            else:
                got_path.write_text(result.stdout)
                accepted = _judge_accepts(judge, input_path, expected_path, got_path, spec.per_case_timeout)
            if not accepted:
                return scored(0.0, passed=index, total=len(cases), first_failure=number)
    return scored(1.0, passed=len(cases), total=len(cases))


def _grade_python_cases(spec: StdioSpec, tests_dir: Path, workspace: Path) -> Reward:
    """Run the answer's program over a LiveCodeBench case document."""
    cases, timeout = _python_cases(spec, tests_dir)
    hide_cases(tests_dir / spec.cases)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    code, reward = _livecodebench().compute_score(text, cases, timeout=timeout)
    if code is None:
        return scored(0.0, reason="missing_code")
    return scored(reward, reason="pass" if reward == 1.0 else "failed_tests", total=len(cases))


def _python_cases(spec: StdioSpec, tests_dir: Path) -> tuple[list[dict], int]:
    """The canonical cases the spec declares and its whole-second per-case timeout."""
    if spec.output is None:
        raise InvalidTask("python-case grading requires an answer file")
    if (
        spec.command
        or spec.build
        or spec.special_judge
        or spec.compare is not Compare.TOKENS
        or spec.float_tolerance != DEFAULT_FLOAT_TOLERANCE
    ):
        raise InvalidTask("python-case grading takes no command, build, special judge or shell comparison")
    per_case_timeout = spec.per_case_timeout
    if (
        isinstance(per_case_timeout, bool)
        or not isinstance(per_case_timeout, int | float)
        or not math.isfinite(per_case_timeout)
        or not float(per_case_timeout).is_integer()
        or per_case_timeout < 1
    ):
        raise InvalidTask("the python-case runner takes a whole number of seconds per case")
    cases_path = tests_dir / spec.cases
    if not cases_path.is_file():
        raise InvalidTask(f"case document not found: {cases_path}")
    try:
        source = json.loads(read_text(cases_path))
        cases = json.loads(_livecodebench().normalize_lcb_ground_truth(source))
    except (TypeError, ValueError) as error:
        # The evaluator reports a layout it cannot read as TypeError or ValueError, depending on the
        # field; both describe the task's document, not a failure of the grader.
        raise InvalidTask(f"case document is not a valid LiveCodeBench layout: {error}") from error
    if len(cases) < spec.min_cases:
        raise InvalidTask(f"python-case grading needs at least {spec.min_cases} cases, found {len(cases)}")
    return cases, int(per_case_timeout)


def hide_cases(path: Path) -> None:
    """Remove a hidden case document from disk so the program being graded cannot read it.

    A submitted program runs on the same filesystem as its grader, so a case document left under
    ``/tests`` is readable by it, and it could echo an accepted output without solving the task.
    A grader that cannot hide its cases refuses to grade rather than report a forged verdict.
    """
    try:
        path.unlink()
    except OSError:
        try:
            path.write_text("", encoding="utf-8")
        except OSError as error:
            raise GradingInfraError(f"cannot hide the hidden cases at {path}: {error}") from error


def _livecodebench():
    # The evaluator needs numpy and pandas, which the livecodebench extra provides; the shell runner
    # stays importable without them.
    from verifyit.modes import livecodebench  # noqa: PLC0415

    return livecodebench


class Case(NamedTuple):
    number: str
    stdin: Path
    expected: Path


def _cases(cases_dir: Path) -> list[Case]:
    """The cases under ``cases_dir``, in case-number order."""
    if not cases_dir.is_dir():
        raise InvalidTask(f"stdio cases directory {cases_dir} does not exist")
    pairs: list[Case] = []
    for input_path in cases_dir.rglob("input_*.txt"):
        match = INPUT_PATTERN.match(input_path.name)
        if match is None:
            continue
        number = match.group(1)
        expected = _expected(input_path, cases_dir, number)
        if expected is None:
            raise InvalidTask(f"stdio case {number} has no output_{number}.txt")
        pairs.append(Case(number, input_path, expected))
    pairs.sort(key=lambda case: (_sort_key(case.number), case.stdin))
    return pairs


def _expected(input_path: Path, cases_dir: Path, number: str) -> Path | None:
    name = f"output_{number}.txt"
    for candidate in (input_path.parent / name, cases_dir / "outputs" / name, cases_dir / name):
        if candidate.is_file():
            return candidate
    return None


def _sort_key(number: str) -> tuple[int, float, str]:
    if number.isdigit():
        return (0, int(number), "")
    return (1, 0.0, number)


def _validate_comparison(spec: StdioSpec) -> None:
    if not isinstance(spec.compare, Compare):
        raise InvalidTask("unknown stdout comparison policy")
    if spec.compare == Compare.FLOAT and (
        isinstance(spec.float_tolerance, bool)
        or not isinstance(spec.float_tolerance, int | float)
        or not math.isfinite(spec.float_tolerance)
        or spec.float_tolerance < 0
    ):
        raise InvalidTask("stdout float tolerance must be finite and nonnegative")


def grade_stdio_candidate(spec: StdioSpec, candidate: str, expected: str) -> Reward:
    """Compare captured stdout with a trusted expected output using the StdIO policy.

    Execution and special judges belong to the file grader; this API only compares text.
    """
    _validate_comparison(spec)
    if spec.special_judge is not None:
        raise InvalidTask("direct stdout grading cannot execute a special judge")
    if not isinstance(expected, str):
        raise InvalidTask("expected stdout must be text")
    reference = _decimal_reference(expected) if spec.compare == Compare.DECIMAL_LINES else None
    if not isinstance(candidate, str):
        return scored(0.0, reason="invalid_stdout")
    if spec.compare == Compare.DECIMAL_LINES:
        try:
            actual = _decimal_lines(candidate)
        except ValueError:
            return scored(0.0, reason="nonfinite_stdout")
        return scored(float(actual == reference))
    return scored(float(_matches(candidate, expected, spec)))


def _decimal_reference(expected: str) -> list[str | list[Decimal]]:
    try:
        return _decimal_lines(expected)
    except ValueError as error:
        raise InvalidTask("expected stdout contains nonfinite numbers") from error


def _decimal_lines(text: str) -> list[str | list[Decimal]]:
    lines: list[str | list[Decimal]] = []
    for line in text.strip().split("\n"):
        line = line.strip()
        try:
            numbers = [Decimal(token) for token in line.split()]
        except InvalidOperation:
            lines.append(line)
            continue
        if any(not number.is_finite() for number in numbers):
            raise ValueError("nonfinite decimal line")
        lines.append(numbers)
    return lines


def _matches(got: str, expected: str, spec: StdioSpec) -> bool:
    if spec.compare == Compare.EXACT:
        return _normalize_lines(got) == _normalize_lines(expected)
    got_tokens, expected_tokens = got.split(), expected.split()
    if spec.compare == Compare.TOKENS:
        return got_tokens == expected_tokens
    if len(got_tokens) != len(expected_tokens):
        return False
    return all(_float_equal(a, b, spec.float_tolerance) for a, b in zip(got_tokens, expected_tokens, strict=True))


def _normalize_lines(text: str) -> str:
    """Trailing whitespace on each line and blank lines at either end never change an answer."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    while lines and not lines[0]:
        lines.pop(0)
    return "\n".join(lines)


def _float_equal(got: str, expected: str, tolerance: float) -> bool:
    """Tokens match literally, or both are floats within absolute or relative ``tolerance``."""
    if got == expected:
        return True
    try:
        a, b = float(got), float(expected)
    except ValueError:
        return False
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return a == b
    difference = abs(a - b)
    return difference <= tolerance or difference <= tolerance * abs(b)


def _judge_accepts(judge: Path, input_path: Path, expected_path: Path, got_path: Path, timeout: float) -> bool:
    """The judge accepts iff its last non-empty stdout line is ``1``. A crashing judge rejects."""
    argv = ["python3", str(judge), str(input_path), str(expected_path), str(got_path)]
    result = run_command(argv, judge.parent, timeout)
    if result.timed_out or result.returncode != 0:
        return False
    return _verdict(result) == JUDGE_ACCEPT


def _verdict(result: Completed) -> str:
    return last_line(result.stdout) or ""
