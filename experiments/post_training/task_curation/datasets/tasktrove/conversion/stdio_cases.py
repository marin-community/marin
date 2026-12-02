# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Case files and explicit numeric tolerance clauses for ``stdio`` converters."""

import re

from verifyit.modes.extract import collapse_whitespace
from verifyit.spec import Compare

from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import TaskFiles
from experiments.post_training.task_curation.datasets.tasktrove.conversion.result import ConvertStatus, Rejected

SOLUTION_COMMAND = "python3 /app/solution.py"
"""How every stdio converter runs the agent's program, once per case."""
CASES_DIR = "tests/cases"

_FLOAT_ERROR_CLAUSE_RE = re.compile(
    r"(?:absolute|relative).{0,80}error|error.{0,80}(?:absolute|relative)", re.IGNORECASE
)
_SCIENTIFIC_TOLERANCE_RE = re.compile(r"\b\d+(?:\.\d+)?[eE]-\d+\b")
_TEN_POWER_TOLERANCE_RE = re.compile(r"\b10\s*(?:\^|\*\*)?\s*\{?\s*[-\N{MINUS SIGN}]\s*(\d+)\s*\}?")
_DECIMAL_TOLERANCE_RE = re.compile(r"\b0\.\d+\b")

# An output clause that promises any of several correct outputs: exact line comparison
# grades such a task against one canonical answer and fails every other valid one.
_ANY_ANSWER_RE = re.compile(
    r"\b(?:print|output|outputs|write|return|restore|find|give|list|report)\s+(?:out\s+)?any\b"
    r"(?!\s+(?:number|extra|empty))",
    re.IGNORECASE,
)
_ANY_ORDER_RE = re.compile(r"\b(?:print|output|write|return|give|list|report)[^.]{0,80}\bin any order\b", re.IGNORECASE)
_ANYONE_RE = re.compile(r"\banyone will do\b", re.IGNORECASE)


def float_tolerance_from_instruction(instruction: str) -> float | None:
    """Read a numeric tolerance only from a line that explicitly describes float error."""
    for line in instruction.splitlines():
        if _FLOAT_ERROR_CLAUSE_RE.search(line) is None:
            continue
        scientific = _SCIENTIFIC_TOLERANCE_RE.search(line)
        if scientific is not None:
            return float(scientific.group())
        power = _TEN_POWER_TOLERANCE_RE.search(line)
        if power is not None:
            return 10 ** -int(power.group(1))
        decimal = _DECIMAL_TOLERANCE_RE.search(line)
        if decimal is not None:
            return float(decimal.group())
    return None


def comparison_from_instruction(instruction: str, default: Compare) -> tuple[Compare, float]:
    """Return the declared stdio comparison mode and its numeric tolerance."""
    tolerance = float_tolerance_from_instruction(instruction)
    if tolerance is None:
        return default, 1e-6
    return Compare.FLOAT, tolerance


def case_files(inputs: list[str], outputs: list[str]) -> dict[str, bytes]:
    """Case files from parallel input and output lists, numbered from 0."""
    if len(inputs) != len(outputs):
        raise ValueError(f"{len(inputs)} inputs but {len(outputs)} outputs")
    files: dict[str, bytes] = {}
    for index, (stdin, stdout) in enumerate(zip(inputs, outputs, strict=True)):
        files[f"{CASES_DIR}/input_{index}.txt"] = stdin.encode()
        files[f"{CASES_DIR}/output_{index}.txt"] = stdout.encode()
    return files


def case_files_from_dirs(task: TaskFiles) -> dict[str, bytes]:
    """Case files from a template that ships ``inputs/input_<n>.txt`` and ``outputs/output_<n>.txt``."""
    files: dict[str, bytes] = {}
    for path, data in task.under("tests/inputs/").items():
        name = path.rsplit("/", 1)[-1]
        if not (name.startswith("input_") and name.endswith(".txt")):
            continue
        number = name[len("input_") : -len(".txt")]
        expected = task.files.get(f"tests/outputs/output_{number}.txt")
        if expected is None:
            raise ValueError(f"no expected output for case {number}")
        files[f"{CASES_DIR}/input_{number}.txt"] = data
        files[f"{CASES_DIR}/output_{number}.txt"] = expected
    return files


def hidden_case_rejection(files: dict[str, bytes], instruction: str) -> Rejected | None:
    """Reject a case set that cannot grade: none at all, or every input already printed in the prompt.

    A task whose only hidden inputs are the samples in the problem statement is solved by printing
    the sample outputs. Case count alone is not the signal: in codeforces most one-case tasks hold
    an input the prompt never shows, while in TACO and code-contests they are almost all samples.
    """
    inputs = [data.decode(errors="replace") for path, data in files.items() if path.startswith(CASES_DIR + "/input_")]
    if not inputs:
        return Rejected(ConvertStatus.NULL_GRADER, "no stdio cases")
    prompt = collapse_whitespace(instruction)
    if all(collapse_whitespace(stdin) in prompt for stdin in inputs):
        return Rejected(ConvertStatus.GOLD_IN_INSTRUCTION, f"all {len(inputs)} hidden inputs are samples in the prompt")
    return None


def multi_answer_rejection(instruction: str) -> Rejected | None:
    """Reject a problem that promises any of several correct outputs.

    Exact line comparison grades one canonical answer, so a task whose statement allows
    printing any valid one fails every response except the judge's own sample. Rejecting
    keeps the reward contract honest where no special judge exists. Wired into the
    competitive-coding converter, whose audit measured the pattern on 13% of its rows
    (#12727); taco and code-contests keep their own converters untouched until their
    audits show the same defect.
    """
    if not (_ANY_ANSWER_RE.search(instruction) or _ANY_ORDER_RE.search(instruction) or _ANYONE_RE.search(instruction)):
        return None
    return Rejected(
        ConvertStatus.MULTIPLE_VALID_OUTPUTS,
        "the problem statement allows printing any of several correct outputs",
    )
