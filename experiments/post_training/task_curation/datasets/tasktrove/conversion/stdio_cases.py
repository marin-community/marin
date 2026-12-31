# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Case files and explicit numeric tolerance clauses for ``stdio`` converters."""

import re
from dataclasses import dataclass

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
_NEGATED_OUTPUT_VERB_RE = re.compile(
    r"\b(?:not|never|cannot|can't|don't|doesn't|didn't|won't|wouldn't|shouldn't|couldn't)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)
"""A negation that governs the output verb itself: "do not print any", "cannot find any"."""
_CLAUSE_START_RE = re.compile(r"[.?!;:\n]|\s[-\N{EM DASH}]|,")
"""Clause boundaries: a negation before one of these governs its own predicate, not the verb."""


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


@dataclass(frozen=True)
class StdioCase:
    """One pair of grader files with the source case identifier."""

    number: str
    input: bytes
    output: bytes


def cases_from_lists(inputs: list[str], outputs: list[str]) -> list[StdioCase]:
    """Pair the input and output lists in source order."""
    return [
        StdioCase(str(index), stdin.encode(), stdout.encode())
        for index, (stdin, stdout) in enumerate(zip(inputs, outputs, strict=True))
    ]


def cases_from_dirs(task: TaskFiles) -> list[StdioCase]:
    """Pair each input with its expected output in the archive."""
    cases = {}
    for path, data in task.under("tests/inputs/").items():
        name = path.rsplit("/", 1)[-1]
        if not (name.startswith("input_") and name.endswith(".txt")):
            continue
        number = name[len("input_") : -len(".txt")]
        expected = task.files.get(f"tests/outputs/output_{number}.txt")
        if expected is None:
            raise ValueError(f"no expected output for case {number}")
        cases[number] = StdioCase(number, data, expected)
    return list(cases.values())


def case_files(cases: list[StdioCase]) -> dict[str, bytes]:
    """Build the file layout that VerifyIt reads."""
    files = {}
    for case in cases:
        files[f"{CASES_DIR}/input_{case.number}.txt"] = case.input
        files[f"{CASES_DIR}/output_{case.number}.txt"] = case.output
    return files


def hidden_case_rejection(cases: list[StdioCase], instruction: str) -> Rejected | None:
    """Reject a case set that cannot grade: none at all, or every input already printed in the prompt.

    A task whose only hidden inputs are the samples in the problem statement is solved by printing
    the sample outputs. Case count alone is not the signal: in codeforces most one-case tasks hold
    an input the prompt never shows, while in TACO and code-contests they are almost all samples.
    """
    if not cases:
        return Rejected(ConvertStatus.NULL_GRADER, "no stdio cases")
    prompt = collapse_whitespace(instruction)
    if all(collapse_whitespace(case.input.decode(errors="replace")) in prompt for case in cases):
        return Rejected(ConvertStatus.GOLD_IN_INSTRUCTION, f"all {len(cases)} hidden inputs are samples in the prompt")
    return None


def _promises_any_answer(instruction: str) -> bool:
    """Whether an output clause promises any of several correct outputs.

    "If you cannot find any arrangement, print -1" and "do not print any spaces" name an
    absence, not a choice among answers, so a negation that governs the output verb is
    prose about the operation, not an output promise. "The answer is not unique, output
    any" is still a promise: its negation governs uniqueness, not the verb.
    """
    for match in _ANY_ANSWER_RE.finditer(instruction):
        clause = _CLAUSE_START_RE.split(instruction[: match.start()])[-1]
        if _NEGATED_OUTPUT_VERB_RE.search(clause) is None:
            return True
    return False


def multi_answer_rejection(instruction: str) -> Rejected | None:
    """Reject a problem that promises any of several correct outputs.

    Exact line comparison grades one canonical answer, so a task whose statement allows
    printing any valid one fails every response except the judge's own sample. Rejecting
    keeps the reward contract honest where no special judge exists.
    """
    if not (_promises_any_answer(instruction) or _ANY_ORDER_RE.search(instruction) or _ANYONE_RE.search(instruction)):
        return None
    return Rejected(
        ConvertStatus.MULTIPLE_VALID_OUTPUTS,
        "the problem statement allows printing any of several correct outputs",
    )
