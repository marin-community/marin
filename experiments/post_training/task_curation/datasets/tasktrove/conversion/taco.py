# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TACO stdin/stdout problems with oracle solutions.

Every task ships one file the template varies: ``solution/solution.py``, run against
``tests/inputs/input_<n>.txt`` / ``tests/outputs/output_<n>.txt`` pairs by the old grader
(``python3 /app/solution.py < input_n.txt``, output compared after squashing whitespace). That
maps directly onto ``stdio``, token comparison matching the old grader's whitespace squash, except
for the rare prompt that promises a numeric tolerance instead of an exact match.

A meaningful slice of TACO (LeetCode- and Codewars-derived problems) is written as a bare function
definition — ``class Solution: def foo(self, ...)`` or a top-level ``def foo(...)`` with no driver
that reads stdin or prints a result. The old grader ran those against stdin fixtures anyway, so
their stdout was always empty; they cannot be graded by ``stdio`` and are rejected rather than
converted.

The token compare accepts one stored output per case, so the converter also rejects prompts that
allow several outputs, prompt examples the grader would fail, and tasks with too few hidden cases
(``stdio_answer_checks``).
"""

import re
import warnings

from verifyit.spec import Compare, StdioSpec

from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import (
    DOCKERFILE,
    INSTRUCTION,
    SOLVE_SH,
    TaskFiles,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.result import (
    ConvertedTask,
    ConvertStatus,
    Rejected,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.stdio_answer_checks import (
    answer_check_rejection,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.stdio_cases import (
    SOLUTION_COMMAND,
    case_files,
    cases_from_dirs,
    comparison_from_instruction,
    hidden_case_rejection,
)

SOLUTION_PY = "solution/solution.py"
_SOLVE_SCRIPT = "#!/bin/bash\nset -e\ncp /solution/solution.py /app/solution.py\n"

_STDIN_READ_RE = re.compile(r"\b(input\s*\(|sys\.stdin|raw_input\s*\(|fileinput\.|open\(0\))")
# Taco also gives decimal limits without the terms "absolute" or "relative".
_ERROR_LIMIT = re.compile(
    r"\b(?:precision error of (?:up to )?|error margin of |error less than )(0\.\d+)\b(?!\s*%)", re.I
)


def _taco_comparison(instruction: str) -> tuple[Compare, float]:
    limit = _ERROR_LIMIT.search(instruction)
    if limit is not None:
        return Compare.FLOAT, float(limit[1])
    return comparison_from_instruction(instruction, Compare.TOKENS)


def _oracle_solution_files(solution: str) -> dict[str, bytes]:
    """``solve.sh`` copies the oracle into place at the path ``SOLUTION_COMMAND`` runs."""
    return {SOLVE_SH: _SOLVE_SCRIPT.encode(), SOLUTION_PY: solution.encode()}


def _syntax_error(solution: str) -> str | None:
    """Why the oracle cannot run as a script: about 1% of TACO oracles are function bodies pasted at
    module level (``return`` or ``nonlocal`` outside a function), which fail every hidden case."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            compile(solution, SOLUTION_PY, "exec")
        except SyntaxError as error:
            return error.msg
    return None


def convert_taco(task: TaskFiles) -> ConvertedTask | Rejected:
    solution = task.get_text(SOLUTION_PY)
    if not solution or not solution.strip():
        return Rejected(ConvertStatus.NULL_GRADER, f"{SOLUTION_PY} missing or empty")
    if not _STDIN_READ_RE.search(solution):
        return Rejected(
            ConvertStatus.UNSUPPORTED_VARIANT, "oracle solution never reads stdin: function-call style problem"
        )
    syntax_error = _syntax_error(solution)
    if syntax_error is not None:
        return Rejected(ConvertStatus.UNSUPPORTED_VARIANT, f"oracle solution does not compile: {syntax_error}")
    try:
        cases = cases_from_dirs(task)
    except ValueError as error:
        return Rejected(ConvertStatus.NULL_GRADER, str(error))
    instruction = task.text(INSTRUCTION)
    rejection = hidden_case_rejection(cases, instruction)
    if rejection is not None:
        return rejection
    compare, float_tolerance = _taco_comparison(instruction)
    spec = StdioSpec(command=SOLUTION_COMMAND, compare=compare, float_tolerance=float_tolerance)
    rejection = answer_check_rejection(instruction, cases, spec)
    if rejection is not None:
        return rejection
    return ConvertedTask(
        instruction=instruction,
        spec=spec,
        dockerfile=task.text(DOCKERFILE),
        tags=("code", "competitive-programming", "stdio", "taco"),
        language="python",
        data_files=case_files(cases),
        solution_files=_oracle_solution_files(solution),
    )
