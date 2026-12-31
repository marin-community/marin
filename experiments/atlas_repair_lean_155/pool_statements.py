# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compile the statement file each ``#155`` Lean pool row freezes, and classify the result.

A pool row grades one frozen file: the statement the source states, with its proof
left as ``sorry``. Rows of the workspace cohort ship that file in their environment's
setup, and rows of the legacy cohort state it in their prompt. Either way the file is
what the sandbox compiles, so a statement that does not compile under the pinned
toolchain cannot be graded, and its diagnostic names the missing identifier.
"""

import re
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from experiments.atlas_repair_lean_155.compile_references import (
    Outcome,
    ReferenceResult,
    classify,
    diagnosed_line,
)
from experiments.post_training.task_curation.datasets.lean.check_statements import compile_source

POSITION = re.compile(r"Main\.lean:(\d+):\d+: error")


def compile_statement(key: str, source: str, lean: str, lean_path: str) -> ReferenceResult:
    """One statement file's outcome, compiled under the grader's own reference allowance."""
    result, seconds = compile_source(source, lean, lean_path, "reference")
    if result is None:
        return ReferenceResult(key, "", Outcome.TIMEOUT, seconds, "no compile within the reference allowance")
    if result.returncode == 0:
        return ReferenceResult(key, "", Outcome.VALID, seconds, "")
    output = result.stdout + result.stderr
    outcome, detail, identifier = classify(output)
    line = diagnosed_line(source, int(match[1])) if (match := POSITION.search(output)) is not None else ""
    return ReferenceResult(key, "", outcome, seconds, detail, identifier, line)


def compile_statements(statements: dict[str, str], lean: str, lean_path: str, jobs: int) -> list[ReferenceResult]:
    """Every statement's result, ``jobs`` compiles at a time, in key order."""
    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(lambda item: compile_statement(item[0], item[1], lean, lean_path), statements.items()))


def summarize(results: Sequence[ReferenceResult], sources: dict[str, str]) -> dict[str, dict[str, int]]:
    """The number of statements in each outcome, by pool source."""
    summary: dict[str, dict[str, int]] = {}
    for result in results:
        counts = summary.setdefault(sources[result.key], {})
        counts[result.outcome] = counts.get(result.outcome, 0) + 1
    return summary


def identifiers(results: Sequence[ReferenceResult]) -> dict[str, int]:
    """How often each unresolved name appears across the statements that do not compile."""
    return dict(Counter(result.identifier for result in results if result.identifier).most_common())
