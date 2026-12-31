# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compile frozen Lean references exactly as the grader's first step does, and classify each outcome.

``lean_grade.compile_reference`` compiles ``prefix``, the frozen statement proved by
``sorry`` and a ``run_cmd`` check, as root, before it reads the reply. A reference
that does not compile raises ``GraderFailure``, which the pipeline records as an
infrastructure error: the task is never graded, whatever the teacher wrote. This
module reproduces that first step alone, so a failing reference is attributable to
the frozen source rather than to a reply.
"""

import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum

from experiments.post_training.task_curation.datasets.lean.check_statements import compile_source
from experiments.post_training.task_curation.datasets.lean.lean_grade import Contract, GraderFailure, reference_source

LEAN_ERROR_LINE = re.compile(r"^Task\.lean:(\d+):(\d+): error: (.*)$", re.MULTILINE)
"""The first diagnostic Lean writes for the compiled file, with its own message."""
IDENTIFIER = re.compile(r"unknown (?:identifier|constant) '([^']+)'")
"""The name Lean could not resolve: the shape of a missing import or a statement outside its scope."""


class Outcome(StrEnum):
    """How compiling one frozen reference ended."""

    VALID = "valid"
    """The reference compiled: the statement type-checks and the check accepts the target."""
    REJECTED_CONTRACT = "rejected_contract"
    """The grader itself refuses the frozen contract before compiling anything."""
    TIMEOUT = "timeout"
    """The compile met the grader's own reference allowance."""
    UNKNOWN_IDENTIFIER = "unknown_identifier"
    """Lean could not resolve a name: a missing or wrong import, or a name the statement never declares."""
    SYNTAX = "syntax"
    """Lean could not parse the frozen text."""
    TYPE_MISMATCH = "type_mismatch"
    """The statement elaborates to a different type than it claims, or a coercion or instance is missing."""
    CHECK_FAILED = "check_failed"
    """The reference's own ``run_cmd`` check refused it: the target is not a theorem, or an axiom or
    ``sorry`` leaked into it."""
    COMPILE_FAILED = "compile_failed"
    """A Lean error of any other kind."""


SYNTAX_MESSAGES = (
    "unexpected token",
    "unexpected syntax",
    "invalid syntax",
    "unexpected end",
    "expected ','",
    "expected ':'",
    "expected ident",
)
TYPE_MESSAGES = (
    "type mismatch",
    "application type mismatch",
    "failed to synthesize",
    "function expected",
    "failed to infer type",
    "unknown motive",
)
CHECK_MESSAGES = (
    "the reference declares",
    "is not a theorem",
    "uses sorry",
    "may be sorry",
    "unknown constant '_root_.Lean",
)


@dataclass(frozen=True)
class ReferenceResult:
    """One frozen reference's compile outcome."""

    key: str
    target: str
    """The fully qualified theorem the frozen contract names."""
    outcome: Outcome
    seconds: float
    detail: str
    """The first diagnostic, verbatim and bounded, or the grader's own refusal."""
    identifier: str | None = None
    """The unresolved name, when the outcome is ``UNKNOWN_IDENTIFIER``."""
    line: str | None = None
    """The frozen line the diagnostic points into, stripped."""


def classify(output: str) -> tuple[Outcome, str, str | None]:
    """The outcome of a failed compile of ``Task.lean``, its first diagnostic and any unresolved name.

    Only the first error is classified: Lean reports the consequences of one
    unresolved name as further errors, and the first is the cause.
    """
    match = LEAN_ERROR_LINE.search(output)
    if match is None:
        return Outcome.COMPILE_FAILED, output.strip()[-2000:], None
    message = match[3].strip()
    if (name := IDENTIFIER.search(message)) is not None:
        return Outcome.UNKNOWN_IDENTIFIER, message, name[1]
    if any(phrase in message for phrase in CHECK_MESSAGES):
        return Outcome.CHECK_FAILED, message, None
    if any(phrase in message for phrase in TYPE_MESSAGES):
        return Outcome.TYPE_MISMATCH, message, None
    if any(phrase in message for phrase in SYNTAX_MESSAGES):
        return Outcome.SYNTAX, message, None
    return Outcome.COMPILE_FAILED, message, None


def diagnosed_line(source: str, message_line: int) -> str:
    """The line of the compiled file a diagnostic at ``message_line`` points into, stripped."""
    lines = source.splitlines()
    return lines[message_line - 1].strip() if 0 < message_line <= len(lines) else ""


def compile_reference(key: str, contract: dict, lean: str, lean_path: str) -> ReferenceResult:
    """One frozen reference's result: the grader's own contract checks, then its reference compile."""
    try:
        frozen = Contract.from_config(contract)
    except GraderFailure as failure:
        return ReferenceResult(key, contract.get("target", ""), Outcome.REJECTED_CONTRACT, 0.0, str(failure))
    source = reference_source(frozen)
    result, seconds = compile_source(source, lean, lean_path, "reference")
    if result is None:
        return ReferenceResult(key, frozen.target, Outcome.TIMEOUT, seconds, "no compile within the reference allowance")
    if result.returncode == 0:
        return ReferenceResult(key, frozen.target, Outcome.VALID, seconds, "")
    output = result.stdout + result.stderr
    outcome, detail, identifier = classify(output)
    line = ""
    if (match := LEAN_ERROR_LINE.search(output)) is not None:
        line = diagnosed_line(source, int(match[1]))
    return ReferenceResult(key, frozen.target, outcome, seconds, detail, identifier, line)


def compile_references(contracts: dict[str, dict], lean: str, lean_path: str, jobs: int) -> list[ReferenceResult]:
    """Every contract's result, ``jobs`` compiles at a time, in the order given."""
    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(lambda item: compile_reference(item[0], item[1], lean, lean_path), contracts.items()))


def summarize(results: Sequence[ReferenceResult], sources: dict[str, str]) -> dict[str, dict[str, int]]:
    """The number of references in each outcome, by pool source."""
    summary: dict[str, dict[str, int]] = {}
    for result in results:
        counts = summary.setdefault(sources[result.key], {})
        counts[result.outcome] = counts.get(result.outcome, 0) + 1
    return summary
