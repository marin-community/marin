# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair and exclude Goedel-Prover-V3 rows whose frozen Lean references do not compile.

The importer freezes each task's ``Main.lean`` contract from the first pre-edit
``Main.lean`` read in its trajectory. Sixteen rows from the ``iter1``/``iter2``
cohort froze a reference that fails Lean compilation before any candidate is graded
because the upstream read output lost or truncated the file's header. A compilation
census in the pinned Lean 4.34.1 + Mathlib v4.34.1 image classified all sixteen:

- nine rows are excluded: eight are mid-file fragments whose unchanged statements do
  not compile under any repair rung, and ``goedel-iter1-1930`` carries lexer-level
  corruption in the statement itself;
- ``goedel-iter2-1733``, ``-4499`` and ``-628`` keep the full re-extracted fragment
  with ``import Mathlib`` prepended (``FULL_FRAGMENT``);
- ``goedel-iter2-1797``, ``-2764``, ``-3733`` and ``-810`` keep the fragment's own
  ``open``/``set_option``/``variable`` context lines with broken declaration bodies
  dropped (``CONTEXT_ONLY``), preserving the trailing ``... in`` run.
"""

import re

from taskcompendium.pipeline.models import RawRow

FULL_FRAGMENT = "full_fragment"
CONTEXT_ONLY = "context_only"

REPAIRS: dict[str, str] = {
    "goedel-iter2-1733": FULL_FRAGMENT,
    "goedel-iter2-4499": FULL_FRAGMENT,
    "goedel-iter2-628": FULL_FRAGMENT,
    "goedel-iter2-1797": CONTEXT_ONLY,
    "goedel-iter2-2764": CONTEXT_ONLY,
    "goedel-iter2-3733": CONTEXT_ONLY,
    "goedel-iter2-810": CONTEXT_ONLY,
}

EXCLUSIONS: dict[str, str] = {
    "goedel-iter1-35": "mid-file fragment; no ladder rung compiles the unchanged statement",
    "goedel-iter1-84": "mid-file fragment; no ladder rung compiles the unchanged statement",
    "goedel-iter1-125": "mid-file fragment; no ladder rung compiles the unchanged statement",
    "goedel-iter1-312": "mid-file fragment; no ladder rung compiles the unchanged statement",
    "goedel-iter1-329": "mid-file fragment; no ladder rung compiles the unchanged statement",
    "goedel-iter1-349": "mid-file fragment; no ladder rung compiles the unchanged statement",
    "goedel-iter1-864": "mid-file fragment; no ladder rung compiles the unchanged statement",
    "goedel-iter1-1930": "header lost and the upstream read outputs carry lexer-level corruption; no rung compiles",
    "goedel-iter2-1633": "mid-file fragment; no ladder rung compiles the unchanged statement",
}

CONTEXT_LINE = re.compile(r"^[ \t]*(?:open\b|set_option\b|variable\b|universe\b|/-)")
IN_TERMINATED = re.compile(r"\bin\s*$")
ITERATION_IN_TEXT = re.compile(r"\b(iter[12])\b")
LOCATOR_INDEX = re.compile(r"(?:^|:)(\d+)$")


def source_row_index(row: RawRow) -> str | None:
    """The row's index in its source file: a bare number or the ``<file>:<index>`` pipeline locator."""
    match = LOCATOR_INDEX.search(row.source.row)
    return match.group(1) if match else None


def legacy_row_id(row: RawRow) -> str | None:
    """Resolve the ``goedel-iter{1,2}-<row>`` registry key from ``row.id`` or source metadata."""
    if row.id in EXCLUSIONS or row.id in REPAIRS:
        return row.id
    iteration: str | None = None
    for candidate in (row.source.dataset, row.id, str(row.data.get("run") or "")):
        match = ITERATION_IN_TEXT.search(candidate)
        if match is not None:
            iteration = match.group(1)
            break
    row_index = source_row_index(row)
    if iteration is None or row_index is None:
        return None
    return f"goedel-{iteration}-{row_index}"


def context_lines(prefix: str) -> list[str]:
    """The prefix's self-contained context lines, with the trailing ``... in`` run kept last."""
    context = [line for line in prefix.splitlines() if CONTEXT_LINE.match(line)]
    trailing: list[str] = []
    for line in reversed(context):
        if IN_TERMINATED.search(line):
            trailing.append(line)
        else:
            break
    return [line for line in context if line not in trailing] + list(reversed(trailing))


def repair_prefix(prefix: str, rung: str) -> str:
    """Apply the recorded ladder repair to a headerless ``prefix``."""
    if rung == FULL_FRAGMENT:
        return f"import Mathlib\n\n{prefix.strip()}".strip()
    if rung == CONTEXT_ONLY:
        kept = "\n".join(context_lines(prefix))
        return f"import Mathlib\n\n{kept}".strip() if kept else "import Mathlib"
    raise ValueError(f"Unknown Goedel QC repair rung: {rung!r}")
