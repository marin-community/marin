# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair and exclude the Goedel-Prover-V3 tasks whose frozen Lean references do not compile.

The importer froze each task's ``Main.lean`` contract from the first pre-edit
``Main.lean`` read in its trajectory. Sixteen of the 964 released tasks froze a
reference that fails Lean compilation before any candidate is graded
(https://github.com/marin-community/marin/issues/13487): the upstream read
outputs lost or truncated the file's header, so the frozen prefix declares no
imports, references declarations that were never captured, or — for nine
``iter1``/``iter2`` tasks — carries lexer-level corruption in the statement
itself. This module records the repair and exclusion registry validated in the
grader's pinned image (Lean 4.34.1 + Mathlib v4.34.1):

- nine tasks are excluded: no faithful re-extraction, import repair or
  context-only repair compiles their unchanged statement;
- ``goedel-iter2-1733``, ``-4499`` and ``-628`` keep the full re-extracted
  fragment with ``import Mathlib`` prepended (``FULL_FRAGMENT``);
- ``goedel-iter2-1797``, ``-2764``, ``-3733`` and ``-810`` keep the release
  fragment's own ``open``/``set_option``/``variable`` context lines with the
  broken declaration bodies dropped (``CONTEXT_ONLY``); the trailing
  ``... in`` run that scoped the target statement is preserved.
"""

import re
from dataclasses import dataclass
from enum import StrEnum

GOEDEL_QC_RELEASE_REPO = "open-athena/goedel-prover-v3-train-iter12-qc-repair-20261215-v1"
GOEDEL_QC_RELEASE_REVISION = "393b8707ad0013de98f0d76df4c0f743edc6d395"
GOEDEL_QC_RELEASE_ROWS = 955
GOEDEL_QC_RELEASE_SHA256 = "ac43ad5c53718b7e62b75665beccc69f277f64bef34db6bf6deacbe4e923f2db"
GOEDEL_QC_CONTRACTS_URI = (
    "s3://marin-us-east-02a/marin/users/benfeuer/qc-goedel-launch27-20261215-v1/qualify-v1/repaired-contracts.json"
)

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


class ActionKind(StrEnum):
    """What the QC pass did to one released task."""

    REPAIRED = "repaired"
    EXCLUDED = "excluded"
    UNCHANGED = "unchanged"


@dataclass(frozen=True)
class TaskAction:
    """The per-task receipt row of the QC pass."""

    task_id: str
    kind: ActionKind
    reason: str | None = None
    rung: str | None = None
    old_task_sha256: str | None = None
    new_task_sha256: str | None = None
    dropped_lines: tuple[str, ...] = ()

    def receipt(self) -> dict:
        """The manifest's JSON row for this task."""
        payload: dict[str, object] = {"action": self.kind.value}
        if self.reason is not None:
            payload["reason"] = self.reason
        if self.rung is not None:
            payload["rung"] = self.rung
        if self.old_task_sha256 is not None:
            payload["old_task_sha256"] = self.old_task_sha256
        if self.new_task_sha256 is not None:
            payload["new_task_sha256"] = self.new_task_sha256
        if self.dropped_lines:
            payload["dropped_lines"] = list(self.dropped_lines)
        return payload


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
