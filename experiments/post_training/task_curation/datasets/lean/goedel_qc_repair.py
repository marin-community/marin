# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair and exclude the Goedel-Prover-V3 tasks whose frozen Lean references do not compile.

The importer froze each task's ``Main.lean`` contract from the first pre-edit
``Main.lean`` read in its trajectory. Sixteen of the 964 released tasks froze a
reference that fails Lean compilation before any candidate is graded
(https://github.com/marin-community/marin/issues/13487): the upstream read
outputs lost or truncated the file's header, so the frozen prefix declares no
imports, references declarations that were never captured, or — for nine
``iter1`` tasks — carries lexer-level corruption in the statement itself. This
module applies the repair ladder that a compilation census validated in the
grader's pinned image (Lean 4.34.1 + Mathlib v4.34.1):

- nine tasks are excluded: no faithful re-extraction, import repair or
  context-only repair compiles their unchanged statement;
- ``goedel-iter2-1733``, ``-4499`` and ``-628`` keep the full re-extracted
  fragment with ``import Mathlib`` prepended (``FULL_FRAGMENT``);
- ``goedel-iter2-1797``, ``-2764``, ``-3733`` and ``-810`` keep the release
  fragment's own ``open``/``set_option``/``variable`` context lines with the
  broken declaration bodies dropped (``CONTEXT_ONLY``); the trailing
  ``... in`` run that scoped the target statement is preserved.

The target statement is unchanged in every repair, the grader stays fail
closed, and every dropped line is in the published release manifest
(``open-athena/goedel-prover-v3-train-iter12-qc-repair-20261215-v1``).
"""

import base64
import hashlib
import json
import re
from dataclasses import dataclass
from enum import StrEnum

from taskcompendium.models import TaskResource, TaskSpec

GOEDEL_QC_RELEASE_REPO = "open-athena/goedel-prover-v3-train-iter12-qc-repair-20261215-v1"
GOEDEL_QC_RELEASE_REVISION = "393b8707ad0013de98f0d76df4c0f743edc6d395"
GOEDEL_QC_RELEASE_ROWS = 955
GOEDEL_QC_RELEASE_SHA256 = "ac43ad5c53718b7e62b75665beccc69f277f64bef34db6bf6deacbe4e923f2db"
GOEDEL_QC_RELEASE_MANIFEST_URL = (
    "s3://marin-us-east-02a/marin/users/benfeuer/qc-goedel-launch27-20261215-v1/release-v1/manifest.json"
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
    """Why the task was excluded, when it was excluded."""
    rung: str | None = None
    """The validating ladder rung of a repaired task (``FULL_FRAGMENT`` or ``CONTEXT_ONLY``)."""
    old_task_sha256: str | None = None
    new_task_sha256: str | None = None
    dropped_lines: tuple[str, ...] = ()
    """Prefix lines the repair removed; empty for everything else."""

    def receipt(self) -> dict:
        """The manifest's JSON row for this task."""
        payload = {"action": self.kind.value}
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
    """The prefix's self-contained context lines, with the trailing ``... in`` run kept last.

    Lines that declare no content — ``open``, ``set_option``, ``variable``,
    ``universe`` and block-comment starts — typecheck without the lost
    declarations, so they stay; every declaration body and dangling
    ``section``/``end`` marker is dropped. The trailing run of ``... in`` lines
    that immediately preceded the target statement scopes it and stays.
    """
    context = [line for line in prefix.splitlines() if CONTEXT_LINE.match(line)]
    trailing = []
    for line in reversed(context):
        if IN_TERMINATED.search(line):
            trailing.append(line)
        else:
            break
    return [line for line in context if line not in trailing] + list(reversed(trailing))


def _rebuild(task: TaskSpec, contract: dict) -> TaskSpec:
    """Rewrite the task's prompt block and ``config.json`` for the repaired contract."""
    prompt = task.context.events[0].content
    start = prompt.index("```lean4\n")
    end = prompt.index("```", start + len("```lean4\n")) + 3
    block = f"```lean4\n{contract['prefix']}\n\n{contract['statement']} by\n  sorry\n```"
    context = task.context.model_copy(
        update={
            "events": (task.context.events[0].model_copy(update={"content": prompt[:start] + block + prompt[end:]}),)
        }
    )
    resources = []
    for resource in task.resources.verifier:
        parsed = TaskResource.model_validate(resource)
        if parsed.path != "config.json":
            resources.append(parsed)
            continue
        content = json.dumps(contract, allow_nan=False, sort_keys=True).encode()
        resources.append(
            TaskResource.model_validate(
                {
                    "path": parsed.path,
                    "source": {"kind": "inline_file", "content_base64": base64.b64encode(content).decode()},
                }
            )
        )
    return task.model_copy(
        update={
            "context": context,
            "resources": task.resources.model_copy(update={"verifier": tuple(resources)}),
        }
    )


def repair_reference_task(task_json: str, contract: dict) -> str:
    """Apply the task's ladder-proven repair and return the rebuilt task JSON.

    ``contract`` is the repaired grader config (``prefix``/``statement``/``target``)
    the compilation census validated. Every other byte of the task is unchanged.
    """
    task = TaskSpec.model_validate_json(task_json)
    if task.id not in REPAIRS:
        raise ValueError(f"{task.id} has no recorded reference repair")
    return _rebuild(task, contract).model_dump_json()


def repair_release_rows(rows: list[dict], contracts: dict[str, dict]) -> tuple[list[dict], dict[str, TaskAction]]:
    """Rebuild the released cohort: repair, exclude, and keep every other row byte-identical.

    ``rows`` are the source release's parquet rows and ``contracts`` maps each
    repaired task ID to its validated repaired contract. Returns the rebuilt
    rows and the per-ID action receipt.
    """
    actions: dict[str, TaskAction] = {}
    rebuilt = []
    for row in rows:
        spec = json.loads(row["task_spec"])
        task_id = spec["id"]
        if task_id in EXCLUSIONS:
            actions[task_id] = TaskAction(task_id=task_id, kind=ActionKind.EXCLUDED, reason=EXCLUSIONS[task_id])
            continue
        if task_id in REPAIRS:
            task_json = repair_reference_task(row["task_spec"], contracts[task_id])
            rebuilt.append(
                {
                    **{key: value for key, value in row.items() if key not in ("task_spec", "task_sha256")},
                    "task_spec": task_json,
                    "task_sha256": hashlib.sha256(task_json.encode()).hexdigest(),
                }
            )
            actions[task_id] = TaskAction(
                task_id=task_id,
                kind=ActionKind.REPAIRED,
                rung=REPAIRS[task_id],
                old_task_sha256=row["task_sha256"],
                new_task_sha256=hashlib.sha256(task_json.encode()).hexdigest(),
            )
            continue
        rebuilt.append(row)
        actions[task_id] = TaskAction(task_id=task_id, kind=ActionKind.UNCHANGED)
    return rebuilt, actions
