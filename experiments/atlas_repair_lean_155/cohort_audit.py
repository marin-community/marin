# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compile every frozen Lean reference of a published cohort, as the ``#155`` pool would grade it.

The pool rows are a rendering of a published cohort; the cohort's canonical
``TaskSpec`` holds the contract, and the contract's ``prefix`` is what the grader
compiles first. This reads the pinned cohort, recovers each task's contract and its
source evidence, and compiles the references in one in-region pass, so a repaired
pool can be trusted before it is published.
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import resource_bytes

from experiments.atlas_repair_lean_155 import image_toolchain
from experiments.atlas_repair_lean_155.compile_references import (
    ReferenceResult,
    compile_references,
    summarize,
)
from experiments.atlas_repair_lean_155.pool_rows import contract_of, static_defects

TASKS_FILENAME = "tasks.parquet"
"""The cohort file ``prebuilt.canonical_cohort`` reads."""
TASK_SPEC_COLUMN = "task_spec"
EVIDENCE_PATH = "reference/source-evidence.json"
"""Where ``answers.evidence_resource`` keeps the source fields a reviewer checks a task against."""


@dataclass(frozen=True)
class Cohort:
    """A published cohort: the repository, its revision, and how many tasks it declares."""

    repo: str
    revision: str
    rows: int

    def __str__(self) -> str:
        return f"{self.repo}@{self.revision}"


COHORTS = (
    Cohort("open-athena/seed155-goedel-v3", "05977ddb5c486a4c4f62e01be14852a51afe85a9", 1040),
    Cohort("open-athena/seed155-marcusm117-proofnet-verified-fuzzed", "8d6acf38418b5ad6473fa09c41b5cb5e6af02213", 69),
)
"""The ``#155`` Lean cohorts at the pins ``datasets/seed155_lean_math.py`` declares."""


def parse_cohort(value: str) -> Cohort:
    """``repo@revision:rows``, as a command line names a cohort."""
    repo, _, rest = value.partition("@")
    revision, _, rows = rest.partition(":")
    if not (repo and revision and rows.isdigit()):
        raise argparse.ArgumentTypeError(f"expected repo@revision:rows, got {value!r}")
    return Cohort(repo, revision, int(rows))


def evidence_of(task: TaskSpec) -> dict:
    """The source fields the task keeps beside its grader, or an empty mapping when it keeps none."""
    for resource in task.resources.verifier:
        if resource.path == EVIDENCE_PATH:
            document = json.loads(resource_bytes(resource))
            return document if isinstance(document, dict) else {}
    return {}


def read_cohort(cohort: Cohort, work: Path, sample: int | None) -> list[tuple[TaskSpec, dict]]:
    """Every task of ``cohort``, or its first ``sample`` in published order, with its evidence."""
    local = hf_hub_download(
        repo_id=cohort.repo,
        repo_type="dataset",
        filename=TASKS_FILENAME,
        revision=cohort.revision,
        local_dir=work / cohort.repo.replace("/", "--"),
    )
    tasks = []
    for row in pq.ParquetFile(local).read().to_pylist():
        task = TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN])
        tasks.append((task, evidence_of(task)))
        if sample is not None and len(tasks) >= sample:
            break
    if len(tasks) != (sample or cohort.rows):
        raise ValueError(f"{cohort} holds {len(tasks)} tasks, not {sample or cohort.rows}")
    return tasks


def task_defects(task: TaskSpec) -> tuple[str, ...]:
    """The header defects of a task's frozen prefix, or none when it has no contract."""
    contract = contract_of(task)
    return () if contract is None else static_defects(contract["prefix"])


def document(cohort: Cohort, tasks: list[tuple[TaskSpec, dict]], results: list[ReferenceResult]) -> dict:
    """One cohort's audit: its counts, its outcome summary and one record per task."""
    outcomes = {result.key: result for result in results if result.key in {task.id for task, _evidence in tasks}}
    return {
        "cohort": str(cohort),
        "rows": len(tasks),
        "contracts": sum(1 for task, _evidence in tasks if contract_of(task) is not None),
        "summary": summarize(list(outcomes.values()), {task.id: str(cohort) for task, _evidence in tasks}),
        "static_defects": dict(Counter(defect for task, _evidence in tasks for defect in task_defects(task))),
        "tasks": [
            {
                "id": task.id,
                "target": outcomes[task.id].target if task.id in outcomes else None,
                "evidence": evidence,
                "outcome": outcomes[task.id].outcome if task.id in outcomes else None,
                "detail": outcomes[task.id].detail if task.id in outcomes else None,
                "identifier": outcomes[task.id].identifier if task.id in outcomes else None,
                "diagnosed_line": outcomes[task.id].line if task.id in outcomes else None,
                "seconds": outcomes[task.id].seconds if task.id in outcomes else None,
            }
            for task, evidence in tasks
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--cohort", type=parse_cohort, action="append", help="repo@revision:rows; defaults to COHORTS")
    parser.add_argument("--out", required=True)
    parser.add_argument("--work", type=Path, default=Path("/tmp/atlas-repair-lean-155"))
    parser.add_argument("--toolchain-root", type=Path, default=Path("/tmp/atlas-repair-lean-155/toolchain"))
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--sample", type=int, help="audit only the first N tasks of each cohort")
    args = parser.parse_args()

    cohorts = args.cohort or list(COHORTS)
    read = [(cohort, read_cohort(cohort, args.work, args.sample)) for cohort in cohorts]
    contracts = {
        task.id: contract
        for _cohort, tasks in read
        for task, _evidence in tasks
        if (contract := contract_of(task)) is not None
    }
    toolchain = image_toolchain.fetch(args.toolchain_root)
    image_toolchain.record(args.toolchain_root, toolchain)
    results = compile_references(contracts, str(toolchain.lean), toolchain.lean_path, args.jobs)
    report = {
        "lean": toolchain.version(),
        "mathlib": image_toolchain.MATHLIB_COMMIT,
        "cohorts": [document(cohort, tasks, results) for cohort, tasks in read],
    }
    StoragePath(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps(
            {"summaries": [entry["summary"] for entry in report["cohorts"]], "lean": report["lean"]}, sort_keys=True
        )
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
