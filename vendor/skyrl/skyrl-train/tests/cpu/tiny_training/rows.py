# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical task rows for the CPU training fixtures.

The trainer reads a `task_spec` column; these helpers build the same graded tasks the
producers build, so a fixture exercises the production lowering path.
"""

import json
from pathlib import Path

from taskcompendium.convert.answers import answer_task, exact_answer_task, math_answer_task
from taskcompendium.models import Source, TaskSpec
from verifyit.spec import Constraint, IfevalAggregation, IfevalSpec
from taskcompendium.pipeline.models import ImportRejection, RawRow

SOURCE = "tiny-training"
REVISION = "tiny-training-v1"
IMPORTER_REVISION = "test"


def exact_task(prompt: str, answer: str, *, row_id: str, source: str = SOURCE) -> dict:
    """One task whose reply must equal ``answer``; ``row_id`` identifies the source row."""
    task = exact_answer_task(_row(source, row_id), prompt=prompt, answers=(answer,), ignore_case=True)
    return _task_row(task)


def count_task(prompt: str, n: int, *, row_id: str, source: str = SOURCE) -> dict:
    """A counting task that scores the share of its "at least k" thresholds the reply meets."""
    constraints = tuple(
        Constraint("keywords:frequency", {"keyword": "cat", "frequency": k, "relation": "at least"})
        for k in range(1, n + 1)
    )
    spec = IfevalSpec(constraints, aggregation=IfevalAggregation.FRACTION)
    return _task_row(answer_task(_row(source, row_id), prompt=prompt, spec=spec))


def math_task(prompt: str, answer: str, *, row_id: str, source: str = SOURCE) -> dict:
    """One task whose final numeric claim must equal ``answer``."""
    task = math_answer_task(_row(source, row_id), prompt=prompt, answer=answer)
    return _task_row(task)


def write_rows(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def _row(source: str, row_id: str) -> RawRow:
    return RawRow(
        id=f"{source}:{row_id}",
        source=Source(dataset=source, revision=REVISION, row=row_id, importer_revision=IMPORTER_REVISION),
        data={},
    )


def _task_row(task: TaskSpec | ImportRejection) -> dict:
    if isinstance(task, ImportRejection):
        raise ValueError(f"fixture task {getattr(task, 'reason', task)} is unusable")
    return {"task_spec": task.model_dump_json(), "data_source": task.source.dataset}
