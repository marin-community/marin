# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""D1: select pinned, reproducible panels from the active Atlas population."""

from collections import defaultdict
from itertools import zip_longest

from sqlalchemy import select
from taskcompendium.evaluation.corpus import TaskRow
from taskcompendium.evaluation.selection import _candidate_rows
from taskcompendium.evaluation.spec import CohortOrder, CohortPolicy
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec, task_subset
from taskcompendium.task_key import format_task_key, parse_task_key

from experiments.post_training.atlas_v2.models import TASKCOMPENDIUM_SPEC_KEY
from experiments.post_training.atlas_v2.models import TaskSpec as AtlasTask
from experiments.post_training.atlas_v2.storage import ObjectStore
from experiments.post_training.difficulty_v2.db import PANELS, DifficultyDb
from experiments.post_training.difficulty_v2.models import Panel, SourcePin


def read_tasks(store: ObjectStore, source: SourcePin) -> dict[str, TaskSpec]:
    """Verify the pinned parquet and decode Atlas v2's canonical TaskCompendium payloads."""
    rows = store.read_parquet_verified(source.tasks_uri, source.tasks_sha256)
    tasks: dict[str, TaskSpec] = {}
    for row in rows:
        projected = AtlasTask.from_row(row)
        task = TaskSpec.model_validate(projected.grader_config[TASKCOMPENDIUM_SPEC_KEY])
        key = format_task_key(source.source_id, projected.task_id)
        if projected.task_id != task.id or key in tasks:
            raise ValueError(f"Inconsistent or duplicate task identity: {key}")
        tasks[key] = task
    if len(tasks) != source.task_count:
        raise ValueError("Final task count differs from the pinned Atlas population")
    return tasks


def panel_id(source: SourcePin, sample_size: int, seed: int) -> str:
    return canonical_sha256(
        {"source_id": source.source_id, "tasks_sha256": source.tasks_sha256, "sample_size": sample_size, "seed": seed}
    )


def sample_panel(db: DifficultyDb, store: ObjectStore, *, sample_size: int = 100, seed: int = 0) -> list[Panel]:
    """Round-robin subsets using TaskCompendium's hashed cohort order within each subset.

    A changed Atlas load reuses panels for unchanged task content without reading parquet again.
    Run on an Iris worker in the region containing the final tasks.
    """
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    with db.engine.connect() as conn:
        sources = db.sources(conn, db.active_load(conn))
        existing = set(conn.execute(select(PANELS.c.panel_id)).scalars())
    result = []
    for source in sources:
        identifier = panel_id(source, sample_size, seed)
        if identifier in existing:
            result.append(db.panel(identifier))
            continue
        tasks = read_tasks(store, source)
        subsets: dict[str, list[TaskRow]] = defaultdict(list)
        for key, task in tasks.items():
            subsets[task_subset(task)].append(TaskRow(key, f"{seed}:{key}", task.tags, task.labels, 0, 0))
        cohorts = [
            _candidate_rows(subsets[name], CohortPolicy(order=CohortOrder.SHUFFLED), 1) for name in sorted(subsets)
        ]
        ordered = [row for batch in zip_longest(*cohorts) for row in batch if row is not None]
        selected = tuple(parse_task_key(row.task_id) for row in ordered[:sample_size])
        result.append(
            db.insert_panel(Panel(identifier, source.source_id, source.tasks_sha256, sample_size, seed, selected))
        )
    return result
