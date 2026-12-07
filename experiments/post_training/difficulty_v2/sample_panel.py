# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""D1: select pinned, reproducible panels from the active Atlas population."""

import json
import logging
from collections import defaultdict
from collections.abc import Callable, Collection, Iterator
from itertools import zip_longest

import pyarrow.parquet as pq
from sqlalchemy import select
from taskcompendium.evaluation.corpus import TaskRow
from taskcompendium.evaluation.selection import _candidate_rows
from taskcompendium.evaluation.spec import CohortOrder, CohortPolicy
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec, task_subset
from taskcompendium.task_key import format_task_key, parse_task_key

from experiments.post_training.atlas_v2.models import TASKCOMPENDIUM_SPEC_KEY
from experiments.post_training.atlas_v2.storage import MissingObjectError, ObjectStore
from experiments.post_training.difficulty_v2.db import PANELS, DifficultyDb
from experiments.post_training.difficulty_v2.models import Panel, SourcePin

logger = logging.getLogger(__name__)
_PARQUET_BATCH_SIZE = 64


def _iter_verified_rows(store: ObjectStore, source: SourcePin) -> Iterator[tuple[str, str]]:
    """Stream verified (task_id, grader_config_json) pairs from a local file without full-file RAM buffering."""
    with store.open_verified_file(source.tasks_uri, source.tasks_sha256) as path:
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(
            batch_size=_PARQUET_BATCH_SIZE, columns=["task_id", "grader_config_json"]
        ):
            task_ids = batch.column("task_id").to_pylist()
            configs = batch.column("grader_config_json").to_pylist()
            for task_id, config_json in zip(task_ids, configs, strict=True):
                yield str(task_id), str(config_json or "{}")


def _decode_task(source_id: str, task_id: str, config_json: str) -> TaskSpec:
    grader_config = json.loads(config_json)
    task = TaskSpec.model_validate(grader_config[TASKCOMPENDIUM_SPEC_KEY])
    if task_id != task.id:
        raise ValueError(f"Inconsistent or duplicate task identity: {format_task_key(source_id, task_id)}")
    return task


def read_tasks(
    store: ObjectStore,
    source: SourcePin,
    *,
    only_task_keys: Collection[str] | None = None,
) -> dict[str, TaskSpec]:
    """Verify the pinned parquet and decode Atlas v2's canonical TaskCompendium payloads."""
    wanted = set(only_task_keys) if only_task_keys is not None else None
    seen: set[str] = set()
    tasks: dict[str, TaskSpec] = {}
    for task_id, config_json in _iter_verified_rows(store, source):
        key = format_task_key(source.source_id, task_id)
        if key in seen:
            raise ValueError(f"Inconsistent or duplicate task identity: {key}")
        seen.add(key)
        if wanted is not None and key not in wanted:
            continue
        tasks[key] = _decode_task(source.source_id, task_id, config_json)
    if len(seen) != source.task_count:
        raise ValueError("Final task count differs from the pinned Atlas population")
    return tasks


def panel_id(source: SourcePin, sample_size: int, seed: int) -> str:
    return canonical_sha256(
        {"source_id": source.source_id, "tasks_sha256": source.tasks_sha256, "sample_size": sample_size, "seed": seed}
    )


def sample_panel(
    db: DifficultyDb,
    store: ObjectStore,
    *,
    sample_size: int = 100,
    seed: int = 0,
    source_ids: Collection[str] | None = None,
    on_missing: Callable[[SourcePin], None] | None = None,
) -> list[Panel]:
    """Round-robin subsets using TaskCompendium's hashed cohort order within each subset.

    A changed Atlas load reuses panels for unchanged task content without reading parquet again.
    Run on an Iris worker in the region containing the final tasks.
    """
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    with db.engine.connect() as conn:
        sources = db.sources(conn, db.active_load(conn))
        existing = set(conn.execute(select(PANELS.c.panel_id)).scalars())
    if source_ids is not None:
        wanted = set(source_ids)
        available = {source.source_id for source in sources}
        if unknown := sorted(wanted - available):
            raise ValueError(f"Unknown or non-Available source_id(s) in active load: {', '.join(unknown)}")
        sources = [source for source in sources if source.source_id in wanted]
    result = []
    for source in sources:
        identifier = panel_id(source, sample_size, seed)
        if identifier in existing:
            result.append(db.panel(identifier))
            continue
        seen: set[str] = set()
        subsets: dict[str, list[TaskRow]] = defaultdict(list)
        try:
            for task_id, config_json in _iter_verified_rows(store, source):
                key = format_task_key(source.source_id, task_id)
                if key in seen:
                    raise ValueError(f"Inconsistent or duplicate task identity: {key}")
                seen.add(key)
                task = _decode_task(source.source_id, task_id, config_json)
                subsets[task_subset(task)].append(TaskRow(key, f"{seed}:{key}", task.tags, task.labels, 0, 0))
        except MissingObjectError as error:
            if on_missing is None:
                raise
            logger.warning("Skipping unmaterialized source %s (%s): %s", source.source_id, source.tasks_uri, error)
            on_missing(source)
            continue
        if len(seen) != source.task_count:
            raise ValueError("Final task count differs from the pinned Atlas population")
        cohorts = [
            _candidate_rows(subsets[name], CohortPolicy(order=CohortOrder.SHUFFLED), 1) for name in sorted(subsets)
        ]
        ordered = [row for batch in zip_longest(*cohorts) for row in batch if row is not None]
        selected = tuple(parse_task_key(row.task_id) for row in ordered[:sample_size])
        result.append(
            db.insert_panel(Panel(identifier, source.source_id, source.tasks_sha256, sample_size, seed, selected))
        )
    return result
