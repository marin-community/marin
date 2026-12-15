# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""D1: select pinned, reproducible panels from the active Atlas population."""

import json
import logging
from collections import defaultdict
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass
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
from experiments.post_training.difficulty_v2.models import (
    DEFAULT_PANEL_SAMPLE_SIZE,
    DEFAULT_PANEL_SEED,
    Panel,
    SourcePin,
)

logger = logging.getLogger(__name__)
_PARQUET_BATCH_SIZE = 64


@dataclass(frozen=True)
class _VerifiedRow:
    task_key: str
    task_id: str
    config_json: str


def _iter_verified_rows(store: ObjectStore, source: SourcePin) -> Iterator[_VerifiedRow]:
    """Stream verified task rows and enforce the pinned population's identity and count."""
    seen: set[str] = set()
    with store.open_verified_file(source.tasks_uri, source.tasks_sha256) as path:
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(
            batch_size=_PARQUET_BATCH_SIZE, columns=["task_id", "grader_config_json"]
        ):
            task_ids = batch.column("task_id").to_pylist()
            configs = batch.column("grader_config_json").to_pylist()
            for raw_task_id, config_json in zip(task_ids, configs, strict=True):
                task_id = str(raw_task_id)
                key = format_task_key(source.source_id, task_id)
                if key in seen:
                    raise ValueError(f"Inconsistent or duplicate task identity: {key}")
                seen.add(key)
                yield _VerifiedRow(key, task_id, str(config_json or "{}"))
    if len(seen) != source.task_count:
        raise ValueError("Final task count differs from the pinned Atlas population")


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
    tasks: dict[str, TaskSpec] = {}
    for row in _iter_verified_rows(store, source):
        if wanted is not None and row.task_key not in wanted:
            continue
        tasks[row.task_key] = _decode_task(source.source_id, row.task_id, row.config_json)
    return tasks


def panel_id(source: SourcePin, sample_size: int, seed: int) -> str:
    return canonical_sha256(
        {"source_id": source.source_id, "tasks_sha256": source.tasks_sha256, "sample_size": sample_size, "seed": seed}
    )


def sample_panel(
    db: DifficultyDb,
    store: ObjectStore,
    *,
    sample_size: int = DEFAULT_PANEL_SAMPLE_SIZE,
    seed: int = DEFAULT_PANEL_SEED,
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
        subsets: dict[str, list[TaskRow]] = defaultdict(list)
        try:
            for row in _iter_verified_rows(store, source):
                key = row.task_key
                task = _decode_task(source.source_id, row.task_id, row.config_json)
                subsets[task_subset(task)].append(TaskRow(key, f"{seed}:{key}", task.tags, task.labels, 0, 0))
        except MissingObjectError as error:
            if on_missing is None:
                raise
            logger.warning("Skipping unmaterialized source %s (%s): %s", source.source_id, source.tasks_uri, error)
            on_missing(source)
            continue
        cohorts = [
            _candidate_rows(subsets[name], CohortPolicy(order=CohortOrder.SHUFFLED), 1) for name in sorted(subsets)
        ]
        ordered = [row for batch in zip_longest(*cohorts) for row in batch if row is not None]
        selected = tuple(parse_task_key(row.task_id) for row in ordered[:sample_size])
        result.append(
            db.insert_panel(Panel(identifier, source.source_id, source.tasks_sha256, sample_size, seed, selected))
        )
    return result
