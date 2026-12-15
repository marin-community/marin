# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind Atlas task rows to the Datakit scan, score, and mark stages."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import pyarrow as pa
from fray.types import ResourceConfig
from iris.client.client import get_iris_ctx
from marin.datakit.decon import (
    ITEMS_SUBDIR,
    KEYS_VERSION,
    SCAN_VERSION,
    DeconKeys,
    PairScorer,
    ScoreWorkers,
    mark_source,
    scan_source,
    score_pairs,
)
from marin.datakit.decon_tables import parquet_files, read_table, write_table
from marin.datakit.normalize import NormalizedData
from marin.execution.artifact import read_artifact
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.storage_path import StoragePath

from experiments.datakit.decontam.config import CUTOFF, GPU_SCORE_WORKERS, decon_models, require_decon_models
from experiments.datakit.decontam.items import ITEMS_RELATIVE
from experiments.post_training.atlas_v2.models import IntegrityError, sha256_json
from experiments.post_training.atlas_v2.stages.decontaminate import DecontaminationHit

DATAKIT_CLUSTER = "cw-us-east-02a"
DATAKIT_REGION_PREFIX = "s3://marin-us-east-02a/marin"
SCAN_RESOURCES = ResourceConfig(cpu=8, ram="16g", target_cluster=DATAKIT_CLUSTER)
SCAN_WORKERS = 4
INPUT_SHARD_ROWS = 16_384
DEFAULT_TEXT_FIELD = "prompt"


@dataclass(frozen=True)
class DatakitDecontaminator:
    """Scan task text with prepared Datakit keys and score the candidate pairs."""

    keys: DeconKeys
    keys_artifact: str
    scorer: PairScorer
    score_workers: ScoreWorkers
    text_field: str
    cutoff: float

    @property
    def pin(self) -> dict[str, str | int | float]:
        return {
            "method": "datakit-key-encoder",
            "keys_artifact": self.keys_artifact,
            "keys_sha256": sha256_json(self.keys.model_dump(mode="json")),
            "keys_version": KEYS_VERSION,
            "item_table": self.keys.items_dir,
            "scan_version": SCAN_VERSION,
            "key_width": self.keys.width,
            "scorer_version": self.scorer.version,
            "text_field": self.text_field,
            "cutoff": self.cutoff,
        }

    def scan(self, rows: Sequence[Mapping[str, Any]], *, output_path: str) -> list[DecontaminationHit]:
        if not rows:
            return []

        normalized_path = StoragePath(output_path) / "input"
        normalized_path.mkdirs()
        expected_ids = set()
        for start in range(0, len(rows), INPUT_SHARD_ROWS):
            shard = []
            for row in rows[start : start + INPUT_SHARD_ROWS]:
                task_id = str(row["task_id"])
                text = row.get(self.text_field)
                if not isinstance(text, str):
                    raise IntegrityError(f"Task {task_id!r} is missing text column {self.text_field!r}")
                shard.append({"id": task_id, "text": text})
                expected_ids.add(task_id)
            file_path = normalized_path / f"tasks-{start:09d}.parquet"
            write_table(pa.Table.from_pylist(shard), str(file_path))

        normalized = NormalizedData(main_output_dir=str(normalized_path), dup_output_dir="", counters={})
        scan = scan_source(
            normalized=normalized,
            keys=self.keys,
            output_path=output_path,
            worker_resources=SCAN_RESOURCES,
            max_workers=SCAN_WORKERS,
        )
        scores = score_pairs(
            scan=scan,
            keys=self.keys,
            scorer=self.scorer,
            score_workers=self.score_workers,
            output_path=output_path,
        )
        marks = mark_source(
            normalized=normalized,
            scores=scores,
            cutoff=self.cutoff,
            flagged_sample_size=0,
            output_path=output_path,
            worker_resources=SCAN_RESOURCES,
            max_workers=SCAN_WORKERS,
        )

        observed_ids = set()
        hits = []
        for path in parquet_files(marks.main_output_dir):
            for row in read_table(path, ["id", "contaminated", "max_score", "matched_items"]).to_pylist():
                task_id = row["id"]
                if task_id in observed_ids:
                    raise IntegrityError(f"Duplicate Datakit mark for task {task_id!r}")
                observed_ids.add(task_id)
                if row["contaminated"]:
                    hits.append(DecontaminationHit(task_id, row["matched_items"], row["max_score"]))
        if observed_ids != expected_ids or len(observed_ids) != len(rows):
            raise IntegrityError("Datakit marks do not cover the retained Atlas tasks")
        return hits


def open_datakit_decontaminator(*, keys_artifact: str, storage_root: str, text_field: str) -> DatakitDecontaminator:
    """Validate the regional production artifacts before ingesting any source."""
    prefix = StoragePath(DATAKIT_REGION_PREFIX)
    context = get_iris_ctx()
    if (
        context is None
        or context.task_attempt is None
        or context.client is None
        or StoragePath(marin_prefix()) != prefix
    ):
        raise ValueError(f"Atlas Datakit decontamination requires an Iris worker in {DATAKIT_CLUSTER}")
    if not all(StoragePath(path).is_relative_to(prefix) for path in (storage_root, keys_artifact)):
        raise ValueError(f"Atlas storage and Datakit keys must be under {prefix}")

    keys = read_artifact(keys_artifact, DeconKeys)
    if keys.width <= 0 or keys.counters.get("keyed_items", 0) <= 0:
        raise ValueError(f"Datakit artifact contains no usable benchmark keys: {keys_artifact}")
    expected_items = prefix / ITEMS_RELATIVE / ITEMS_SUBDIR
    if StoragePath(keys.items_dir) != expected_items or not parquet_files(keys.items_dir):
        raise ValueError(f"Datakit keys require the prepared regional item table at {expected_items}")
    for artifact in (keys.keys_path, keys.locators_path):
        path = StoragePath(artifact)
        if not path.is_relative_to(prefix) or not path.isfile() or path.size() == 0:
            raise ValueError(f"Missing regional Datakit key data: {artifact}")
    require_decon_models()
    score_workers = replace(
        GPU_SCORE_WORKERS, resources=replace(GPU_SCORE_WORKERS.resources, target_cluster=DATAKIT_CLUSTER)
    )
    return DatakitDecontaminator(
        keys=keys,
        keys_artifact=keys_artifact,
        scorer=decon_models(),
        score_workers=score_workers,
        text_field=text_field,
        cutoff=CUTOFF,
    )
