# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze same-bank protocol tasks before any model generation, on a regional CPU worker."""

import json
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import click
import pyarrow.parquet as pq
from finestore.rl.strata import TaskStrata
from rigging.filesystem.storage_path import StoragePath
from rigging.filesystem.transfer import copy
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.sampling import seeded_order, seeded_sample
from zephyr.writers import write_parquet_file

from experiments.post_training.task_curation.selection import (
    PARQUET_BATCH_ROWS,
    SUMMARY_FILENAME,
    TASK_SCHEMA,
    TASK_SPEC_COLUMN,
    TRAIN_FILENAME,
    task_records,
)

FAMILIES = ("terminal_pivot", "calibforge", "curriculum_easy", "math_tir", "reasoning_gym")
LOCAL_SUCCESS_FAMILIES = frozenset(("curriculum_easy", "math_tir", "reasoning_gym"))
FULL_PER_FAMILY = 64
MONITOR_PER_FAMILY = 16
PARENT_NAME = "mochi-loop-judge-105"
PARENT_VERSION = "2026.12.03.4"


@dataclass(frozen=True)
class PanelTask:
    task: TaskSpec
    strata: TaskStrata


@dataclass(frozen=True)
class ProtocolPanel:
    full: tuple[PanelTask, ...]
    monitor: tuple[PanelTask, ...]


def family_panel(rows: Iterable[PanelTask], *, full_count: int, monitor_count: int, seed: int) -> ProtocolPanel:
    """Keep the first seeded hashes, with the monitor nested inside the full panel."""
    count, full = seeded_sample(rows, size=full_count, key=lambda row: seeded_order(row.task.id, seed))
    if count < full_count or not 0 < monitor_count <= full_count:
        raise ValueError("Protocol panel requires enough tasks and a nonempty nested monitor")
    return ProtocolPanel(tuple(full), tuple(full[:monitor_count]))


def family_rows(path: Path, family: str) -> Iterator[PanelTask]:
    for batch in pq.ParquetFile(path).iter_batches(batch_size=PARQUET_BATCH_ROWS):
        for row in batch.to_pylist():
            if row["family"] == family:
                yield PanelTask(
                    TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN]),
                    TaskStrata.model_validate({key: row[key] for key in TaskStrata.model_fields}),
                )


def write_panel(rows: tuple[PanelTask, ...], path: Path) -> None:
    write_parquet_file(
        task_records(iter(row.task for row in rows), {row.task.id: row.strata for row in rows}),
        str(path),
        schema=TASK_SCHEMA,
    )


def replace_panel_family(parent: ProtocolPanel, replacement: ProtocolPanel, *, removed_family: str) -> ProtocolPanel:
    """Replace one family while preserving all other frozen tasks and monitor membership."""
    return ProtocolPanel(
        tuple(row for row in parent.full if row.strata.family != removed_family) + replacement.full,
        tuple(row for row in parent.monitor if row.strata.family != removed_family) + replacement.monitor,
    )


def publish_panel(
    panel: ProtocolPanel,
    output_root: str,
    *,
    parent: dict,
    seed: int,
    local_success_families: frozenset[str],
) -> dict:
    """Publish a write-once canonical panel and its task-digest receipt."""
    full, monitor = panel.full, panel.monitor
    with TemporaryDirectory(prefix="closure-panel-publish-") as temporary:
        directory = Path(temporary)
        if len({row.task.id for row in full}) != len(full):
            raise ValueError("Protocol holdout task IDs must be unique across families")
        files = {
            "protocol_full.parquet": full,
            "protocol_monitor.parquet": monitor,
            "local_full.parquet": tuple(row for row in full if row.strata.family in local_success_families),
            "local_monitor.parquet": tuple(row for row in monitor if row.strata.family in local_success_families),
        }
        if any((StoragePath(output_root) / filename).exists() for filename in (*files, "panel.json")):
            raise FileExistsError(f"Protocol panel destination is already populated: {output_root}")
        for filename, rows in files.items():
            write_panel(rows, directory / filename)
        monitor_ids = {row.task.id for row in monitor}
        receipt = {
            "parent": parent,
            "seed": seed,
            "sampling": "ascending SHA-256(seed:task_id), ID tie break, monitor is first 16 of each 64",
            "full_family_counts": dict(Counter(row.strata.family for row in full)),
            "monitor_family_counts": dict(Counter(row.strata.family for row in monitor)),
            "exclusion_file": "protocol_full.parquet",
            "tasks": [
                {
                    "task_id": row.task.id,
                    "family": row.strata.family,
                    "task_digest": canonical_sha256(row.task.model_dump(mode="json")),
                    "monitor": row.task.id in monitor_ids,
                    "task_success_available": row.strata.family in local_success_families,
                }
                for row in sorted(full, key=lambda row: row.task.id)
            ],
        }
        (directory / "panel.json").write_text(json.dumps(receipt, indent=2) + "\n")
        for filename in (*files, "panel.json"):
            copy(str(directory / filename), str(StoragePath(output_root) / filename), no_clobber=True)
    return receipt


def freeze_panel(parent_root: str, output_root: str, *, seed: int) -> dict:
    """Publish canonical tasks and an ID/digest receipt without changing their graders."""
    parent = StoragePath(parent_root)
    summary = json.loads((parent / SUMMARY_FILENAME).read_text())
    recipe = summary["recipe"]
    if (recipe["name"], recipe["version"]) != (PARENT_NAME, PARENT_VERSION):
        raise ValueError("Protocol holdout must come from the pinned #105 .4 selection")
    with TemporaryDirectory(prefix="closure-protocol-") as temporary:
        directory = Path(temporary)
        source = directory / TRAIN_FILENAME
        copy(str(parent / TRAIN_FILENAME), str(source))
        panels = tuple(
            family_panel(
                family_rows(source, family), full_count=FULL_PER_FAMILY, monitor_count=MONITOR_PER_FAMILY, seed=seed
            )
            for family in FAMILIES
        )
        full = tuple(row for panel in panels for row in panel.full)
        monitor = tuple(row for panel in panels for row in panel.monitor)
        return publish_panel(
            ProtocolPanel(full, monitor),
            output_root,
            parent={"name": PARENT_NAME, "version": PARENT_VERSION, "root": parent_root},
            seed=seed,
            local_success_families=LOCAL_SUCCESS_FAMILIES,
        )


@click.command()
@click.option("--parent-root", required=True)
@click.option("--output-root", required=True)
@click.option("--seed", type=int, required=True)
def main(parent_root: str, output_root: str, seed: int) -> None:
    receipt = freeze_panel(parent_root, output_root, seed=seed)
    click.echo(json.dumps({key: value for key, value in receipt.items() if key != "tasks"}))


if __name__ == "__main__":
    main()
