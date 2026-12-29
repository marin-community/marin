# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-review the SAMPLE QC panel of named Atlas sources from their retained task artifact.

The lane draws the same seeded panel the ``qc_review`` stage draws, reviews it with one pinned
``JudgeSpec``, and emits the exact receipt record the stage would have written. It reads the
retained artifact directly, so a source whose live receipt needs repair does not replay the
ingestion stages, and it writes the panel and the record to object storage plus one JSON line
per source on stdout for the caller that applies the receipt.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from uuid import UUID, uuid4

import click
import pyarrow.parquet as pq
from marin.inference.openai_chat import OpenAIChatClient
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from taskcompendium.pipeline.assessment_specs import PINNED_QC_JUDGES

from experiments.post_training.atlas_v2.adapters.llm_judges import QC_PACKET_BUDGET_CHARACTERS, QcPanelJudge
from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store
from experiments.post_training.atlas_v2.models import (
    ExecutionMode,
    GraderType,
    QcTier,
    TaskSpec,
    seeded_sample,
)
from experiments.post_training.atlas_v2.stages.qc_review import build_qc_record
from experiments.post_training.atlas_v2.storage import ObjectStore

TASK_COLUMNS = (
    "task_id",
    "prompt",
    "grader_type",
    "task_json",
    "grader_config_json",
    "reference_solution",
    "dockerfile",
    "declared_startup_timeout",
    "intended_use",
    "metadata_json",
    "has_golden_control",
)
RELEASE_COLUMNS = ("id", "task_spec")
RELEASE_GRADER_KINDS = {"none": GraderType.NO_GRADER, "judge": GraderType.LLM_JUDGE}
"""The published-release grader kinds the Atlas row enum names; every script grader is a unit test."""
DEFAULT_LLM_BASE_URL = "https://api.together.xyz/v1"
DEFAULT_JUDGE_PROFILE = "atlas-qc-together-glm-5.3-flash"
ID_SCAN_BATCH_ROWS = 16_384


@contextmanager
def open_parquet(uri: str) -> Iterator[pq.ParquetFile]:
    with StoragePath(uri).open("rb") as handle:
        yield pq.ParquetFile(handle)


def first_rows_by_group(parquet: pq.ParquetFile) -> tuple[int, ...]:
    """The first file position of every row group, so a sampled row costs one group, not a scan."""
    starts = [0]
    for group in range(parquet.num_row_groups):
        starts.append(starts[-1] + parquet.metadata.row_group(group).num_rows)
    return tuple(starts)


def row_location(starts: tuple[int, ...], position: int) -> tuple[int, int]:
    """Return the (row group, in-group index) holding a file position."""
    for group in range(len(starts) - 1, -1, -1):
        if position >= starts[group]:
            return group, position - starts[group]
    raise ValueError(f"Row position {position} precedes the first row group")


def retained_positions(parquet: pq.ParquetFile, dropped: set[str], *, column: str = "task_id") -> list[int]:
    """File positions of every retained task, in file order."""
    positions: list[int] = []
    offset = 0
    for batch in parquet.iter_batches(batch_size=ID_SCAN_BATCH_ROWS, columns=[column]):
        for index, value in enumerate(batch.column(column).to_pylist()):
            if str(value) not in dropped:
                positions.append(offset + index)
        offset += batch.num_rows
    return positions


def release_row_to_task_row(task_id: str, task_spec: str) -> dict[str, Any]:
    """Project one published-release row onto the Atlas retained-task row the judge reads.

    Legacy sources publish ``id/path/task_spec`` rows rather than converted Atlas rows; the
    TaskCompendium spec is the same evidence, so the lane reads it directly instead of
    replaying the whole ingestion.
    """
    spec = json.loads(task_spec)
    events = spec["context"]["events"]
    prompt = next(
        (
            event["content"]
            for event in reversed(events)
            if event.get("type") == "message" and event.get("role") == "user"
        ),
        "",
    )
    kind = str((spec.get("grader") or {}).get("kind") or "")
    grader_type = RELEASE_GRADER_KINDS.get(kind, GraderType.UNIT_TEST)
    return {
        "task_id": task_id,
        "prompt": prompt,
        "grader_type": grader_type.value,
        "task_json": task_spec,
        "grader_config_json": "{}",
    }


def read_positions(
    parquet: pq.ParquetFile, positions: list[int], *, columns: tuple[str, ...] = TASK_COLUMNS
) -> dict[int, dict[str, Any]]:
    """Read only the named file positions, decoding one row group at a time."""
    starts = first_rows_by_group(parquet)
    columns = [name for name in columns if name in parquet.schema_arrow.names]
    by_group: dict[int, list[int]] = {}
    for position in positions:
        group, index = row_location(starts, position)
        by_group.setdefault(group, []).append(index)
    rows: dict[int, dict[str, Any]] = {}
    for group, indices in sorted(by_group.items()):
        table = parquet.read_row_group(group, columns=columns)
        for index in indices:
            rows[starts[group] + index] = table.slice(index, 1).to_pylist()[0]
    return rows


def review_source(
    *,
    entry: dict[str, Any],
    judge: QcPanelJudge,
    store: ObjectStore,
    storage_root: str,
    sample_size: int,
) -> dict[str, Any]:
    """Draw and review one source's SAMPLE panel, returning its receipt record."""
    dropped = set(entry.get("dropped_task_ids") or ())
    release = entry.get("task_format") == "release"
    with open_parquet(entry["tasks_uri"]) as parquet:
        positions = retained_positions(parquet, dropped, column="id" if release else "task_id")
        sampled = seeded_sample(positions, n=min(sample_size, len(positions)), seed=0)
        rows = read_positions(parquet, sampled, columns=RELEASE_COLUMNS if release else TASK_COLUMNS)
    if release:
        panel = [
            TaskSpec.from_row(release_row_to_task_row(str(rows[position]["id"]), str(rows[position]["task_spec"])))
            for position in sampled
        ]
    else:
        panel = [TaskSpec.from_row(rows[position]) for position in sampled]
    judgment = judge.review_panel(panel)
    record = build_qc_record(
        store=store,
        judge=judge,
        source_id=entry["source_id"],
        panel=panel,
        judgment=judgment,
        run_id=UUID(entry["run_id"]) if entry.get("run_id") else uuid4(),
        qc_tier=QcTier.SAMPLE,
        qc_mode=ExecutionMode.PERMISSIVE,
        storage_root=storage_root,
    )
    return {
        "source_id": entry["source_id"],
        "tasks_uri": entry["tasks_uri"],
        "retained_count": len(positions),
        "inconclusive_samples": [
            {
                "task_id": row["task_id"],
                "explanation": str(row["explanation"])[:400],
                "evidence_ids": row["evidence_ids"],
            }
            for row in judgment.rows
            if row["verdict"] == "unknown"
        ][:3],
        "record": record,
    }


@click.command()
@click.option("--sources-json", required=True, help="Inline JSON list, or a path/URI, of review targets.")
@click.option("--storage-root", required=True, help="Object storage root the panel is written under.")
@click.option("--judge-profile", default=DEFAULT_JUDGE_PROFILE, show_default=True)
@click.option("--llm-base-url", default=DEFAULT_LLM_BASE_URL, show_default=True)
@click.option("--sample-size", default=100, show_default=True, type=int)
@click.option("--max-concurrent", default=8, show_default=True, type=int)
@click.option("--packet-characters", default=QC_PACKET_BUDGET_CHARACTERS, show_default=True, type=int)
@click.option("--report-uri", default=None, help="Optional object URI for the complete JSON report.")
def main(
    sources_json: str,
    storage_root: str,
    judge_profile: str,
    llm_base_url: str,
    sample_size: int,
    max_concurrent: int,
    packet_characters: int,
    report_uri: str | None,
) -> None:
    """Re-review each named source's SAMPLE panel and print its receipt record."""
    configure_coreweave_s3()
    judge_spec = PINNED_QC_JUDGES[judge_profile]
    chat_client = OpenAIChatClient(base_url=llm_base_url, token=require_secret("TOGETHER_API_KEY"), timeout=580.0)
    judge = QcPanelJudge(
        chat_client, judge=judge_spec, max_concurrent=max_concurrent, packet_characters=packet_characters
    )
    store = open_object_store(storage_root)
    entries = json.loads(StoragePath(sources_json).read_text() if sources_json.startswith("s3://") else sources_json)
    reports = []
    for entry in entries:
        try:
            report = review_source(
                entry=entry, judge=judge, store=store, storage_root=storage_root, sample_size=sample_size
            )
        except Exception as error:  # one unreadable source must not hide the rest of the lane
            report = {"source_id": entry["source_id"], "tasks_uri": entry["tasks_uri"], "error": repr(error)}
        reports.append(report)
        click.echo(json.dumps(report, sort_keys=True))
    if report_uri:
        StoragePath(report_uri).write_text(json.dumps(reports, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
