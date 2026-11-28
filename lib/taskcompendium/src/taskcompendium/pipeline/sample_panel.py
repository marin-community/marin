# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Copyright The Authors
# SPDX-License-Identifier: Apache-2.0

"""The frozen seed-zero sample panel: pipeline freeze, records and readers.

During a SAMPLE/full source run the pipeline freezes the quality panel's
converted rows (task id, serialized task, runtime packet) into a durable
`sample-panel/` view and records its pin, counts and digests in a
:class:`SamplePanelRecord`. The QC review reads that frozen panel back; the
sealed-branch population artifact the panel review originally read is replaced
by the pipeline's own frozen view on main.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256

SAMPLE_SEED = 0
SAMPLE_SIZE = 100
SAMPLE_REVIEWER_VERSION = "v4"
SAMPLE_REVIEWER_SHA256 = "cad081d2e6c013e083ee1737ea42d65a175117ebaae9b56dfacbc8fb1cd2489a"
SAMPLE_REVIEWER_V4_SHA256 = "9c0d83d65755be99ec382ac5c061c05db36ade8a2a800d3d48ddd82f7a88f3dc"

PANEL_SCHEMA = pa.schema(
    [
        ("task_id", pa.string()),
        ("task_spec", pa.string()),
        ("runtime", pa.string()),
    ]
)


@dataclass(frozen=True)
class SamplePanelRecord:
    """The frozen sample panel's pin, counts and digests."""

    source_id: str
    dataset_id: str
    dataset_revision: str
    converter_version: str
    task_specs_sha256: str
    scanned_task_specs_sha256: str
    retained_tasks: int
    sample_seed: int
    sample_size: int
    panel_path: str
    panel_sha256: str
    generated_at: str

    def payload(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "dataset_id": self.dataset_id,
            "dataset_revision": self.dataset_revision,
            "converter_version": self.converter_version,
            "task_specs_sha256": self.task_specs_sha256,
            "scanned_task_specs_sha256": self.scanned_task_specs_sha256,
            "retained_tasks": self.retained_tasks,
            "sample_seed": self.sample_seed,
            "sample_size": self.sample_size,
            "panel_path": self.panel_path,
            "panel_sha256": self.panel_sha256,
            "generated_at": self.generated_at,
        }


def freeze_panel(rows: Iterator[dict[str, Any]], *, output: StoragePath) -> SamplePanelRecord:
    """Freeze the panel rows into a durable parquet and record the panel's identity.

    ``rows`` yields the pipeline's checked panel rows with ``task_id``,
    ``task_json`` and the fields the quality review reads. Deterministic: the
    same rows freeze to the same bytes.
    """
    ordered = sorted(rows, key=lambda row: row["task_id"])
    panel_dir = output / "sample-panel"
    (output / "sample-panel").mkdirs()
    panel_path = panel_dir / "panel.parquet"
    table = pa.Table.from_pylist(
        [
            {
                "task_id": row["task_id"],
                "task_spec": row["task_json"],
                "runtime": json.dumps(row.get("runtime", {}), sort_keys=True),
            }
            for row in ordered
        ],
        schema=PANEL_SCHEMA,
    )
    with (panel_dir / "panel.parquet").open("wb") as stream:
        pq.write_table(table, stream)
    record = SamplePanelRecord(
        source_id="",
        dataset_id="",
        dataset_revision="",
        converter_version="",
        task_specs_sha256="",
        scanned_task_specs_sha256="",
        retained_tasks=len(ordered),
        sample_seed=SAMPLE_SEED,
        sample_size=min(SAMPLE_SIZE, len(ordered)),
        panel_path=str(panel_path),
        panel_sha256=file_sha256(panel_path),
        generated_at=datetime.now(UTC).isoformat(),
    )
    return record


def population_documents(panel_path: str) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Read the frozen panel back as (task document, runtime) pairs."""
    for row in pq.read_table(StoragePath(panel_path)).to_pylist():
        yield json.loads(row["task_spec"]), json.loads(row["runtime"])


def panel_digest(panel_path: str) -> str:
    return canonical_sha256({"panel_sha256": file_sha256(StoragePath(panel_path))})
