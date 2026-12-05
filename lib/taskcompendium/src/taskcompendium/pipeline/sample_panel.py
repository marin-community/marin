# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The frozen seed-zero sample panel: population identity, freeze and readers.

During a source run that holds the converted population — a full expansion or
a census-covering panel — the pipeline draws the standard seeded panel over
that population and freezes it into a durable ``sample-panel/`` view with the
population's identity, counts and inventory evidence. The QC review reads that
frozen panel back; the sealed-branch population artifact the panel review
originally read is replaced by the pipeline's own frozen view on main. A
bounded raw-sample run holds only its panel, so it freezes nothing: the
population identity the lane binds against is unknown.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.storage_path import StoragePath

from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256, task_spec_sha256
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.sampling import seeded_order, seeded_sample

SAMPLE_SEED = 0
SAMPLE_SIZE = 100

PANEL_SCHEMA = pa.schema(
    [
        ("task_id", pa.string()),
        ("task_spec", pa.string()),
        ("runtime", pa.string()),
    ]
)


class SamplePanel(BaseModel):
    """The frozen sample panel's pin, counts and digests."""

    model_config = ConfigDict(frozen=True)

    source_id: str
    dataset_id: str
    dataset_revision: str
    converter_version: str
    input_artifact: str
    task_specs_sha256: str
    scanned_task_specs_sha256: str
    retained_tasks: int = Field(gt=0)
    sample_seed: int
    sample_size: int = Field(gt=0, le=SAMPLE_SIZE)
    panel_path: str
    panel_sha256: str
    evidence_url: str
    # Provenance when the panel was not measured at this converter identity: the receipt
    # was carried forward from an earlier converter version after a scorer-only change,
    # with the reason and invariance evidence. None means a fresh qualification.
    carry_forward: str | None = None


class SampleInventory(SamplePanel):
    """Population inventory with diagnostics kept outside the frozen QC panel."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    oracle_tasks: int = Field(ge=0)
    execution_qualification: Literal["not_assessed"] = "not_assessed"
    runnable_grader_tasks: int | None = None
    no_grader_tasks: int | None = None
    grader_kinds: dict[str, int] | None = None
    missing_grader_reasons: dict[str, int] | None = None

    def qc_panel(self) -> SamplePanel:
        return SamplePanel(**{name: getattr(self, name) for name in SamplePanel.model_fields})


@dataclass(frozen=True)
class PopulationIdentity:
    """The converted population a panel was drawn from, as the freeze recorded it."""

    task_specs_sha256: str
    """The digest of the sorted per-task task-spec digests; empty when unknown."""
    retained_tasks: int
    """The converted population's task count."""
    oracle_tasks: int
    """How many population tasks carry an oracle solution resource."""


def has_oracle_solution(task: TaskSpec) -> bool:
    """Whether the task carries an oracle solution resource."""
    resources = task.resources
    return any(
        resource.path.startswith("solution/")
        for resource in (*resources.all, *resources.worker, *resources.verifier, *resources.oracle)
    )


def population_identity(rows: Iterator[dict[str, Any]]) -> PopulationIdentity:
    """The converted population's identity from one walk of its conversion rows.

    Rows carry a ``task_id`` and a serialized ``task_json`` (absent for rejected
    rows). The digest covers the sorted per-task task-spec digests, so it is
    insensitive to row order, and duplicate task ids collapse to one task.
    """
    digests: dict[str, str] = {}
    oracle_tasks = 0
    for row in rows:
        task_json = row.get("task_json")
        if task_json is None or row["task_id"] in digests:
            continue
        task = TaskSpec.model_validate_json(task_json)
        digests[row["task_id"]] = task_spec_sha256(task)
        oracle_tasks += has_oracle_solution(task)
    return PopulationIdentity(
        task_specs_sha256=canonical_sha256({"task_spec_sha256": sorted(digests.values())}) if digests else "",
        retained_tasks=len(digests),
        oracle_tasks=oracle_tasks,
    )


def draw_panel(rows: Iterator[tuple[str, str]], *, retained_tasks: int) -> list[dict[str, str]]:
    """The standard seeded panel draw: min(SAMPLE_SIZE, retained) tasks by seeded order."""
    _, drawn = seeded_sample(
        rows, size=min(SAMPLE_SIZE, retained_tasks), key=lambda row: seeded_order(row[0], SAMPLE_SEED)
    )
    return [{"task_id": task_id, "task_json": task_json} for task_id, task_json in sorted(drawn)]


def freeze_panel(
    rows: list[dict[str, str]],
    *,
    output: StoragePath,
    source_id: str,
    dataset_id: str,
    dataset_revision: str,
    converter_version: str,
    input_artifact: str,
    population: PopulationIdentity,
) -> SampleInventory:
    """Freeze the drawn panel rows and write the lane's inventory evidence.

    The panel holds exactly the standard design's task count — the same rows
    freeze to the same bytes — and the inventory records the population the
    draw came from.
    """
    ordered = sorted(rows, key=lambda row: row["task_id"])
    if len(ordered) != min(SAMPLE_SIZE, population.retained_tasks):
        raise ValueError(
            f"The drawn panel holds {len(ordered)} tasks, not the standard design's "
            f"min(SAMPLE_SIZE, {population.retained_tasks})"
        )
    panel_dir = output / "sample-panel"
    panel_dir.mkdirs()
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
    with panel_path.open("wb") as stream:
        pq.write_table(table, stream)
    panel = SamplePanel(
        source_id=source_id,
        dataset_id=dataset_id,
        dataset_revision=dataset_revision,
        converter_version=converter_version,
        input_artifact=input_artifact,
        task_specs_sha256=population.task_specs_sha256,
        scanned_task_specs_sha256=population.task_specs_sha256,
        retained_tasks=population.retained_tasks,
        sample_seed=SAMPLE_SEED,
        sample_size=len(ordered),
        panel_path=str(panel_path),
        panel_sha256=file_sha256(panel_path),
        evidence_url=str(panel_dir / "summary.json"),
    )
    inventory = SampleInventory(
        source_id=panel.source_id,
        dataset_id=panel.dataset_id,
        dataset_revision=panel.dataset_revision,
        converter_version=panel.converter_version,
        input_artifact=panel.input_artifact,
        task_specs_sha256=panel.task_specs_sha256,
        scanned_task_specs_sha256=panel.scanned_task_specs_sha256,
        retained_tasks=panel.retained_tasks,
        sample_seed=panel.sample_seed,
        sample_size=panel.sample_size,
        panel_path=panel.panel_path,
        panel_sha256=panel.panel_sha256,
        evidence_url=panel.evidence_url,
        oracle_tasks=population.oracle_tasks,
    )
    (panel_dir / "summary.json").write_text(inventory.model_dump_json())
    return inventory


def population_documents(panel_path: str) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Read the frozen panel back as (task document, runtime) pairs."""
    with StoragePath(panel_path).open("rb") as stream:
        rows = pq.read_table(stream).to_pylist()
    for row in rows:
        yield json.loads(row["task_spec"]), json.loads(row["runtime"])


def panel_digest(panel_path: str) -> str:
    return canonical_sha256({"panel_sha256": file_sha256(StoragePath(panel_path))})
