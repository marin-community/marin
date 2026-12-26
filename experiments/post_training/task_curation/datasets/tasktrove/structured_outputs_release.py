# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Release the converted structured-outputs cohort as rollout envelopes.

The reply-contract conversion grades the assistant response, so a released task needs
no agent machine; the grader machine shape carries the verifier. This writes the
published ``tasks.parquet`` (one envelope row per converted task) beside a manifest
that records the conversion census and the instruction-repair counts.
"""

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.post_training.task_curation.datasets.tasktrove.structured_outputs import (
    JUDGE_REFERENCE_REASON,
    REWRITE_REASON,
    SCHEMA_TEXT_REASON,
)
from experiments.post_training.task_curation.lowered_envelope import (
    LOWERED_TASK_SPEC_COLUMN,
    LoweredSpec,
    MachineShape,
)

GRADER_CPUS = 2
GRADER_MEMORY_MB = 4096
GRADER_STORAGE_MB = 10240
REPLY_TASK_MACHINE = MachineShape()
"""A reply-contract task runs no agent machine: the response is the answer."""
GRADER_MACHINE = MachineShape(cpus=GRADER_CPUS, memory_mb=GRADER_MEMORY_MB, storage_mb=GRADER_STORAGE_MB)


@dataclass(frozen=True)
class ReleaseManifest:
    """The release census: conversion counts and the instruction repairs the release carries."""

    input_rows: int
    released_rows: int
    rejections: dict[str, int]
    recipe_revision: str
    schema_repr_repairs: int
    reply_rewrites: int
    judge_reference_repairs: int
    tasks: list[dict[str, Any]] = field(default_factory=list)


def release_envelope(task_json: str) -> str:
    """The published envelope for one converted reply-contract task."""
    task = LoweredSpec.from_document({"task": json.loads(task_json), "runtime": {}})
    lowered = LoweredSpec(task.task, REPLY_TASK_MACHINE, GRADER_MACHINE)
    return json.dumps(lowered.envelope())


def release_cohort(normalize: Path) -> tuple[Path, ReleaseManifest]:
    """Write ``tasks.parquet`` and the manifest beside the normalize output."""
    rows: list[dict[str, str]] = []
    evidence: list[dict[str, Any]] = []
    rejections: dict[str, int] = {}
    schema_repairs = reply_rewrites = judge_repairs = 0
    input_rows = 0
    for batch in pq.ParquetFile(normalize).iter_batches(batch_size=128):
        for record in batch.to_pylist():
            input_rows += 1
            reason = record["normalization_reason"]
            if reason is not None:
                rejections[reason] = rejections.get(reason, 0) + 1
                evidence.append({"task_id": record["task_id"], "status": "rejected", "reason": reason})
                continue
            changes = record["normalization_changes"] or []
            reasons = {change["reason"] for change in changes}
            schema_repairs += SCHEMA_TEXT_REASON in reasons
            reply_rewrites += REWRITE_REASON in reasons
            judge_repairs += JUDGE_REFERENCE_REASON in reasons
            rows.append(
                {
                    "path": record["task_id"],
                    LOWERED_TASK_SPEC_COLUMN: release_envelope(record["task_json"]),
                }
            )
            evidence.append({"task_id": record["task_id"], "status": "released"})
    output = normalize.parent / "tasks.parquet"
    schema = pa.schema([("path", pa.string()), (LOWERED_TASK_SPEC_COLUMN, pa.string())])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), output)
    manifest = ReleaseManifest(
        input_rows=input_rows,
        released_rows=len(rows),
        rejections=rejections,
        recipe_revision="3",
        schema_repr_repairs=schema_repairs,
        reply_rewrites=reply_rewrites,
        judge_reference_repairs=judge_repairs,
        tasks=evidence,
    )
    manifest_path = output.with_name("release-manifest.json")
    manifest_path.write_text(json.dumps(asdict(manifest), indent=2) + "\n")
    return output, manifest


def main() -> None:
    """Release the converted structured-outputs cohort beside its normalize output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalize", type=Path, required=True, help="the conversion's normalize/ parquet")
    args = parser.parse_args()
    _, manifest = release_cohort(args.normalize)
    print(json.dumps({key: value for key, value in asdict(manifest).items() if key != "tasks"}))


if __name__ == "__main__":
    main()
