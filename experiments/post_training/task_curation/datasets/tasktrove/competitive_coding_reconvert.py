# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair the published competitive-coding cohort's instruction/grader disagreement.

Every retained prompt demanded a ```python chat answer while the grader only ever ran
``python3 /app/solution.py`` and never read the conversation. Every published row's
instruction carries both contracts — the workspace file contract the grader grades,
then, after a ``---`` separator, the original gym prompt's chat-answer protocol. This
repair runs the converter's own instruction policy (``chat_protocol_outcome``) over
each published envelope and rejects the problems whose statement allows any of several
correct outputs, which an exact-compare grader cannot grade soundly. The output is the
v2 cohort parquet beside a manifest of counts.

The repair edits the envelope's own JSON instead of round-tripping it through the
current ``LoweredSpec`` model, because the release serializes the grader environment
in its own shape that the current model would rewrite; a repair that re-serializes
every row's grader would no longer be an instruction-only change.
"""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.post_training.task_curation.datasets.tasktrove.code import (
    CHAT_PROTOCOL_BLOCK,
    COMPETITIVE_CODING_VERSION,
    chat_protocol_outcome,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.result import ConvertStatus
from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN

PATH_COLUMN = "path"
COHORT_COLUMNS = (PATH_COLUMN, LOWERED_TASK_SPEC_COLUMN)
COHORT_SCHEMA = pa.schema([(name, pa.string()) for name in COHORT_COLUMNS])


class RepairStatus(StrEnum):
    """The outcome a repair records for one cohort row."""

    REPAIRED = "repaired"
    REJECTED = "rejected"


@dataclass(frozen=True)
class RepairRow:
    """One cohort row's repair outcome."""

    path: str
    status: RepairStatus
    reason: ConvertStatus | None = None


@dataclass(frozen=True)
class RowRepairs:
    """Every cohort row's repaired envelope, its outcome and the rejection counts."""

    envelopes: list[dict]
    outcomes: list[RepairRow]
    rejections: dict[ConvertStatus, int]


@dataclass(frozen=True)
class RepairManifest:
    """The repair run's counts, per-row evidence and the repair's declared revision."""

    cohort_sha256: str
    input_rows: int
    repaired_rows: int
    rejections: dict[ConvertStatus, int]
    repair_revision: str
    tasks: tuple[RepairRow, ...]


def repair_envelope(envelope: dict) -> tuple[dict, ConvertStatus | None]:
    """Strip the chat protocol from one lowered envelope, or return the rejection reason.

    The instruction keeps the workspace contract and the problem; the chat-answer
    protocol block is dropped. The row's source is stamped with the converter's version,
    so a lowering that re-shipped the release's revision could not silently mix the
    repaired rows back into their parent population.
    """
    task = envelope["task"]
    events = task["context"]["events"]
    stripped, rejection = chat_protocol_outcome(events[-1]["content"])
    if CHAT_PROTOCOL_BLOCK in stripped:
        raise ValueError(f"{task['id']}: the chat-answer protocol block survived the strip")
    if rejection is not None:
        return envelope, rejection.status
    if stripped != events[-1]["content"]:
        events[-1]["content"] = stripped
    source = task["source"]
    if source.get("importer_revision") != COMPETITIVE_CODING_VERSION:
        task["source"] = {**source, "importer_revision": COMPETITIVE_CODING_VERSION}
    return envelope, None


def repaired_rows(cohort: Path) -> RowRepairs:
    """Repair every cohort row; the repaired envelopes, their outcomes and the rejection counts."""
    envelopes: list[dict] = []
    outcomes: list[RepairRow] = []
    rejections: dict[ConvertStatus, int] = {}
    for batch in pq.ParquetFile(cohort).iter_batches(batch_size=128, columns=list(COHORT_COLUMNS)):
        for record in batch.to_pylist():
            envelope, reason = repair_envelope(json.loads(record[LOWERED_TASK_SPEC_COLUMN]))
            if reason is not None:
                rejections[reason] = rejections.get(reason, 0) + 1
                outcomes.append(RepairRow(path=record[PATH_COLUMN], status=RepairStatus.REJECTED, reason=reason))
                continue
            envelopes.append({PATH_COLUMN: record[PATH_COLUMN], LOWERED_TASK_SPEC_COLUMN: json.dumps(envelope)})
            outcomes.append(RepairRow(path=record[PATH_COLUMN], status=RepairStatus.REPAIRED))
    return RowRepairs(envelopes=envelopes, outcomes=outcomes, rejections=rejections)


def repair_cohort(cohort: Path) -> tuple[Path, RepairManifest]:
    """Write the repaired cohort beside ``cohort`` and return its path with the manifest."""
    repairs = repaired_rows(cohort)
    output = cohort.with_name(cohort.stem + "-repaired.parquet")
    pq.write_table(pa.Table.from_pylist(repairs.envelopes, schema=COHORT_SCHEMA), output)
    manifest = RepairManifest(
        cohort_sha256=hashlib.sha256(cohort.read_bytes()).hexdigest(),
        input_rows=len(repairs.outcomes),
        repaired_rows=len(repairs.envelopes),
        rejections=repairs.rejections,
        repair_revision=COMPETITIVE_CODING_VERSION,
        tasks=tuple(repairs.outcomes),
    )
    manifest_path = output.with_name(output.stem + "-manifest.json")
    manifest_path.write_text(json.dumps(asdict(manifest), indent=2) + "\n")
    return output, manifest


def main() -> None:
    """Repair a published competitive-coding cohort parquet, writing the result beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True, help="published cohort parquet (path, lowered_task_spec)")
    args = parser.parse_args()
    _, manifest = repair_cohort(args.cohort)
    print(json.dumps({key: value for key, value in asdict(manifest).items() if key != "tasks"}))


if __name__ == "__main__":
    main()
