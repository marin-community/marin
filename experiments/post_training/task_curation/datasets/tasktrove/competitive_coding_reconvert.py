# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair the published competitive-coding cohort's instruction/grader disagreement.

The retained release's prompts demand a ```python chat answer while the grader only
ever runs ``python3 /app/solution.py`` and never reads the conversation (#12727): 70%
of the audited verified rows followed the instructed chat protocol and scored 0
regardless of correctness. Every published row's instruction carries both contracts —
the workspace file contract the grader grades, then, after a ``---`` separator, the
original gym prompt's chat-answer protocol. This repair runs the converter's own
``strip_chat_protocol`` over each published envelope and rejects the problems whose
statement allows any of several correct outputs, which an exact-compare grader cannot
grade soundly. The output is the v2 cohort parquet beside a manifest of counts.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.post_training.task_curation.datasets.tasktrove.code import strip_chat_protocol
from experiments.post_training.task_curation.datasets.tasktrove.conversion.stdio_cases import multi_answer_rejection

INSTRUCTION_FIELD = "content"
MANIFEST_FILENAME = "repair-manifest.json"
MULTI_ANSWER_REASON = "multiple_valid_outputs"
REPAIR_IMPORTER_REVISION = "3"
"""The repaired lowering's version: the retained release published importer_revision 1 rows."""


def repair_envelope(path: str, envelope: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Strip the chat protocol from one lowered envelope, or return the rejection reason.

    The instruction keeps the workspace contract and the problem; the chat-answer
    protocol block is dropped. The row's source is marked with the repair revision so
    v2 rows cannot pass as v1 rows.
    """
    task = envelope["task"]
    events = task["context"]["events"]
    instruction = events[-1][INSTRUCTION_FIELD]
    stripped = strip_chat_protocol(instruction)
    if multi_answer_rejection(stripped) is not None:
        return envelope, MULTI_ANSWER_REASON
    if stripped != instruction:
        events[-1][INSTRUCTION_FIELD] = stripped
    source = task.get("source") or {}
    if source.get("importer_revision") != REPAIR_IMPORTER_REVISION:
        task["source"] = {**source, "importer_revision": REPAIR_IMPORTER_REVISION}
    return envelope, None


def repair_cohort(cohort: Path) -> dict[str, Any]:
    """Write the repaired cohort beside ``cohort`` and return the repair manifest."""
    rows: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    rejections: dict[str, int] = {}
    for batch in pq.ParquetFile(cohort).iter_batches(batch_size=128, columns=["path", "lowered_task_spec"]):
        for row in batch.to_pylist():
            envelope, reason = repair_envelope(row["path"], json.loads(row["lowered_task_spec"]))
            if reason is not None:
                rejections[reason] = rejections.get(reason, 0) + 1
                evidence.append({"path": row["path"], "status": "rejected", "reason": reason})
                continue
            rows.append({"path": row["path"], "lowered_task_spec": json.dumps(envelope)})
            evidence.append({"path": row["path"], "status": "repaired"})
    output = cohort.with_name(cohort.stem + "-repaired.parquet")
    schema = pa.schema([("path", pa.string()), ("lowered_task_spec", pa.string())])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), output)
    manifest = {
        "cohort_sha256": hashlib.sha256(cohort.read_bytes()).hexdigest(),
        "input_rows": len(evidence),
        "repaired_rows": len(rows),
        "rejections": rejections,
        "repair_revision": REPAIR_IMPORTER_REVISION,
        "tasks": evidence,
    }
    manifest_path = output.with_name(output.stem + "-manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    """Repair a published competitive-coding cohort parquet in place beside itself."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True, help="published cohort parquet (path, lowered_task_spec)")
    args = parser.parse_args()
    manifest = repair_cohort(args.cohort)
    print(json.dumps({key: value for key, value in manifest.items() if key != "tasks"}))


if __name__ == "__main__":
    main()
