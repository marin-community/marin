# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The competitive-coding re-conversion repair strips the ungradeable chat protocol."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.post_training.task_curation.datasets.tasktrove.code import (
    CHAT_PROTOCOL_BLOCK,
    COMPETITIVE_CODING_VERSION,
)
from experiments.post_training.task_curation.datasets.tasktrove.competitive_coding_reconvert import (
    COHORT_SCHEMA,
    RepairStatus,
    repair_cohort,
    repair_envelope,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.result import ConvertStatus

FILE_CONTRACT = (
    "You are solving a competitive programming problem. Read the problem below and write a "
    "Python 3 solution at `/app/solution.py`.\n\nThe verifier will run `python3 /app/solution.py`."
)


def envelope(instruction: str) -> dict:
    """One lowered envelope shaped like the published cohort's rows."""
    return {
        "task": {
            "id": "comp-coding-fixture.tar.gz",
            "context": {"events": [{"type": "message", "role": "user", "content": instruction}]},
            "source": {"dataset": "laion__nemotron-gym-competitive-coding-v2", "importer_revision": "1"},
        },
        "runtime": {"task_machine": {"cpus": 2}, "verifier_machine": {"cpus": 2}},
    }


def cohort_row(instruction: str, path: str = "comp-coding-fixture.tar.gz") -> dict:
    row = envelope(instruction)
    row["task"]["id"] = path
    return {"path": path, "lowered_task_spec": json.dumps(row)}


def write_cohort(tmp_path: Path, rows: list[dict]) -> Path:
    cohort = tmp_path / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=COHORT_SCHEMA), cohort)
    return cohort


def test_repair_envelope_keeps_the_file_contract_and_drops_the_chat_protocol():
    instruction = f"{FILE_CONTRACT}\n\n---\n\n{CHAT_PROTOCOL_BLOCK}Print the sum of the two numbers."
    repaired, reason = repair_envelope(envelope(instruction))
    assert reason is None
    content = repaired["task"]["context"]["events"][-1]["content"]
    assert "write a Python 3 solution at `/app/solution.py`" in content
    assert "```python" not in content
    assert "Print the sum of the two numbers." in content
    assert repaired["task"]["source"]["importer_revision"] == COMPETITIVE_CODING_VERSION


def test_repair_envelope_rejects_a_print_any_problem():
    instruction = f"{FILE_CONTRACT}\n\n---\n\n{CHAT_PROTOCOL_BLOCK}Print any pair that sums to zero."
    _, reason = repair_envelope(envelope(instruction))
    assert reason == ConvertStatus.MULTIPLE_VALID_OUTPUTS


def test_repair_cohort_writes_the_repaired_population_and_manifest(tmp_path):
    good = cohort_row(f"{FILE_CONTRACT}\n\n---\n\n{CHAT_PROTOCOL_BLOCK}Print the sum of the two numbers.")
    ambiguous = cohort_row(
        f"{FILE_CONTRACT}\n\n---\n\n{CHAT_PROTOCOL_BLOCK}Print any pair that sums to zero.",
        path="comp-coding-ambiguous.tar.gz",
    )
    output, manifest = repair_cohort(write_cohort(tmp_path, [good, ambiguous]))
    assert manifest.input_rows == 2
    assert manifest.repaired_rows == 1
    assert manifest.rejections == {ConvertStatus.MULTIPLE_VALID_OUTPUTS: 1}
    assert manifest.repair_revision == COMPETITIVE_CODING_VERSION
    assert [row.status for row in manifest.tasks] == [RepairStatus.REPAIRED, RepairStatus.REJECTED]
    assert output.exists()
    rows = pq.read_table(output).to_pylist()
    assert [row["path"] for row in rows] == ["comp-coding-fixture.tar.gz"]
    content = json.loads(rows[0]["lowered_task_spec"])["task"]["context"]["events"][-1]["content"]
    assert "```python" not in content
