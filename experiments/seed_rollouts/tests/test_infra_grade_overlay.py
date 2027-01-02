# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the infrastructure-failure grade overlay builder."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.seed_rollouts.infra_grade_overlay import classify_candidates, read_latest_failures


def write_evidence(root: Path, shard_id: str, rows: list[dict]) -> None:
    path = root / "archives" / shard_id / "evidence.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "pool_task_key": [row["key"] for row in rows],
            "task_id": [row["key"] for row in rows],
            "trial": [row.get("trial", 0) for row in rows],
            "retry": [row.get("retry", 0) for row in rows],
            "evidence": [json.dumps(row["evidence"]) for row in rows],
        }
    )
    pq.write_table(table, path)


def candidate(root: Path, key: str, *, outcome: str, grade: float, stop_reason: str = "tool_calls") -> dict:
    shard_id = "shard"
    return {
        "mode": "agentic",
        "parquet_path": str(root / "rollouts" / f"{shard_id}.parquet"),
        "row_index": 0,
        "parquet_mtime": 1700000000.5,
        "source": "example/source",
        "teacher": "inkling-2-small-h100",
        "shard_id": shard_id,
        "pool_task_key": key,
        "task_id": key,
        "outcome": outcome,
        "grade": grade,
        "error_class": "TimeoutError" if outcome == "infra_error" else None,
        "stop_reason": stop_reason,
        "completion_tokens": 10,
    }


def test_infra_outcome_with_numeric_grade_is_nulled(tmp_path: Path) -> None:
    rows = [candidate(tmp_path, "a", outcome="infra_error", grade=0.0)]
    records, reasons = classify_candidates(rows, workers=1)
    assert len(records) == 1
    assert (records[0]["canonical_grade"], records[0]["canonical_outcome"]) == (None, "infra_error")
    assert records[0]["canonical_error_class"] == "TimeoutError"
    assert records[0]["superseded_grade"] == 0.0
    assert reasons["infra_numeric"] == 1


def test_latest_provider_rejection_nulls_the_numeric_grade(tmp_path: Path) -> None:
    write_evidence(
        tmp_path,
        "shard",
        [
            {
                "key": "rejected",
                "trial": 0,
                "retry": 0,
                "evidence": {
                    "failure": {
                        "exception_type": "BadRequestError",
                        "operation": "model",
                        "provider_status_code": 400,
                    }
                },
            },
            {
                "key": "rejected",
                "trial": 0,
                "retry": 1,
                "evidence": {
                    "failure": {
                        "exception_type": "BadRequestError",
                        "operation": "model",
                        "provider_status_code": 400,
                    }
                },
            },
            {
                "key": "wrong-answer",
                "evidence": {"failure": None},
            },
            {
                "key": "context-overflow",
                "evidence": {
                    "failure": {
                        "exception_type": "BadRequestError",
                        "operation": "model",
                        "provider_status_code": 400,
                    }
                },
            },
        ],
    )
    rows = [
        candidate(tmp_path, "rejected", outcome="graded", grade=0.35),
        candidate(tmp_path, "wrong-answer", outcome="graded", grade=0.0),
        candidate(tmp_path, "context-overflow", outcome="submission_failure", grade=0.0),
    ]
    records, reasons = classify_candidates(rows, workers=1)
    by_key = {record["pool_task_key"]: record for record in records}
    assert set(by_key) == {"rejected", "context-overflow"}
    assert all(record["canonical_grade"] is None for record in records)
    assert all(record["canonical_outcome"] == "infra_error" for record in records)
    assert by_key["rejected"]["canonical_error_class"] == "BadRequestError"
    assert reasons["provider_transport"] == 2


def test_latest_attempt_failure_decides_the_row(tmp_path: Path) -> None:
    write_evidence(
        tmp_path,
        "shard",
        [
            {"key": "a", "trial": 0, "retry": 0, "evidence": {"failure": {"exception_type": "BadRequestError"}}},
            {"key": "a", "trial": 0, "retry": 1, "evidence": {"failure": None}},
        ],
    )
    path = tmp_path / "rollouts" / "shard.parquet"
    failures = read_latest_failures(str(path), "shard", {"a"})
    assert failures == {"a": None}
