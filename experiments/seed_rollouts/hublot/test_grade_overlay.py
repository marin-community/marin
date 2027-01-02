# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for the per-attempt grade overlay."""

import hashlib
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.seed_rollouts.hublot.store import SeedRolloutStore, parse_grader_evidence


@pytest.mark.parametrize("mode", ["chat", "agentic"])
def test_overlay_fails_closed_and_does_not_regrade_a_different_response(tmp_path: Path, mode: str) -> None:
    chat = tmp_path / "chat"
    agentic = tmp_path / "agentic"
    path = (chat if mode == "chat" else agentic) / "rollouts" / "shard.parquet"
    path.parent.mkdir(parents=True)
    teacher = "glm-5.3-awq-int4"
    source = "example"
    pq.write_table(
        pa.table(
            {
                "task_id": ["a", "b"],
                "pool_task_key": ["a", "b"],
                "source": [source] * 2,
                "teacher_repo": [teacher] * 2,
                "outcome": ["graded"] * 2,
                "grade": [1.0, 1.0],
                "stop_reason": ["stop", "stop"],
                "completion_tokens": [10, 12],
            }
        ),
        path,
    )
    version = 1_700_000_000
    os.utime(path, (version, version))
    original = path.read_bytes()
    release = "atlas-v1"
    directory = chat / "grade_overlays" / release
    directory.mkdir(parents=True)
    overlay_path = directory / "grades.parquet"
    common = {
        "source": source,
        "teacher": teacher,
        "shard_id": "shard",
        "canonical_grade": None,
        "canonical_outcome": "infra_error",
        "canonical_error_class": "GradingInfraError",
        "superseded_grade": 1.0,
        "superseded_outcome": "graded",
        "current_base_grade": 1.0,
        "current_base_outcome": "graded",
        "current_stop_reason": "stop",
    }
    first = common | {"pool_task_key": "a", "task_id": "a", "current_completion_tokens": 10, "match_status": "exact"}
    second = common | {
        "pool_task_key": "b",
        "task_id": "b",
        "current_completion_tokens": 12,
        "match_status": "different_response",
    }
    if mode == "agentic":
        location = {
            "mode": "agentic",
            "current_parquet_path": str(path),
            "current_parquet_mtime": version,
            "current_row_index": 0,
        }
        first.update(location)
        second.update(location | {"match_status": "exact"})
    pq.write_table(pa.Table.from_pylist([first, second]), overlay_path)
    (directory.parent / "current.json").write_text(
        json.dumps({"release": release, "rows": 2, "sha256": hashlib.sha256(overlay_path.read_bytes()).hexdigest()})
    )
    store = SeedRolloutStore(
        db_path=tmp_path / "index.sqlite3",
        nonagentic_root=str(chat),
        agentic_root=str(agentic),
        configure_s3=False,
    )
    store.refresh()
    with store._connect() as conn:
        first, second = [dict(row) for row in conn.execute("SELECT * FROM rollouts ORDER BY pool_task_key")]
    assert (first["grade"], first["outcome"]) == (None, "infra_error")
    assert first["superseded_grade"] == 1.0
    assert parse_grader_evidence(None, first)["original_grade"]["reward"] == 1.0
    assert (second["grade"], second["outcome"]) == (1.0, "graded")
    assert path.read_bytes() == original
    assert store.get_health()["grade_overlays"]["visible_regrades_by_source"] == {source: 1}


def test_infra_outcome_with_a_numeric_grade_is_materialized_absent(tmp_path: Path) -> None:
    chat = tmp_path / "chat"
    agentic = tmp_path / "agentic"
    path = agentic / "rollouts" / "shard.parquet"
    path.parent.mkdir(parents=True)
    source = "Zhanli-Li/DataWorld-Train-2k-part1"
    teacher = "inkling-2-small-h100"
    pq.write_table(
        pa.table(
            {
                "task_id": ["a"],
                "pool_task_key": ["a"],
                "source": [source],
                "teacher_repo": [teacher],
                "shard_id": ["shard"],
                "harness": ["pi"],
                "outcome": ["infra_error"],
                "grade": [0.0],
                "error_class": ["TimeoutError"],
                "stop_reason": ["tool_calls"],
                "completion_tokens": [10],
            }
        ),
        path,
    )
    store = SeedRolloutStore(
        db_path=tmp_path / "index.sqlite3",
        nonagentic_root=str(chat),
        agentic_root=str(agentic),
        configure_s3=False,
    )
    store.refresh()
    with store._connect() as conn:
        (row,) = [dict(row) for row in conn.execute("SELECT * FROM rollouts")]
    assert (row["grade"], row["outcome"]) == (None, "infra_error")
    assert parse_grader_evidence(None, row)["reward"] is None
    assert parse_grader_evidence(None, {**row, "grade": 0.0})["reward"] is None
    matrix = store.get_teacher_matrix(min_tasks=1)
    cell = matrix["sources"][0]["cells"][teacher]
    assert (cell["graded_tasks"], cell["mean_reward"]) == (0, None)
