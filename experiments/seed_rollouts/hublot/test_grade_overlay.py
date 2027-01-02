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


@pytest.mark.parametrize(("mode", "split_retry"), [("chat", False), ("agentic", False), ("chat", True)])
def test_overlay_keeps_attempt_identity(tmp_path: Path, mode: str, split_retry: bool) -> None:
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
    if split_retry:
        # The retry is a child of a distinct canonical shard that also assigns key a.
        second["match_status"] = "exact"
        pq.write_table(
            pa.table(
                {
                    "shard_id": ["shard", "second-parent"],
                    "teacher": [teacher, teacher],
                    "source": [source, source],
                    "task_keys": [["a", "b"], ["a"]],
                }
            ),
            chat / "shards.chat.graded.v97.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "task_id": ["a", "b"],
                    "pool_task_key": ["a", "b"],
                    "source": [source] * 2,
                    "teacher_repo": [teacher] * 2,
                    "outcome": ["graded"] * 2,
                    "grade": [0.75, 0.8],
                    "stop_reason": ["stop", "stop"],
                    "completion_tokens": [13, 14],
                }
            ),
            path.with_name("second-parent--slead1815.parquet"),
        )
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
    if split_retry:
        assert (first["shard_id"], first["grade"], first["outcome"]) == ("second-parent--slead1815", 0.75, "graded")
        assert (second["shard_id"], second["grade"], second["outcome"]) == ("shard", None, "infra_error")
    else:
        assert (first["grade"], first["outcome"]) == (None, "infra_error")
        assert first["superseded_grade"] == 1.0
        assert parse_grader_evidence(None, first)["original_grade"]["reward"] == 1.0
        assert (second["grade"], second["outcome"]) == (1.0, "graded")
    assert path.read_bytes() == original
    assert store.get_health()["grade_overlays"]["visible_regrades_by_source"] == {source: 1}


def test_length_stop_keeps_raw_grade_without_reward_for_all_teachers_and_modes(tmp_path: Path) -> None:
    chat = tmp_path / "chat"
    agentic = tmp_path / "agentic"
    teacher = "kimi-k3.1-pro-reap50-h100"
    for root in (chat, agentic):
        path = root / "rollouts" / "shard.parquet"
        path.parent.mkdir(parents=True)
        pq.write_table(
            pa.table(
                {
                    "task_id": ["length", "stopped", "no-grade", "other-teacher"],
                    "pool_task_key": ["length", "stopped", "no-grade", "other-teacher"],
                    "source": ["fixture"] * 4,
                    "teacher_repo": [teacher, teacher, teacher, "deepseek-v4.1-flash-1214"],
                    "outcome": ["graded", "graded", "unavailable", "graded"],
                    "grade": [1.0, 0.5, None, 1.0],
                    "stop_reason": ["length", "stop", "context_length", "max_tokens"],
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
        rows = {(row["mode"], row["task_id"]): dict(row) for row in conn.execute("SELECT * FROM rollouts")}
        raw_reward = conn.execute(
            "SELECT grade FROM rollout_rows WHERE mode = 'chat' AND task_id = 'length'"
        ).fetchone()[0]
    length = rows["chat", "length"]
    assert length["grade"] == 0.0
    assert raw_reward == 1.0
    assert parse_grader_evidence(None, length)["original_grade"]["reward"] == 1.0
    assert rows["chat", "stopped"]["grade"] == 0.5
    assert rows["chat", "no-grade"]["grade"] is None
    assert rows["chat", "other-teacher"]["grade"] == 0.0
    assert rows["agentic", "length"]["grade"] == 0.0
    assert rows["agentic", "other-teacher"]["grade"] == 0.0

    # Simulate an existing canonical index created before the policy, without changing any archive files.
    with store._connect() as conn:
        conn.execute("PRAGMA user_version = 0")
        conn.execute("UPDATE rollouts SET grade=1, length_stop_original_reward=NULL WHERE task_id='length'")
    store.refresh()
    with store._connect() as conn:
        rewards = list(conn.execute("SELECT grade, length_stop_original_reward FROM rollouts WHERE task_id='length'"))
    assert [tuple(row) for row in rewards] == [(0.0, 1.0), (0.0, 1.0)]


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


@pytest.mark.parametrize(
    ("source", "repaired_shard"),
    [
        ("nvidia/Nemotron-Math-Proofs-v3-RL", "math-proofs-atlas103-inkling-001"),
        ("nvidia/Nemotron-RL-SysBench-v1", "sysbench-atlas105-inkling-001"),
    ],
)
def test_repaired_judge_excludes_legacy_grades_from_canonical_scoring(
    tmp_path: Path, source: str, repaired_shard: str
) -> None:
    chat = tmp_path / "chat"
    path = chat / "rollouts"
    path.mkdir(parents=True)
    teacher = "inkling-2-small-h100"
    for shard_id, task, grade in (
        ("legacy-proof", "one", 1.0),
        ("legacy-only", "two", 1.0),
        (repaired_shard, "one", 0.0),
    ):
        pq.write_table(
            pa.table(
                {
                    "task_id": [task],
                    "pool_task_key": [task],
                    "source": [source],
                    "teacher_repo": [teacher],
                    "shard_id": [shard_id],
                    "outcome": ["graded"],
                    "grade": [grade],
                    "stop_reason": ["stop"],
                }
            ),
            path / f"{shard_id}.parquet",
        )
    store = SeedRolloutStore(
        db_path=tmp_path / "index.sqlite3",
        nonagentic_root=str(chat),
        agentic_root=str(tmp_path / "agentic"),
        configure_s3=False,
    )
    store.refresh()
    with store._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM rollout_rows").fetchone()[0] == 3
        assert tuple(db.execute("SELECT pool_task_key, grade FROM rollouts WHERE source=?", (source,)).fetchone()) == (
            "one",
            0.0,
        )
    (source_row,) = store.get_teacher_matrix(min_tasks=1)["sources"]
    assert source_row["cells"][teacher]["graded_tasks"] == 1
    assert source_row["cells"][teacher]["mean_reward"] == 0.0
