# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the per-source x per-teacher reward matrix endpoint and eligibility rules."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from experiments.seed_rollouts.hublot.hublot_viewer import create_app
from experiments.seed_rollouts.hublot.store import TEACHER_MATRIX_MIN_TASKS, SeedRolloutStore


def _make_store(tmp_path: Path) -> SeedRolloutStore:
    return SeedRolloutStore(
        db_path=tmp_path / "matrix.sqlite3",
        nonagentic_root=str(tmp_path / "chat"),
        agentic_root=str(tmp_path / "agentic"),
        configure_s3=False,
    )


def _insert_shard(
    store: SeedRolloutStore,
    *,
    shard_id: str,
    mode: str,
    teacher: str,
    source: str,
    n_tasks: int,
    in_manifest: int = 1,
) -> None:
    with store._connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO shards (
                shard_id, mode, teacher, source, state, in_manifest, manifest_version, n_tasks
            ) VALUES (?, ?, ?, ?, 'complete', ?, 1, ?)
            """,
            (shard_id, mode, teacher, source, in_manifest, n_tasks),
        )
        conn.commit()


def _insert_rollouts(
    store: SeedRolloutStore,
    rows: list[tuple[str, str, str, str, float | None]],
) -> None:
    """Insert (pool_task_key, teacher, mode, source, grade) tuples into rollouts."""
    with store._connect() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO rollouts (
                pool_task_key, teacher, mode, task_id, source, harness,
                shard_id, row_index, parquet_path, grade, outcome
            ) VALUES (?, ?, ?, ?, ?, ?, 's0', 0, 'p0.parquet', ?, ?)
            """,
            [
                (
                    key,
                    teacher,
                    mode,
                    key,
                    source,
                    "chat" if mode == "chat" else "pi",
                    grade,
                    "graded" if grade is not None else "ungraded",
                )
                for key, teacher, mode, source, grade in rows
            ],
        )
        conn.commit()


def test_default_eligibility_threshold_is_min_500_or_source_tasks(tmp_path: Path) -> None:
    assert TEACHER_MATRIX_MIN_TASKS == 500
    store = _make_store(tmp_path)
    large_src = "Nemotron:Nemotron-Cascade-2-RL-data/IF-RL"
    _insert_shard(
        store, shard_id="s_500_ds", mode="chat", teacher="deepseek-v4.1-flash-1214", source=large_src, n_tasks=1000
    )
    _insert_shard(store, shard_id="s_500_gm", mode="chat", teacher="glm-5.3-awq-int4", source=large_src, n_tasks=1000)
    rows: list[tuple[str, str, str, str, float | None]] = [
        (f"k:{i}", "deepseek-v4.1-flash-1214", "chat", large_src, 1.0 if i < 300 else 0.0) for i in range(500)
    ] + [(f"k:{i}", "glm-5.3-awq-int4", "chat", large_src, 1.0) for i in range(499)]
    _insert_rollouts(store, rows)

    mat = store.get_teacher_matrix()
    assert mat["min_tasks_cap"] == 500
    large = mat["sources"][0]
    assert large["threshold"] == 500
    assert large["cells"]["deepseek-v4.1-flash-1214"]["eligible"] is True
    assert large["cells"]["deepseek-v4.1-flash-1214"]["mean_reward"] == 0.6
    assert large["cells"]["glm-5.3-awq-int4"]["eligible"] is False
    assert large["cells"]["glm-5.3-awq-int4"]["graded_tasks"] == 499
    assert large["cells"]["glm-5.3-awq-int4"]["mean_reward"] is None


def test_preliminary_reward_distinguishes_zero_from_no_grade(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    source = "xlangai/CUA-Gym"
    teachers = ("deepseek-v4.1-flash-1214", "mistral-5-flash-preview", "inkling-2-small-h100")
    for teacher in teachers:
        _insert_shard(store, shard_id=teacher, mode="agentic", teacher=teacher, source=source, n_tasks=32)
    _insert_rollouts(
        store,
        [
            (f"key:{index}", teacher, "agentic", source, grade)
            for index, (teacher, grade) in enumerate(zip(teachers, (0.0, 0.7, None), strict=True))
        ],
    )

    (row,) = store.get_teacher_matrix()["sources"]
    zero, positive, missing = (row["cells"][teacher] for teacher in teachers)
    assert (zero["observed_mean_reward"], zero["graded_tasks"]) == (0.0, 1)
    assert (positive["observed_mean_reward"], positive["graded_tasks"]) == (0.7, 1)
    assert (missing["observed_mean_reward"], missing["graded_tasks"]) == (None, 0)
    assert row["eligible_teachers"] == 0
    assert row["spread"] is None
    assert row["best_teachers"] == []


def test_eligibility_cap_and_distinct_task_counting(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    large_src = "Nemotron:Nemotron-Cascade-2-RL-data/IF-RL"
    small_src = "ByteDance-Seed/BeyondAIME (fuzzed)"

    # Large source: 5,000 planned tasks -> threshold capped at min(2000, 5000) = 2000.
    _insert_shard(
        store, shard_id="s_l_ds", mode="chat", teacher="deepseek-v4.1-flash-1214", source=large_src, n_tasks=5000
    )
    _insert_shard(store, shard_id="s_l_gm", mode="chat", teacher="glm-5.3-awq-int4", source=large_src, n_tasks=5000)
    _insert_shard(
        store, shard_id="s_l_mi", mode="chat", teacher="mistral-5-flash-preview", source=large_src, n_tasks=5000
    )

    # Small source: 10 planned tasks -> threshold = min(2000, 10) = 10.
    _insert_shard(
        store, shard_id="s_s_ds", mode="agentic", teacher="deepseek-v4.1-flash-1214", source=small_src, n_tasks=10
    )
    _insert_shard(store, shard_id="s_s_gm", mode="agentic", teacher="glm-5.3-awq-int4", source=small_src, n_tasks=10)

    # Use min_tasks=20 to keep test fast while exercising both capped (5000 -> 20) and uncapped (10 -> 10).
    rows: list[tuple[str, str, str, str, float | None]] = []
    # DeepSeek on large_src: 20 distinct graded tasks (15 pass, 5 fail -> 0.75) -> ELIGIBLE
    for i in range(20):
        rows.append((f"l:{i}", "deepseek-v4.1-flash-1214", "chat", large_src, 1.0 if i < 15 else 0.0))
    # GLM on large_src: 19 distinct graded tasks + 1 ungraded -> INELIGIBLE (19 / 20)
    for i in range(19):
        rows.append((f"l:{i}", "glm-5.3-awq-int4", "chat", large_src, 1.0))
    rows.append(("l:19", "glm-5.3-awq-int4", "chat", large_src, None))
    # Mistral has 15 distinct keys across 30 chat and agentic rows, below the eligibility threshold.
    for i in range(15):
        rows.append((f"l:{i}", "mistral-5-flash-preview", "chat", large_src, 1.0))
        rows.append((f"l:{i}", "mistral-5-flash-preview", "agentic", large_src, 1.0))

    # Small source: DeepSeek has 10/10 graded (eligible), GLM has 9/10 graded (ineligible).
    for i in range(10):
        rows.append((f"s:{i}", "deepseek-v4.1-flash-1214", "agentic", small_src, 1.0 if i < 8 else 0.0))
    for i in range(9):
        rows.append((f"s:{i}", "glm-5.3-awq-int4", "agentic", small_src, 1.0))

    _insert_rollouts(store, rows)

    mat = store.get_teacher_matrix(min_tasks=20)
    by_src = {s["source"]: s for s in mat["sources"]}

    large = by_src[large_src]
    assert large["total_tasks"] == 5000
    assert large["threshold"] == 20
    assert large["cells"]["deepseek-v4.1-flash-1214"]["eligible"] is True
    assert large["cells"]["deepseek-v4.1-flash-1214"]["mean_reward"] == 0.75
    assert large["cells"]["glm-5.3-awq-int4"]["eligible"] is False
    assert large["cells"]["glm-5.3-awq-int4"]["graded_tasks"] == 19
    assert large["cells"]["glm-5.3-awq-int4"]["mean_reward"] is None
    assert large["cells"]["mistral-5-flash-preview"]["eligible"] is False
    assert large["cells"]["mistral-5-flash-preview"]["graded_tasks"] == 15
    assert large["cells"]["mistral-5-flash-preview"]["mean_reward"] is None

    small = by_src[small_src]
    assert small["total_tasks"] == 10
    assert small["threshold"] == 10
    assert small["cells"]["deepseek-v4.1-flash-1214"]["eligible"] is True
    assert small["cells"]["deepseek-v4.1-flash-1214"]["mean_reward"] == 0.8
    assert small["cells"]["glm-5.3-awq-int4"]["eligible"] is False
    assert small["cells"]["glm-5.3-awq-int4"]["graded_tasks"] == 9
    assert small["cells"]["glm-5.3-awq-int4"]["mean_reward"] is None


def test_continuous_reward_ci_area_spread_sort_and_retired_teacher(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    # Two sources in the same area ("Math & Formal Proofs") with different active spreads:
    # - Goedel v3: DeepSeek 0.90, Mistral 0.30 -> spread 0.60
    # - BeyondAIME: DeepSeek 0.50, Mistral 0.40, both retired teachers 1.00 -> active spread 0.10
    src_wide = "Goedel v3"
    src_narrow = "ByteDance-Seed/BeyondAIME (fuzzed)"
    src_science = "EnvCommons/ADME"

    for sid, t, s in (
        ("w1", "deepseek-v4.1-flash-1214", src_wide),
        ("w2", "mistral-5-flash-preview", src_wide),
        ("n1", "deepseek-v4.1-flash-1214", src_narrow),
        ("n2", "mistral-5-flash-preview", src_narrow),
        ("n3", "hy4-nvfp4-h100", src_narrow),
        ("n4", "glm-5.3-awq-int4", src_narrow),
        ("a1", "deepseek-v4.1-flash-1214", src_science),
    ):
        _insert_shard(store, shard_id=sid, mode="agentic", teacher=t, source=s, n_tasks=4)

    rows: list[tuple[str, str, str, str, float | None]] = []
    # Continuous rewards on ADME: [0.2, 0.4, 0.6, 0.8] -> mean 0.5, sample_var = 0.2/3, se = sqrt(0.2/12)
    for i, g in enumerate((0.2, 0.4, 0.6, 0.8)):
        rows.append((f"adme:{i}", "deepseek-v4.1-flash-1214", "chat", src_science, g))

    for i in range(4):
        rows.append((f"w:{i}", "deepseek-v4.1-flash-1214", "agentic", src_wide, 0.9))
        rows.append((f"w:{i}", "mistral-5-flash-preview", "agentic", src_wide, 0.3))
        rows.append((f"n:{i}", "deepseek-v4.1-flash-1214", "agentic", src_narrow, 0.5))
        rows.append((f"n:{i}", "mistral-5-flash-preview", "agentic", src_narrow, 0.4))
        rows.append((f"n:{i}", "hy4-nvfp4-h100", "agentic", src_narrow, 1.0))
        rows.append((f"n:{i}", "glm-5.3-awq-int4", "agentic", src_narrow, 1.0))

    _insert_rollouts(store, rows)

    mat = store.get_teacher_matrix(min_tasks=500)
    # Sort by area, then by descending spread within Math & Formal Proofs.
    ordered_sources = [s["source"] for s in mat["sources"]]
    assert ordered_sources == [src_wide, src_narrow, src_science]

    by_src = {s["source"]: s for s in mat["sources"]}
    assert by_src[src_wide]["spread"] == 0.6
    assert by_src[src_wide]["best_teachers"] == ["deepseek-v4.1-flash-1214"]

    # The matrix retains historical grades and computes active spread without retired teachers.
    narrow = by_src[src_narrow]
    assert narrow["cells"]["hy4-nvfp4-h100"]["eligible"] is True
    assert narrow["cells"]["hy4-nvfp4-h100"]["mean_reward"] == 1.0
    assert narrow["spread"] == 0.1
    assert narrow["best_teachers"] == ["deepseek-v4.1-flash-1214"]
    hy4_meta = next(t for t in mat["teachers"] if t["teacher"] == "hy4-nvfp4-h100")
    assert hy4_meta["retired"] is True
    assert narrow["cells"]["glm-5.3-awq-int4"]["mean_reward"] == 1.0
    glm_meta = next(t for t in mat["teachers"] if t["teacher"] == "glm-5.3-awq-int4")
    assert glm_meta["retired"] is True

    # Verify exact 95% CI on ADME continuous rewards
    adme_cell = by_src[src_science]["cells"]["deepseek-v4.1-flash-1214"]
    expected_se = math.sqrt((0.2 / 3.0) / 4.0)
    expected_half = round(1.96 * expected_se, 4)
    assert adme_cell["mean_reward"] == 0.5
    assert adme_cell["ci_half"] == expected_half
    assert adme_cell["ci_low"] == round(0.5 - expected_half, 4)
    assert adme_cell["ci_high"] == round(0.5 + expected_half, 4)


def test_matrix_cell_and_watermark_share_a_refresh_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _make_store(tmp_path)
    source = "fixture"
    teacher = "deepseek-v4.1-flash-1214"
    _insert_shard(store, shard_id="s0", mode="chat", teacher=teacher, source=source, n_tasks=3)
    _insert_rollouts(store, [("first", teacher, "chat", source, 0.0)])
    connect = store._connect
    with connect() as writer:
        writer.execute("INSERT INTO checklist_archive_read VALUES (1, 100, 1)")

    def publish_next_snapshot(statement: str) -> None:
        if "WITH task_grades" not in statement:
            return
        with connect() as writer:
            writer.execute(
                """
                INSERT INTO rollouts (
                    pool_task_key, teacher, mode, task_id, source, harness,
                    shard_id, row_index, parquet_path, grade, outcome
                ) VALUES ('second', ?, 'chat', 'second', ?, 'chat', 's0', 1, 'p1.parquet', 1, 'graded')
                """,
                (teacher, source),
            )
            writer.execute("UPDATE checklist_archive_read SET read_at = 200 WHERE singleton = 1")

    def connect_with_refresh() -> sqlite3.Connection:
        conn = connect()
        conn.set_trace_callback(publish_next_snapshot)
        return conn

    client = TestClient(create_app(store, tmp_path))
    with monkeypatch.context() as race:
        race.setattr(store, "_connect", connect_with_refresh)
        before = client.get("/api/teacher-matrix").json()
    after = client.get("/api/teacher-matrix").json()

    old = before["sources"][0]["cells"][teacher]
    new = after["sources"][0]["cells"][teacher]
    assert (before["as_of"], old["graded_tasks"], old["observed_mean_reward"]) == ("1970-01-01T00:01:40+00:00", 1, 0.0)
    assert (after["as_of"], new["graded_tasks"], new["observed_mean_reward"]) == ("1970-01-01T00:03:20+00:00", 2, 0.5)
