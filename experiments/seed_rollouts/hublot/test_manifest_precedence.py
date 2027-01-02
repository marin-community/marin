# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for approved-manifest duplicate resolution in Hublot #155 store."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.seed_rollouts.hublot import store

KEYS = [
    "programgym_programgym_1648:gocarina--gocsv.0735908",
    "programgym_programgym_1648:jehiah--json2csv.0bd0bb4",
    "programgym_programgym_1648:mazznoer--colorgrad.146c700",
]
SOURCE = "ProgramGym/programgym-1648"
TEACHER = "inkling-2-small-h100"


def _write_rollout_parquet(
    path: Path,
    *,
    shard_id: str,
    grade: float | None,
    outcome: str,
    error_class: str | None = None,
    completion_tokens: int = 200,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(KEYS)
    tbl = pa.table(
        {
            "pool_task_key": pa.array(KEYS, type=pa.string()),
            "task_id": pa.array(KEYS, type=pa.string()),
            "source": pa.array([SOURCE] * n, type=pa.string()),
            "harness": pa.array(["pi"] * n, type=pa.string()),
            "shard_id": pa.array([shard_id] * n, type=pa.string()),
            "teacher_repo": pa.array([TEACHER] * n, type=pa.string()),
            "stop_reason": pa.array(["stop"] * n, type=pa.string()),
            "outcome": pa.array([outcome] * n, type=pa.string()),
            "grade": pa.array([grade] * n, type=pa.float64()),
            "error_class": pa.array([error_class] * n, type=pa.string()),
            "prompt_tokens": pa.array([100] * n, type=pa.int64()),
            "completion_tokens": pa.array([completion_tokens] * n, type=pa.int64()),
            "turns": pa.array([2] * n, type=pa.int64()),
            "wall_seconds": pa.array([10.0] * n, type=pa.float64()),
            "transcript": pa.array(
                ['[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]'] * n, type=pa.string()
            ),
        }
    )
    pq.write_table(tbl, path)


def _write_agentic_manifest(path: Path, shard_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(shard_ids)
    tbl = pa.table(
        {
            "shard_id": pa.array(shard_ids, type=pa.string()),
            "teacher": pa.array([TEACHER] * n, type=pa.string()),
            "source": pa.array([SOURCE] * n, type=pa.string()),
            "n_tasks": pa.array([len(KEYS)] * n, type=pa.int64()),
            "pass": pa.array([1] * n, type=pa.int64()),
            "queue_position": pa.array(list(range(n)), type=pa.int64()),
        }
    )
    pq.write_table(tbl, path)


def test_approved_manifest_beats_superseded_shard_and_survives_rewrite(tmp_path: Path) -> None:
    chat_root = tmp_path / "chat"
    ag_root = tmp_path / "agentic"
    db_path = tmp_path / "hublot.sqlite"

    old_sid = "v40-front-v40-programgym_programgym_1648__inkling-2-small-h100__001"
    approved_sid = "v47-repair-v40-front-v40-programgym_programgym_1648__inkling-2-small-h100__001"
    future_sid = "v63-native-programgym_programgym_1648__inkling-2-small-h100__001"

    approved_pq = ag_root / "rollouts" / f"{approved_sid}.parquet"
    old_pq = ag_root / "rollouts" / f"{old_sid}.parquet"
    future_pq = ag_root / "rollouts" / f"{future_sid}.parquet"

    _write_rollout_parquet(approved_pq, shard_id=approved_sid, grade=0.0, outcome="graded")
    _write_rollout_parquet(
        old_pq, shard_id=old_sid, grade=None, outcome="infra_error", error_class="MachineOperationFailed"
    )
    _write_rollout_parquet(future_pq, shard_id=future_sid, grade=1.0, outcome="graded")

    # Give the superseded v40 parquet a strictly NEWER mtime than the approved v47-repair parquet
    # to prove last-file-seen / mtime cannot override approved-manifest membership.
    now = time.time()
    os.utime(approved_pq, (now - 120, now - 120))
    os.utime(future_pq, (now - 60, now - 60))
    os.utime(old_pq, (now, now))

    _write_agentic_manifest(ag_root / "manifest.v62.parquet", [approved_sid])

    st = store.SeedRolloutStore(
        db_path=db_path,
        nonagentic_root=str(chat_root),
        agentic_root=str(ag_root),
        configure_s3=False,
    )
    st.refresh()

    # 1. Approved v47-repair wins over superseded v40 (even though v40 has newer mtime)
    #    and over unapproved v63 (even though v63 has a higher shard_id version prefix).
    with st._connect() as conn:
        rows = conn.execute(
            "SELECT pool_task_key, shard_id, grade, outcome FROM rollouts ORDER BY pool_task_key"
        ).fetchall()
        raw_count = conn.execute("SELECT COUNT(*) FROM rollout_rows").fetchone()[0]
    assert raw_count == 9, "All 3 shards' rows must be preserved in rollout_rows history"
    assert len(rows) == 3
    for r in rows:
        assert r["shard_id"] == approved_sid
        assert r["grade"] == 0.0
        assert r["outcome"] == "graded"

    # 2. Rewriting the superseded v40 parquet with an even newer mtime must NOT clobber approved v47-repair.
    _write_rollout_parquet(old_pq, shard_id=old_sid, grade=None, outcome="infra_error", error_class="RetryError")
    os.utime(old_pq, (now + 300, now + 300))
    st.refresh()
    with st._connect() as conn:
        rows = conn.execute("SELECT shard_id, grade FROM rollouts").fetchall()
    assert all(r["shard_id"] == approved_sid and r["grade"] == 0.0 for r in rows)

    # 3. Promoting v63 in manifest.v63.parquet switches the served rows without touching any parquet.
    _write_agentic_manifest(ag_root / "manifest.v63.parquet", [future_sid])
    st.refresh()
    with st._connect() as conn:
        rows = conn.execute("SELECT shard_id, grade, outcome FROM rollouts").fetchall()
    assert all(r["shard_id"] == future_sid and r["grade"] == 1.0 and r["outcome"] == "graded" for r in rows)


def test_same_manifest_prefers_higher_shard_revision(tmp_path: Path) -> None:
    chat_root = tmp_path / "chat"
    ag_root = tmp_path / "agentic"
    db_path = tmp_path / "hublot.sqlite"

    old_sid = "v40-front-v40-programgym_programgym_1648__inkling-2-small-h100__001"
    newer_sid = "v47-repair-v40-front-v40-programgym_programgym_1648__inkling-2-small-h100__001"

    _write_rollout_parquet(
        ag_root / "rollouts" / f"{old_sid}.parquet", shard_id=old_sid, grade=None, outcome="infra_error"
    )
    _write_rollout_parquet(
        ag_root / "rollouts" / f"{newer_sid}.parquet", shard_id=newer_sid, grade=0.0, outcome="graded"
    )
    _write_agentic_manifest(ag_root / "manifest.v62.parquet", [old_sid, newer_sid])

    st = store.SeedRolloutStore(
        db_path=db_path,
        nonagentic_root=str(chat_root),
        agentic_root=str(ag_root),
        configure_s3=False,
    )
    st.refresh()

    with st._connect() as conn:
        rows = conn.execute("SELECT shard_id, grade FROM rollouts").fetchall()
    assert len(rows) == 3
    assert all(r["shard_id"] == newer_sid and r["grade"] == 0.0 for r in rows)


def test_graded_queue_child_repairs_an_ungraded_canonical_parent(tmp_path: Path) -> None:
    agentic_root = tmp_path / "agentic"
    parent = "v47-programgym_programgym_1648__inkling-2-small-h100__001"
    child = f"{parent}--s001"
    parent_path = agentic_root / "rollouts" / f"{parent}.parquet"
    child_path = agentic_root / "rollouts" / f"{child}.parquet"
    _write_agentic_manifest(agentic_root / "manifest.v62.parquet", [parent])
    _write_rollout_parquet(parent_path, shard_id=parent, grade=None, outcome="infra_error")
    _write_rollout_parquet(child_path, shard_id=child, grade=1.0, outcome="graded")
    viewer_store = store.SeedRolloutStore(
        db_path=tmp_path / "hublot.sqlite",
        nonagentic_root=str(tmp_path / "chat"),
        agentic_root=str(agentic_root),
        configure_s3=False,
    )
    viewer_store.refresh()

    with viewer_store._connect() as connection:
        rows = connection.execute("SELECT shard_id, grade FROM rollouts").fetchall()
    assert [tuple(row) for row in rows] == [(child, 1.0)] * len(KEYS)

    _write_rollout_parquet(parent_path, shard_id=parent, grade=0.0, outcome="graded")
    viewer_store.refresh()

    with viewer_store._connect() as connection:
        rows = connection.execute("SELECT shard_id, grade FROM rollouts").fetchall()
    assert [tuple(row) for row in rows] == [(parent, 0.0)] * len(KEYS)


def test_agentic_recovery_child_repairs_exactly_absent_overlay_parent(tmp_path: Path) -> None:
    chat_root = tmp_path / "chat"
    agentic_root = tmp_path / "agentic"
    parent = "v55-vision-teacher-muse-w1-xlangai-cua-gym-04"
    child = f"{parent}--cua-office-9772f9e6ae40"
    parent_path = agentic_root / "rollouts" / f"{parent}.parquet"
    child_path = agentic_root / "rollouts" / f"{child}.parquet"
    _write_agentic_manifest(agentic_root / "manifest.v62.parquet", [parent])
    _write_rollout_parquet(parent_path, shard_id=parent, grade=0.0, outcome="graded")
    _write_rollout_parquet(child_path, shard_id=child, grade=0.0, outcome="graded")
    version = 1_700_000_000
    os.utime(parent_path, (version, version))
    release = "cua-grade-replay"
    directory = chat_root / "grade_overlays" / release
    directory.mkdir(parents=True)
    overlay_path = directory / "grades.parquet"
    overlay_rows = [
        {
            "source": SOURCE,
            "teacher": TEACHER,
            "shard_id": parent,
            "pool_task_key": key,
            "task_id": key,
            "mode": "agentic",
            "canonical_grade": None,
            "canonical_outcome": "infra_error",
            "canonical_error_class": "GradingInfraError",
            "superseded_grade": 0.0,
            "superseded_outcome": "graded",
            "current_base_grade": 0.0,
            "current_base_outcome": "graded",
            "current_stop_reason": "stop",
            "current_completion_tokens": 200,
            "current_parquet_path": str(parent_path),
            "current_parquet_mtime": version,
            "current_row_index": index,
            "match_status": "exact",
        }
        for index, key in enumerate(KEYS)
    ]
    pq.write_table(pa.Table.from_pylist(overlay_rows), overlay_path)
    (directory.parent / "current.json").write_text(
        json.dumps(
            {
                "release": release,
                "rows": len(overlay_rows),
                "sha256": hashlib.sha256(overlay_path.read_bytes()).hexdigest(),
            }
        )
    )
    st = store.SeedRolloutStore(
        db_path=tmp_path / "hublot.sqlite",
        nonagentic_root=str(chat_root),
        agentic_root=str(agentic_root),
        configure_s3=False,
    )
    st.refresh()
    with st._connect() as conn:
        rows = conn.execute(
            "SELECT shard_id, grade, outcome, grade_overlay_release FROM rollouts ORDER BY pool_task_key"
        ).fetchall()
        raw_count = conn.execute("SELECT COUNT(*) FROM rollout_rows WHERE shard_id = ?", (parent,)).fetchone()[0]
    assert len(rows) == len(KEYS)
    assert all(r["shard_id"] == child and r["grade"] == 0.0 and r["outcome"] == "graded" for r in rows)
    assert raw_count == len(KEYS)
    with st._connect() as conn:
        raw_parents = conn.execute(
            "SELECT grade, outcome, row_index FROM rollout_rows WHERE shard_id = ? ORDER BY row_index", (parent,)
        ).fetchall()
    assert [(r["grade"], r["outcome"], r["row_index"]) for r in raw_parents] == [
        (0.0, "graded", i) for i in range(len(KEYS))
    ]


def test_infra_only_pack_stays_in_history_without_entering_production(tmp_path: Path) -> None:
    root = tmp_path / "agentic"
    sid = "v62-programgym_programgym_1648__inkling-2-small-h100__001"
    pack = root / "rollouts" / f"{sid}.parquet"
    _write_agentic_manifest(root / "manifest.v62.parquet", [sid])
    superseded = "v50-other-programgym_programgym_1648__inkling-2-small-h100__001"
    _write_rollout_parquet(root / "rollouts" / f"{superseded}.parquet", shard_id=superseded, grade=0.0, outcome="graded")
    _write_rollout_parquet(
        pack, shard_id=sid, grade=None, outcome="infra_error", error_class="ConnectionError", completion_tokens=0
    )
    st = store.SeedRolloutStore(
        db_path=tmp_path / "hublot.sqlite",
        nonagentic_root=str(tmp_path / "chat"),
        agentic_root=str(root),
        configure_s3=False,
    )
    st.refresh()
    with st._connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM rollout_rows").fetchone()[0] == 2 * len(KEYS)
        assert conn.execute("SELECT COUNT(*) FROM rollouts").fetchone()[0] == 0

    _write_rollout_parquet(pack, shard_id=sid, grade=1.0, outcome="graded")
    os.utime(pack, (time.time() + 60, time.time() + 60))
    st.refresh()
    with st._connect() as conn:
        rows = conn.execute("SELECT grade, completion_tokens FROM rollouts").fetchall()
    assert [(row["grade"], row["completion_tokens"]) for row in rows] == [(1.0, 200)] * len(KEYS)


def test_shard_state_cache_tracks_reads_overwrites_and_removals(tmp_path, monkeypatch) -> None:
    ledger = tmp_path / "agentic" / "ledger"
    visible = {"state.json": "version-1"}
    actual = {"state.json": ("version-1", "running")}
    reads: list[str] = []

    def list_objects(path):
        if str(path) != str(ledger):
            return []
        return [{"name": str(ledger / name), "type": "file", "ETag": version} for name, version in visible.items()]

    def object_for(path):
        def read():
            name = Path(path).name
            reads.append(name)
            version, phase = actual[name]
            return SimpleNamespace(
                data=json.dumps({"shard_id": "fixture", "teacher": TEACHER, "state": phase}).encode(),
                version=version,
            )

        return SimpleNamespace(read=read)

    monkeypatch.setattr(store, "_listed_objects", list_objects)
    monkeypatch.setattr(store, "conditional_object", object_for)
    st = store.SeedRolloutStore(
        db_path=tmp_path / "hublot.sqlite",
        nonagentic_root=str(tmp_path / "chat"),
        agentic_root=str(tmp_path / "agentic"),
        configure_s3=False,
    )

    assert st._collect_shard_states()["fixture"]["state"] == "running"
    assert st._collect_shard_states()["fixture"]["state"] == "running"
    assert reads == ["state.json"]

    visible["state.json"] = "version-2"
    actual["state.json"] = ("version-3", "complete")
    assert st._collect_shard_states()["fixture"]["state"] == "complete"

    visible["state.json"] = "version-3"
    assert st._collect_shard_states()["fixture"]["state"] == "complete"
    assert reads == ["state.json", "state.json"]

    visible.clear()
    assert st._collect_shard_states() == {}
