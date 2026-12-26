# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for finalized attempts written before a shard is packed."""

import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from evalrecords.rollout_attempts import ATTEMPTS_TABLE, RUN_OBJECT
from finestore.store import DataStore
from rigging.filesystem.storage_path import StoragePath

from experiments.seed_rollouts.hublot import store as store_module
from experiments.seed_rollouts.hublot.store import TEACHER_ORDER, SeedRolloutStore


def test_refresh_reads_both_roots_during_packed_writer_transaction(tmp_path: Path) -> None:
    chat_root, agentic_root = tmp_path / "chat", tmp_path / "agentic"
    store = SeedRolloutStore(
        db_path=tmp_path / "rollouts.sqlite3",
        nonagentic_root=str(chat_root),
        agentic_root=str(agentic_root),
        configure_s3=False,
    )
    for number, teacher in enumerate(TEACHER_ORDER):
        root = chat_root if number % 2 else agentic_root
        path = root / "archives" / f"{number:064x}"
        with DataStore(str(path)) as archive:
            archive.write_object(RUN_OBJECT, json.dumps({"config": {"model": {"name": f"teacher-{teacher}"}}}).encode())
            rows = archive.table(ATTEMPTS_TABLE, primary_key=("source_row", "trial", "retry", "phase"))
            rows.extend(
                [
                    {"source_row": "shard:0", "trial": 0, "retry": 0, "phase": "started"},
                    {"source_row": "shard:1", "trial": 0, "retry": 0, "phase": "finished"},
                ]
            )

    with closing(sqlite3.connect(store.db_path)) as packed:
        packed.execute("BEGIN IMMEDIATE")
        store.refresh_open_attempts()

    health = store.get_health()
    assert health["total_rollouts"] == 0
    assert health["index_lag"]["open_archive_scan"]["attempts_observed"] == len(TEACHER_ORDER)
    for teacher in TEACHER_ORDER:
        assert health["index_lag"]["open_attempts"][teacher]["samples"] == 1

    store.refresh_open_attempts()
    assert store.get_health()["index_lag"]["open_archive_scan"]["attempts_observed"] == 0


def test_list_precision_does_not_rescan_old_head_versions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chat_root = tmp_path / "chat"
    path = chat_root / "rollouts" / "shard.parquet"
    path.parent.mkdir(parents=True)
    store = SeedRolloutStore(
        db_path=tmp_path / "index.sqlite3",
        nonagentic_root=str(chat_root),
        agentic_root=str(tmp_path / "agentic"),
        configure_s3=False,
    )
    pq.write_table(pa.table({"task_id": ["one"], "pool_task_key": ["source:one"]}), path)
    whole_second = int(time.time())
    os.utime(path, (whole_second + 0.8, whole_second + 0.8))
    monkeypatch.setattr(
        store_module,
        "_list_parquet_versions",
        lambda directory: (
            [(StoragePath(str(path)), path.stat().st_size, path.stat().st_mtime)]
            if str(directory) == str(path.parent)
            else []
        ),
    )
    monkeypatch.setattr(store_module, "_file_stat", lambda _: (path.stat().st_size, float(whole_second)))
    assert store.refresh()["parquets_indexed_last"] == 1

    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute("UPDATE indexed_files SET mtime = ?, indexed_at = NULL", (whole_second,))
    assert store.refresh()["parquets_indexed_last"] == 0

    os.utime(path, (whole_second + 0.95, whole_second + 0.95))
    assert store.refresh()["parquets_indexed_last"] == 1
    assert store.refresh()["parquets_indexed_last"] == 0
