# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi.testclient import TestClient
from iris.resources.state import JobState
from marin.rollouts.shard_queue import TeacherQueue

from experiments.seed_rollouts.hublot import checklist
from experiments.seed_rollouts.hublot.hublot_viewer import create_app
from experiments.seed_rollouts.hublot.reconcile_checklist import reconcile
from experiments.seed_rollouts.hublot.store import SeedRolloutStore

TEACHER = "inkling-2-small-h100"
OPENMED = "OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B"
ATLAS_SFT = "Convence/Rust-Coder"


def test_display_reconciles_canonical_assignments_receipts_and_archive(tmp_path: Path, monkeypatch) -> None:
    agentic, chat, log = (tmp_path / name for name in ("agentic", "chat", "log"))
    for directory in (agentic, chat, log / "feeder"):
        directory.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "shard_id": ["openmed", "datakit", "chat-parent"],
                "teacher": [TEACHER] * 3,
                "source": [OPENMED, ATLAS_SFT, "work"],
                "task_keys": [["held"], ["sft"], ["chat-key"]],
            }
        ),
        chat / "shards.chat.graded.v97.parquet",
    )
    parents = [
        {"shard_id": "split-parent", "teacher": TEACHER, "source": "work", "task_keys": ["a", "b"]},
        {"shard_id": "missing-key", "teacher": TEACHER, "source": "work", "task_keys": ["c", "d"]},
        {"shard_id": "imported-partial", "teacher": TEACHER, "source": "work", "task_keys": ["e"]},
        {"shard_id": "unstarted", "teacher": TEACHER, "source": "work", "task_keys": ["f"]},
    ]
    pq.write_table(
        pa.Table.from_pylist([*parents, {**parents[-1], "shard_id": "retired", "teacher": "glm-5.3-awq-int4"}]),
        agentic / "manifest.v96.parquet",
    )
    landed = tmp_path / "imported"
    landed.mkdir()
    (landed / "imported-partial.parquet").touch()
    queue_root = str(tmp_path / "queue-root")
    queue = TeacherQueue(queue_root, TEACHER)
    queue.publish(
        [*parents, {**parents[1], "shard_id": "split-retry", "task_keys": ["d"]}],
        release="fixture",
        source="work",
        completed_root=str(landed),
    )
    queue.request_archive_resume("imported-partial")
    claimed = queue.claim_next(owner="test", eligible=lambda entry: entry.shard_id == "split-retry")
    assert claimed is not None
    pinned = {
        "log_root": str(log),
        "queue_root": queue_root,
        "feeder": {"queues": {"inkling": {"queue": TEACHER}}, "routes": []},
    }
    fleet = log / "feeder/fleet.json"
    fleet.write_text(json.dumps(pinned))
    monkeypatch.setattr(checklist, "FLEET_FILE", fleet)
    (agentic / "ledger").mkdir()
    (agentic / "ledger/missing-key.json").write_text(
        json.dumps({"shard_id": "missing-key", "state": "complete", "teacher": TEACHER, "source": "work"})
    )
    (agentic / "ledger/imported-partial.json").write_text(
        json.dumps({"shard_id": "imported-partial", "state": "complete", "teacher": TEACHER, "source": "work"})
    )
    (agentic / "ledger/unstarted.json").write_text(
        json.dumps({"shard_id": "unstarted", "state": "complete", "teacher": TEACHER, "source": "work"})
    )
    child = "chat-parent--chat97-f344cb2d71de--s007"
    slot = chat / "state" / "split-slot"
    slot.mkdir(parents=True)
    (slot / f"{child}.json").write_text(
        json.dumps({"shard_id": child, "teacher": TEACHER, "state": "running", "root": "/fixture/chat-job"})
    )
    fake_client = SimpleNamespace(
        job_state=lambda job: JobState.RUNNING if str(job) == "/fixture/chat-job" else JobState.SUCCEEDED
    )
    monkeypatch.setattr(checklist, "iris_ctx", lambda: SimpleNamespace(client=fake_client))

    store = SeedRolloutStore(
        db_path=tmp_path / "index.sqlite3", agentic_root=str(agentic), nonagentic_root=str(chat), configure_s3=False
    )
    with store._connect() as db:
        db.execute("INSERT INTO checklist_archive_read VALUES (1, ?, 1)", (time.time(),))
        db.executemany(
            """INSERT INTO shards (shard_id,mode,teacher,source,state,n_tasks,in_manifest)
               VALUES (?, 'chat', ?, ?, 'not_started', 1, 1)""",
            [("openmed", TEACHER, OPENMED), ("datakit", TEACHER, ATLAS_SFT), ("chat-parent", TEACHER, "work")],
        )
        db.executemany(
            """
            INSERT INTO rollouts (pool_task_key, teacher, mode, shard_id, task_id, source, harness, parquet_path,
                                  row_index, grade, outcome)
            VALUES (?, ?, 'agentic', ?, 'task', 'work', 'pi', 'fixture.parquet', ?, ?, ?)
            """,
            [
                ("a", TEACHER, "child-1", 0, 1.0, "graded"),
                ("b", TEACHER, "child-2", 1, 0.0, "graded"),
                ("c", TEACHER, "missing-key", 2, 1.0, "graded"),
                ("e", TEACHER, "imported-partial", 3, None, "graded"),
                ("f", TEACHER, "unstarted", 4, None, "invalid_task"),
            ],
        )
        db.executemany(
            """INSERT INTO shards (shard_id,mode,teacher,source,state,n_tasks,in_manifest,manifest_version)
               VALUES (?, 'agentic', ?, 'work', ?, 1, 1, 96)""",
            [
                ("split-parent", TEACHER, "partial"),
                ("missing-key", TEACHER, "partial"),
                ("imported-partial", TEACHER, "running"),
                ("unstarted", TEACHER, "complete"),
            ],
        )
    store._status.last_refresh_at = "2027-01-02T08:00:00+00:00"
    view = checklist.Checklist(store)
    try:
        view._view = view.read_source()
        assert view._view is not None
        assert view._view.shards == {
            "split-parent": checklist.ShardStatus(TEACHER, "agentic", "work", "finished", False),
            "missing-key": checklist.ShardStatus(TEACHER, "agentic", "work", "partial", True),
            "imported-partial": checklist.ShardStatus(TEACHER, "agentic", "work", "partial", False),
            "unstarted": checklist.ShardStatus(TEACHER, "agentic", "work", "unstarted", False),
            "openmed": checklist.ShardStatus(TEACHER, "chat", OPENMED, "excluded", False),
            "datakit": checklist.ShardStatus(TEACHER, "chat", ATLAS_SFT, "excluded", False),
            "chat-parent": checklist.ShardStatus(TEACHER, "chat", "work", "unstarted", True),
        }
        client = TestClient(create_app(store, tmp_path / "dist", checklist=view))
        presented = client.get("/api/checklist?include_shards=true").json()
        reference = client.get("/api/checklist/source").json()
        work_list = f"/api/claimable-agentic-shards?teacher={TEACHER}&manifest_version=96"
        live_work = client.get(work_list).json()
        assert [(row["shard_id"], row["state"]) for row in live_work["shards"]] == [
            ("imported-partial", "partial"),
            ("missing-key", "partial"),
            ("unstarted", "not_started"),
        ]
        assert presented["totals"] == {
            "finished": 1,
            "partial": 2,
            "unstarted": 2,
            "remaining": 4,
            "excluded": 2,
            "leased": 2,
            "total": 7,
        }
        assert reconcile(presented, reference)["mismatches"] == 0
        assert not reconcile(presented, reference)["alert"]
        corrupted = {**presented, "totals": {**presented["totals"], "finished": 0}}
        assert reconcile(corrupted, reference)["alert"]
        assert client.get("/api/checklist?mode=chat").json()["totals"]["excluded"] == 2
        matrix = client.get("/api/teacher-matrix").json()
        assert matrix["atlas_revision"] == 77
        assert [row["source"] for row in matrix["sources"]] == ["work"]
        assert {row["source"]: row["excluded_shards"] for row in matrix["excluded_sft_only"]} == {
            OPENMED: 1,
            ATLAS_SFT: 1,
        }

        previous = view._view
        view._view = replace(previous, queue_at=time.time() - checklist.STALE_AFTER - 1)
        assert client.get("/api/checklist").json() == {"status": "stale", "source": checklist.COUNT_SOURCE}
        assert client.get(work_list).status_code == 503
        view._view = previous
        fleet.unlink()
        assert client.get("/api/checklist/source").json()["status"] == "stale"
        assert "totals" not in client.get("/api/checklist").json()
        view._view = previous
        with store._connect() as db:
            db.execute("UPDATE checklist_archive_read SET readable = 0")
        assert "totals" not in client.get("/api/checklist").json()
    finally:
        claimed.lease.release()
