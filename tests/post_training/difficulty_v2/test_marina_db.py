# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for MarinaDifficultyDb enforcing Marina's single-statement HTTP SQL contract."""

import asyncio
import json
import re
import sqlite3
import sys
import threading
import types
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from finestore.rl.difficulty import DifficultyGap
from sqlalchemy import create_engine, insert, select, text
from sqlalchemy.dialects.postgresql import dialect as postgres_dialect
from taskcompendium.models import TaskSpec
from taskcompendium.task_key import TaskKey

from experiments.post_training.atlas_v2.db import SEAL_LOADS, open_atlas_db
from experiments.post_training.atlas_v2.db import TABLES as ATLAS_TABLES
from experiments.post_training.atlas_v2.models import TASKCOMPENDIUM_SPEC_KEY, GraderType, LockHeldError, sha256_bytes
from experiments.post_training.atlas_v2.models import TaskSpec as AtlasTask
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from experiments.post_training.difficulty_v2.db import DifficultyDb
from experiments.post_training.difficulty_v2.import_seal import import_seal, read_frozen_seal
from experiments.post_training.difficulty_v2.marina_db import MarinaDifficultyDb, parse_marina_dsn
from experiments.post_training.difficulty_v2.models import CellSelection, Trial, TrialStatus
from experiments.post_training.difficulty_v2.run_trials import TrialExecution, run_trials
from experiments.post_training.difficulty_v2.sample_panel import read_tasks, sample_panel
from experiments.post_training.difficulty_v2.seal import seal
from experiments.post_training.difficulty_v2.status import aggregate_cells, status

ALLOWED_MARINA_COMMANDS = {
    "ALTER",
    "COMMENT",
    "CREATE",
    "DELETE",
    "DROP",
    "INSERT",
    "SELECT",
    "TRUNCATE",
    "UPDATE",
    "WITH",
}
_JSONB_COLUMNS = {"task_keys_json", "cell"}


class StrictMarinaSimulator:
    """Emulates Marina's /a/<applet_id>/query endpoint over SQLite with strict contract checks."""

    def __init__(self, db_path: Path) -> None:
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self.recorded_sql: list[str] = []

    def close(self) -> None:
        self._conn.close()

    def __call__(self, sql: str, parameters: dict[str, Any]) -> dict[str, Any]:
        statement = sql.strip()
        assert statement, "empty SQL statement"
        assert ";" not in statement.rstrip(";"), f"multi-statement SQL rejected by Marina: {statement}"
        match = re.match(r"[A-Za-z]+", statement)
        assert (
            match is not None and match.group(0).upper() in ALLOWED_MARINA_COMMANDS
        ), f"disallowed Marina SQL command: {statement}"
        command = match.group(0).upper()
        if command == "WITH":
            assert not re.search(
                r"\b(INSERT|UPDATE|DELETE)\b", statement, re.IGNORECASE
            ), f"data-modifying WITH is rejected by Marina HTTP /query: {statement}"
        assert not re.search(
            r"\bRETURNING\b", statement, re.IGNORECASE
        ), f"RETURNING is rejected by Marina HTTP /query: {statement}"
        # Verify Marina's server-side sqlalchemy.text(sql) recognizes every bind parameter.
        compiled_pg = text(statement).compile(dialect=postgres_dialect())
        assert set(compiled_pg.params) == set(
            parameters
        ), f"Marina text() param mismatch: parsed={set(compiled_pg.params)} passed={set(parameters)} sql={statement}"
        self.recorded_sql.append(statement)

        # Normalize PostgreSQL DDL/locking clauses to SQLite equivalents for in-process simulation.
        sqlite_sql = re.sub(r"\bTIMESTAMP WITH TIME ZONE\b", "TEXT", statement)
        sqlite_sql = re.sub(r"\bDOUBLE PRECISION\b", "REAL", sqlite_sql)
        sqlite_sql = re.sub(r"\bJSONB\b", "TEXT", sqlite_sql)
        sqlite_sql = re.sub(r"\s+FOR\s+SHARE\b", "", sqlite_sql, flags=re.IGNORECASE)

        with self._lock:
            cursor = self._conn.execute(sqlite_sql, parameters)
            self._conn.commit()
            if command in {"SELECT", "WITH"}:
                columns = [desc[0] for desc in cursor.description or ()]
                rows = []
                for raw in cursor.fetchall():
                    row: dict[str, Any] = {}
                    for col in columns:
                        val = raw[col]
                        if col in _JSONB_COLUMNS and isinstance(val, str):
                            val = json.loads(val)
                        row[col] = val
                    rows.append(row)
                return {"columns": columns, "rows": rows, "row_count": len(rows)}
            return {"columns": [], "rows": [], "row_count": cursor.rowcount}


def _seed_atlas_population(db_path: Path, store: LocalObjectStore, tasks: list[TaskSpec]) -> str:
    open_atlas_db(str(db_path))
    rows = [
        AtlasTask(
            task_id=task.id,
            prompt="prompt",
            grader_type=GraderType.RULE_BASED,
            grader_config={TASKCOMPENDIUM_SPEC_KEY: task.model_dump(mode="json")},
        ).to_row()
        for task in tasks
    ]
    uri, sha = store.write_parquet_immutable("s3://regional/final/source-a.parquet", rows)
    load_id = "load-marina-1"
    now = datetime(2026, 12, 7, tzinfo=UTC).isoformat()
    eng = create_engine(f"sqlite:///{db_path}")
    with eng.begin() as conn:
        conn.execute(
            insert(ATLAS_TABLES["loads"]).values(
                load_id=load_id,
                main_commit_sha="a" * 40,
                run_id="run-1",
                available_sources=1,
                pending_sources=0,
                excluded_sources=0,
                deprecated_sources=0,
                total_tasks=len(tasks),
                open_action_items_json="[]",
                created_at=now,
            )
        )
        conn.execute(
            insert(ATLAS_TABLES["current"]).values(
                singleton_id=1,
                load_id=load_id,
                previous_load_id=None,
                flipped_by_run_id="run-1",
                updated_at=now,
            )
        )
        conn.execute(
            insert(ATLAS_TABLES["load_sources"]).values(
                load_id=load_id,
                source_id="source-a",
                status="Available",
                final_tasks_uri=uri,
                final_tasks_sha256=sha,
                final_task_count=len(tasks),
                receipts_json="{}",
            )
        )
    eng.dispose()
    return load_id


def test_parse_marina_dsn_and_open_dispatch(monkeypatch):
    applet_id, url = parse_marina_dsn("marina://c9742a15-fb46-4d56-bc88-aa916351ebd3?url=https://marina.example")
    assert applet_id == "c9742a15-fb46-4d56-bc88-aa916351ebd3"
    assert url == "https://marina.example"
    with pytest.raises(ValueError, match="missing an applet UUID"):
        parse_marina_dsn("marina://")

    captured: list[tuple[str, str]] = []

    def fake_applet_query(service_url: str, app_id: str):
        captured.append((service_url, app_id))
        return lambda _sql, _params: {"columns": [], "rows": [], "row_count": 0}

    fake_marina = types.ModuleType("marina")
    fake_client = types.ModuleType("marina.client")
    fake_client.DEFAULT_MARINA_URL = "https://marina.default"  # type: ignore[attr-defined]
    fake_client.applet_query = fake_applet_query  # type: ignore[attr-defined]
    fake_marina.client = fake_client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "marina", fake_marina)
    monkeypatch.setitem(sys.modules, "marina.client", fake_client)

    db = DifficultyDb.open("marina://c9742a15-fb46-4d56-bc88-aa916351ebd3?url=https://marina.example")
    assert isinstance(db, MarinaDifficultyDb)
    assert captured == [("https://marina.example", "c9742a15-fb46-4d56-bc88-aa916351ebd3")]


def test_marina_difficulty_db_end_to_end_single_statement_contract(tmp_path: Path, store, tasks, solver):
    db_path = tmp_path / "marina_sim.db"
    load_id = _seed_atlas_population(db_path, store, tasks)
    now_box = [datetime(2026, 12, 7, 12, 0, tzinfo=UTC)]
    sim = StrictMarinaSimulator(db_path)
    try:
        db = MarinaDifficultyDb(sim, now=lambda: now_box[0])
        db.ensure_schema()
        # Idempotent second ensure_schema call must also succeed cleanly.
        db.ensure_schema()

        panels = sample_panel(db, store, sample_size=2, seed=0)
        assert len(panels) == 1
        panel = panels[0]

        # Contending lease must raise LockHeldError without using RETURNING.
        with db.cell_lease(panel.panel_id, solver, "run-owner-1", "iris-1", 600):
            with pytest.raises(LockHeldError):
                with db.cell_lease(panel.panel_id, solver, "run-owner-2", "iris-2", 600):
                    pass

        with db.engine.connect() as conn:
            pin = db.sources(conn, load_id)[0]
        loaded_tasks = read_tasks(store, pin)

        async def execute(_task):
            return TrialExecution(TrialStatus.SCORED, 1.0, None, {"grade": {"status": "graded"}}, 12, 4)

        written = asyncio.run(
            run_trials(
                db,
                store,
                panel_id=panel.panel_id,
                config=solver,
                tasks=loaded_tasks,
                execute=execute,
                trace_root="s3://regional/traces",
                iris_job_id="iris-marina-1",
                concurrency=2,
            )
        )
        assert written == 4

        # A mismatched solver must release the lease immediately rather than holding it for the full TTL.
        with pytest.raises(ValueError, match="Solver configuration changed"):
            with db.cell_lease(panel.panel_id, replace(solver, temperature=0.5), "run-mismatch", "iris-2", 600):
                pass
        with db.cell_lease(panel.panel_id, solver, "run-after-mismatch", "iris-3", 600):
            pass

        now_box[0] = now_box[0] + timedelta(minutes=5)
        selection = CellSelection((solver,), sample_size=2)
        report = status(db, selection=selection, since="24h")
        assert report["load_id"] == load_id
        assert report["cells"][0]["state"] == "MEASURED"
        assert report["cells"][0]["pass_rate"] == 1.0

        sealed = seal(db, store, selection=selection, manifest_root="s3://regional/manifests")
        assert sealed["load_id"] == load_id

        # Frozen import and historical sealing must also run cleanly without RETURNING or string timestamps.
        frozen_dir = tmp_path / "frozen"
        frozen_dir.mkdir()
        attempt_row = {
            "outcome": "scored",
            "attempt_id": "frozen-attempt-1",
            "source_id": "source-a",
            "task_id": "task-0",
            "task_sha256": sha256_bytes(b"task-0"),
            "solver": "small",
            "solver_protocol_id": "atlas-difficulty-v3",
            "registry_revision": "r1",
            "queue_sha256": None,
            "reward": 1.0,
            "recorded_at": "2026-12-01T00:00:00Z",
        }
        payload = (json.dumps(attempt_row) + "\n").encode()
        (frozen_dir / "attempts.jsonl").write_bytes(payload)
        manifest_raw = json.dumps(
            {
                "schema_version": 1,
                "snapshot_id": "d" * 64,
                "sealed_at": "2026-12-05T00:00:00Z",
                "files": {"attempts.jsonl": {"bytes": len(payload), "sha256": sha256_bytes(payload)}},
                "summary": {"outcomes": {"scored": 1}},
            }
        ).encode()
        manifest_path = frozen_dir / "manifest.json"
        manifest_path.write_bytes(manifest_raw)
        frozen = read_frozen_seal(str(manifest_path), expected_sha256=sha256_bytes(manifest_raw))

        def query_with_competing_import(sql, parameters):
            if sql.startswith("INSERT INTO atlas_difficulty_seal_imports"):
                assert import_seal(db, frozen)["inserted_outcomes"] == 1
            return sim(sql, parameters)

        competing_db = MarinaDifficultyDb(query_with_competing_import, now=db.now)
        conflicting_frozen = replace(frozen, manifest_uri=f"{frozen.manifest_uri}.conflict")
        with pytest.raises(ValueError, match="Frozen import receipt conflicts"):
            import_seal(competing_db, conflicting_frozen)
        assert import_seal(db, frozen)["inserted_outcomes"] == 0
        frozen_sealed = seal(
            db, store, import_snapshot_id=frozen.manifest.snapshot_id, manifest_root="s3://regional/history"
        )
        assert frozen_sealed["import_snapshot_id"] == frozen.manifest.snapshot_id
        with db.engine.connect() as conn:
            assert conn.execute(select(SEAL_LOADS.c.snapshot_id)).scalar_one() == sealed["snapshot_id"]
        assert len(sim.recorded_sql) > 10
    finally:
        sim.close()


def test_marina_stale_seal_cannot_replace_concurrent_binding(tmp_path: Path, store, tasks, solver, monkeypatch):
    db_path = tmp_path / "marina_seal.db"
    load_id = _seed_atlas_population(db_path, store, tasks)
    sim = StrictMarinaSimulator(db_path)
    try:
        db = MarinaDifficultyDb(sim)
        db.ensure_schema()
        manifest_root = "s3://regional/seals"
        selection = CellSelection((solver,))
        seal(db, store, selection=selection, manifest_root=manifest_root)
        original_write = store.write_json_immutable
        expanded_selection = CellSelection((solver, replace(solver, solver_id="other")))

        def write_after_concurrent_publication(uri, payload):
            monkeypatch.setattr(store, "write_json_immutable", original_write)
            seal(db, store, selection=expanded_selection, manifest_root=manifest_root)
            return original_write(uri, payload)

        monkeypatch.setattr(store, "write_json_immutable", write_after_concurrent_publication)
        with pytest.raises(ValueError, match="Seal binding changed during publication"):
            seal(db, store, selection=selection, manifest_root=manifest_root)

        with db.engine.connect() as conn:
            bound = conn.execute(select(SEAL_LOADS.c.snapshot_id).where(SEAL_LOADS.c.load_id == load_id)).scalar_one()
        expanded = seal(db, store, selection=expanded_selection, manifest_root=manifest_root)
        assert bound == expanded["snapshot_id"]
    finally:
        sim.close()


def test_marina_write_trial_fences_stale_worker_after_lease_steal(tmp_path: Path, store, tasks, solver):
    """A worker that stalls between lease renewal and trial upsert must not write after losing the cell."""
    db_path = tmp_path / "marina_fence.db"
    _seed_atlas_population(db_path, store, tasks)
    now_box = [datetime(2026, 12, 7, 12, 0, tzinfo=UTC)]
    sim = StrictMarinaSimulator(db_path)
    steal_armed = False

    def intercepting_query(sql: str, parameters: dict[str, Any]) -> dict[str, Any]:
        nonlocal steal_armed
        result = sim(sql, parameters)
        # Immediately after the stale worker's lease renewal commits, expire its lease and let worker-2 acquire it.
        if steal_armed and sql.lstrip().upper().startswith("UPDATE ATLAS_DIFFICULTY_CELL_LOCKS"):
            steal_armed = False
            now_box[0] = now_box[0] + timedelta(seconds=120)
            sim(
                "UPDATE atlas_difficulty_cell_locks SET run_id = :new_owner, lease_expires_at = :new_exp "
                "WHERE panel_id = :panel_id AND solver_id = :solver_id",
                {
                    "new_owner": "run-replacement",
                    "new_exp": (now_box[0] + timedelta(seconds=600)).isoformat(),
                    "panel_id": parameters["panel_id_1"],
                    "solver_id": parameters["solver_id_1"],
                },
            )
        return result

    try:
        db = MarinaDifficultyDb(intercepting_query, now=lambda: now_box[0])
        db.ensure_schema()
        panel = sample_panel(db, store, sample_size=2, seed=0)[0]
        task_key = panel.task_keys[0]

        stale_trial = Trial(
            panel_id=panel.panel_id,
            task_key=task_key,
            solver_id=solver.solver_id,
            solver_fingerprint=solver.fingerprint,
            attempt_idx=0,
            status=TrialStatus.SCORED,
            reward=0.0,
            gap_reason=None,
            trace_uri="s3://regional/traces/stale.json",
            trace_sha256="a" * 64,
            prompt_tokens=10,
            completion_tokens=5,
            latency_ms=100,
        )
        with db.cell_lease(panel.panel_id, solver, "run-stale", "iris-stale", 60) as lease:
            steal_armed = True
            with pytest.raises(LockHeldError, match="Cell lease expired or changed owners"):
                db.write_trial(lease, stale_trial, ttl=60)

        # No stale row may have been written to atlas_difficulty_trials.
        rows = sim("SELECT status, reward FROM atlas_difficulty_trials", {})["rows"]
        assert rows == []

        # Replacement owner writes an infra_error, then replaces it with scored, then idempotently re-writes scored.
        now_box[0] = now_box[0] + timedelta(seconds=700)
        with db.cell_lease(panel.panel_id, solver, "run-fresh", "iris-fresh", 600) as fresh_lease:
            infra_trial = replace(
                stale_trial,
                status=TrialStatus.INFRA_ERROR,
                reward=None,
                gap_reason=DifficultyGap.PROVIDER_CAPACITY_WAIT,
            )
            db.write_trial(fresh_lease, infra_trial, ttl=600)
            scored_trial = replace(stale_trial, reward=1.0)
            db.write_trial(fresh_lease, scored_trial, ttl=600)
            # Duplicate write of an already-scored trial while holding the lease succeeds without overwriting.
            db.write_trial(fresh_lease, replace(stale_trial, reward=0.0), ttl=600)

        final_rows = sim("SELECT status, reward FROM atlas_difficulty_trials", {})["rows"]
        assert final_rows == [{"status": "scored", "reward": 1.0}]
    finally:
        sim.close()


def test_marina_aggregation_is_single_statement_and_rejects_isolation_level(tmp_path: Path, store, tasks, solver):
    """Marina rejects unsupported isolation levels and aggregates coverage + gaps in one SQL statement."""
    db_path = tmp_path / "marina_agg.db"
    load_id = _seed_atlas_population(db_path, store, tasks)
    now_box = [datetime(2026, 12, 7, 12, 0, tzinfo=UTC)]
    sim = StrictMarinaSimulator(db_path)
    try:
        db = MarinaDifficultyDb(sim, now=lambda: now_box[0])
        db.ensure_schema()

        with db.engine.connect() as conn:
            with pytest.raises(NotImplementedError, match="isolation"):
                conn.execution_options(isolation_level="REPEATABLE READ")

        panel = sample_panel(db, store, sample_size=2, seed=0)[0]
        with db.cell_lease(panel.panel_id, solver, "run-1", "iris-1", 600) as lease:
            db.write_trial(
                lease,
                Trial(
                    panel_id=panel.panel_id,
                    task_key=TaskKey(panel.task_keys[0].source_id, panel.task_keys[0].task_id),
                    solver_id=solver.solver_id,
                    solver_fingerprint=solver.fingerprint,
                    attempt_idx=0,
                    status=TrialStatus.SCORED,
                    reward=1.0,
                    gap_reason=None,
                    trace_uri="s3://regional/traces/t0.json",
                    trace_sha256="b" * 64,
                    prompt_tokens=10,
                    completion_tokens=5,
                    latency_ms=50,
                ),
                ttl=600,
            )
            db.write_trial(
                lease,
                Trial(
                    panel_id=panel.panel_id,
                    task_key=TaskKey(panel.task_keys[0].source_id, panel.task_keys[0].task_id),
                    solver_id=solver.solver_id,
                    solver_fingerprint=solver.fingerprint,
                    attempt_idx=1,
                    status=TrialStatus.INFRA_ERROR,
                    reward=None,
                    gap_reason=DifficultyGap.PROVIDER_CAPACITY_WAIT,
                    trace_uri="s3://regional/traces/t1.json",
                    trace_sha256="c" * 64,
                    prompt_tokens=10,
                    completion_tokens=0,
                    latency_ms=50,
                ),
                ttl=600,
            )

        before_count = len(sim.recorded_sql)
        with db.snapshot_connection() as conn:
            cells = aggregate_cells(conn, load_id=load_id, selection=CellSelection((solver,), sample_size=2))
        agg_queries = sim.recorded_sql[before_count:]
        assert len(agg_queries) == 1
        assert len(cells) == 1
        cell = cells[0]
        assert cell.scored_attempts == 1
        assert cell.missing_attempts == 3
        gaps_by_reason = {gap.reason: gap.count for gap in cell.gaps}
        assert gaps_by_reason == {
            DifficultyGap.PROVIDER_CAPACITY_WAIT: 1,
            DifficultyGap.AWAITING_SCORED_COVERAGE: 2,
        }
    finally:
        sim.close()
