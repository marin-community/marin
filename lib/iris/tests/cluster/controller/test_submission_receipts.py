# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.cluster.controller.db import ControllerDB
from iris.cluster.controller.submissions import find_receipt, record_receipt
from iris.cluster.submission import SubmissionIdentity
from iris.cluster.types import JobName
from rigging.timing import Timestamp

IDENTITY = SubmissionIdentity("user:alice", "a" * 32, "b" * 64)
JOB = JobName.from_wire("/alice/recovery")


def test_receipt_survives_restart_and_rejects_conflicting_reuse(tmp_path):
    db = ControllerDB(tmp_path)
    with db.transaction() as tx:
        original = record_receipt(tx, IDENTITY, JOB, Timestamp.from_ms(123))
    db.close()
    db = ControllerDB(tmp_path)
    try:
        with db.read_snapshot() as tx:
            assert find_receipt(tx, IDENTITY) == original
            assert find_receipt(tx, replace(IDENTITY, caller_scope="user:bob")) is None
            with pytest.raises(ConnectError) as error:
                find_receipt(tx, replace(IDENTITY, request_sha256="c" * 64))
            assert error.value.code == Code.ALREADY_EXISTS
    finally:
        db.close()


def test_admission_rollback_does_not_leave_a_receipt(tmp_path):
    db = ControllerDB(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="admission failed"):
            with db.transaction() as tx:
                record_receipt(tx, IDENTITY, JOB, Timestamp.from_ms(123))
                raise RuntimeError("admission failed")
        with db.read_snapshot() as tx:
            assert find_receipt(tx, IDENTITY) is None
    finally:
        db.close()


def test_receipt_migration_reruns_without_losing_admission_history():
    path = Path(__file__).parents[3] / "src/iris/cluster/controller/migrations/0056_submission_receipts.py"
    spec = importlib.util.spec_from_file_location("m0056", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO jobs VALUES ('/alice/recovery')")
        migration.migrate(conn)
        conn.execute("INSERT INTO submission_receipts VALUES ('alice','key','digest','admission','/alice/recovery',123)")
        migration.migrate(conn)
        conn.execute("DELETE FROM jobs")
        assert conn.execute("SELECT job_id, submitted_at_ms FROM submission_receipts").fetchall() == [
            ("/alice/recovery", 123)
        ]
