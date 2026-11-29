# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sqlite3
from pathlib import Path


def test_submission_columns_preserve_legacy_jobs_on_repeated_migration():
    path = Path(__file__).parents[3] / "src/iris/cluster/controller/migrations/0057_job_submission_id.py"
    spec = importlib.util.spec_from_file_location("m0057", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE job_config (job_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO job_config VALUES ('/user/legacy')")
        migration.migrate(conn)
        conn.execute("INSERT INTO job_config VALUES ('/user/new', 'stable-id', 'original-scope', 'admission-id')")
        migration.migrate(conn)
        assert conn.execute("SELECT * FROM job_config ORDER BY job_id").fetchall() == [
            ("/user/legacy", "", "", ""),
            ("/user/new", "stable-id", "original-scope", "admission-id"),
        ]
