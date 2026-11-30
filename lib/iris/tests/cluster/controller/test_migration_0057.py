# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import sqlite3
from pathlib import Path

from iris.cluster.types import JOB_CATEGORIES, job_tags_from_dict
from iris.rpc import job_pb2


def _migration():
    path = Path(__file__).parents[3] / "src/iris/cluster/controller/migrations/0057_job_tags_known_values.py"
    spec = importlib.util.spec_from_file_location("m0057", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def test_every_category_the_migration_keeps_or_renames_to_is_still_accepted():
    # Once released, categories may be added but never renamed or removed, so every
    # name the migration leaves in a row must stay a JobCategory.
    migration = _migration()
    assert migration.CATEGORIES <= set(JOB_CATEGORIES)
    assert set(migration.RENAMED.values()) <= migration.CATEGORIES


def test_tags_stored_by_earlier_builds_are_cut_to_what_the_controller_accepts():
    stored = {
        "/u/listed": {"project": "made-up", "category": "data-processing", "description": "made-up text"},
        "/u/renamed": {"category": "testing", "description": "made-up text"},
        "/u/unlisted": {"project": "made-up", "category": "post-training", "description": "made-up text"},
        "/u/project-only": {"project": "made-up"},
        "/u/current": {"category": "evaluation"},
    }
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE job_config (job_id TEXT PRIMARY KEY, tags_json TEXT)")
        conn.executemany("INSERT INTO job_config VALUES (?, ?)", [(k, json.dumps(v)) for k, v in stored.items()])
        conn.execute("INSERT INTO job_config VALUES ('/u/untagged', NULL)")
        _migration().migrate(conn)
        _migration().migrate(conn)
        after = {
            job_id: json.loads(tags) if tags is not None else None
            for job_id, tags in conn.execute("SELECT job_id, tags_json FROM job_config")
        }

    assert after == {
        "/u/listed": {"category": "data-processing", "description": "made-up text"},
        "/u/renamed": {"category": "ci-testing", "description": "made-up text"},
        "/u/unlisted": {"description": "made-up text"},
        "/u/project-only": None,
        "/u/current": {"category": "evaluation"},
        "/u/untagged": None,
    }
    # Each row rebuilds into the request the controller serves; an unknown name would raise.
    rebuilt = {job_id: job_tags_from_dict(tags) for job_id, tags in after.items() if tags is not None}
    assert rebuilt["/u/renamed"].category == job_pb2.JOB_CATEGORY_CI_TESTING
