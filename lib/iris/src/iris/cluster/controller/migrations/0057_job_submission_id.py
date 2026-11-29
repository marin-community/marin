# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Preserve a durable submission's identity through request reconstruction."""


def migrate(raw_conn) -> None:
    columns = {row[1] for row in raw_conn.execute("PRAGMA table_info(job_config)").fetchall()}
    if "submission_id" not in columns:
        raw_conn.execute("ALTER TABLE job_config ADD COLUMN submission_id TEXT NOT NULL DEFAULT ''")
    if "submission_scope" not in columns:
        raw_conn.execute("ALTER TABLE job_config ADD COLUMN submission_scope TEXT NOT NULL DEFAULT ''")
    if "admission_id" not in columns:
        raw_conn.execute("ALTER TABLE job_config ADD COLUMN admission_id TEXT NOT NULL DEFAULT ''")
