# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Add ``managed_storage_credentials`` to ``job_config``.

Persists whether a job's tasks pull per-job CoreWeave S3 credentials through
``credential_process`` so execution spokes do not depend on in-memory sync
state across restarts or mistakenly strip keys from direct local submissions.
"""


def migrate(raw_conn) -> None:
    columns = {row[1] for row in raw_conn.execute("PRAGMA table_info(job_config)").fetchall()}
    if "managed_storage_credentials" not in columns:
        raw_conn.execute("ALTER TABLE job_config ADD COLUMN managed_storage_credentials INTEGER NOT NULL DEFAULT 0")
