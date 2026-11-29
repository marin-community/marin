# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep admission identities after job-history pruning."""


def migrate(raw_conn) -> None:
    raw_conn.execute(
        """CREATE TABLE IF NOT EXISTS submission_receipts (
            caller_scope TEXT NOT NULL,
            request_id TEXT NOT NULL,
            request_sha256 TEXT NOT NULL,
            admission_id TEXT NOT NULL UNIQUE,
            job_id TEXT NOT NULL,
            submitted_at_ms INTEGER NOT NULL,
            PRIMARY KEY (caller_scope, request_id)
        )"""
    )
