# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Index ``jobs(root_job_id, state)`` for actionable descendant lookups.

The reconcile snapshot loader queries actionable descendants of a root job tree
by ``(root_job_id, state)`` instead of walking every historical terminal child
job via ``parent_job_id``. Idempotent via ``IF NOT EXISTS``.
"""


def migrate(raw_conn) -> None:
    raw_conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_root_state ON jobs (root_job_id, state)")
