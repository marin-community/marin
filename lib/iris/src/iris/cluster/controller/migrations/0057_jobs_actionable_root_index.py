# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Add partial covering index ``idx_jobs_actionable_root`` on ``jobs``.

Covers ``(root_job_id, state, job_id)`` for jobs outside ``CANCEL_GUARD_STATES``
(non-terminal jobs plus ``WORKER_FAILED``) so reconcile snapshot loading reads
only live descendants without indexing or scanning finished child history.
"""


def migrate(raw_conn) -> None:
    raw_conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_jobs_actionable_root "
        "ON jobs (root_job_id, state, job_id) WHERE state NOT IN (4, 5, 6, 8)"
    )
