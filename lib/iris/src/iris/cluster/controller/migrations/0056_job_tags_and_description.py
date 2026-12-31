# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Add ``tags_json`` and ``description`` to ``job_config``.

``tags_json`` holds a job's ``JobTags`` as a JSON object, and ``description``
its free-form description. Existing rows stay NULL in both.

Idempotent: each column is added only if it is missing, so the migration can
re-run from scratch if the controller crashes mid-migration.
"""


def migrate(raw_conn) -> None:
    columns = {row[1] for row in raw_conn.execute("PRAGMA table_info(job_config)").fetchall()}
    for column in ("tags_json", "description"):
        if column not in columns:
            raw_conn.execute(f"ALTER TABLE job_config ADD COLUMN {column} TEXT")
