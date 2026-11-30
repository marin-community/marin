# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Delete stored job tags that this version does not accept.

Controllers that ran earlier builds of job tags stored a free-text ``project``
and ``category`` in ``job_config.tags_json``. The
controller rebuilds requests from that column and accepts only the categories
below, so this deletes the ``project`` key, renames a category those builds
named differently (``RENAMED``), and deletes any other category. A job left with
no tags is stored as NULL (untagged).

The category list is the ``JobCategory`` enum when this migration was written.
Idempotent.
"""

import json

CATEGORIES = frozenset(
    {
        "pre-training",
        "sft",
        "rl",
        "evaluation",
        "data-processing",
        "inference",
        "training",
        "ci-testing",
        "development",
        "infrastructure",
    }
)

# Categories earlier builds stored under a name this version changed.
RENAMED = {"testing": "ci-testing"}


def migrate(raw_conn) -> None:
    rows = raw_conn.execute("SELECT job_id, tags_json FROM job_config WHERE tags_json IS NOT NULL").fetchall()
    for job_id, tags_json in rows:
        stored = json.loads(tags_json)
        tags = {**stored, "category": RENAMED[stored["category"]]} if stored.get("category") in RENAMED else stored
        kept = {
            key: value for key, value in tags.items() if key != "project" and (key != "category" or value in CATEGORIES)
        }
        if kept != stored:
            raw_conn.execute(
                "UPDATE job_config SET tags_json = ? WHERE job_id = ?",
                (json.dumps(kept) if kept else None, job_id),
            )
