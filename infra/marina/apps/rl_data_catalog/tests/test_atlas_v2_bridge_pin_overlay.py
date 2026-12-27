# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for overlaying committed Atlas v2 pins onto legacy sources."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sqlalchemy import create_engine, text

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from server.atlas_v2_bridge import overlay_v2_sources_payload  # noqa: E402


def test_overlay_v2_sources_payload_updates_legacy_source_pin_from_registry() -> None:
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE atlas_v2_load_sources (
                    load_id TEXT,
                    source_id TEXT,
                    status TEXT,
                    exclusion_reason TEXT,
                    replacement_source_id TEXT,
                    duplicate_group_id TEXT,
                    parent_source_id TEXT,
                    overlap_fraction REAL,
                    relation TEXT,
                    final_tasks_uri TEXT,
                    final_tasks_sha256 TEXT,
                    final_task_count INTEGER,
                    receipts_json TEXT,
                    drift_json TEXT,
                    intended_use TEXT,
                    declared_tags_json TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE atlas_v2_source_registry (
                    source_id TEXT PRIMARY KEY,
                    parent_source_id TEXT,
                    upstream_json TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO atlas_v2_load_sources (
                    load_id, source_id, status, final_tasks_uri, final_tasks_sha256,
                    final_task_count, receipts_json, intended_use
                ) VALUES (
                    'load-1', 'POLARIS-Project:Polaris-Dataset-53K', 'Available',
                    's3://bucket/remediated.parquet', 'abc123', 48457, '{}', 'train'
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO atlas_v2_source_registry (source_id, parent_source_id, upstream_json)
                VALUES (
                    'POLARIS-Project:Polaris-Dataset-53K',
                    NULL,
                    :upstream_json
                )
                """
            ),
            {
                "upstream_json": json.dumps(
                    {
                        "repo": "open-athena/polaris-project-polaris-dataset-53k-contracts-v7-drops-20261207-v1",
                        "revision": "23fab1d4c64766868cf93022566d7f90c61e57d4",
                    }
                )
            },
        )
        v2_load = {
            "load_id": "load-1",
            "available_count": 1,
            "pending_count": 0,
            "excluded_count": 0,
            "deprecated_count": 0,
            "drifted_count": 0,
            "removed_count": 0,
        }
        legacy_payload = {
            "sources": [
                {
                    "id": "POLARIS-Project:Polaris-Dataset-53K",
                    "status": "Available",
                    "task_count": 53167,
                    "dataset_id": "open-athena/polaris-project-polaris-dataset-53k-b25e0cb8-retained-20261116-b-v1",
                    "dataset_revision": "9079512fe3d2d332b446b1b37deb9d2898f5461e",
                    "current_release": {
                        "repo": "open-athena/polaris-project-polaris-dataset-53k-b25e0cb8-retained-20261116-b-v1",
                        "revision": "9079512fe3d2d332b446b1b37deb9d2898f5461e",
                    },
                }
            ]
        }

        served = overlay_v2_sources_payload(conn, v2_load, legacy_payload)
        row = served["sources"][0]
        assert row["task_count"] == 48457
        assert row["dataset_id"] == "open-athena/polaris-project-polaris-dataset-53k-contracts-v7-drops-20261207-v1"
        assert row["dataset_revision"] == "23fab1d4c64766868cf93022566d7f90c61e57d4"
        assert row["current_release"] == {
            "repo": "open-athena/polaris-project-polaris-dataset-53k-contracts-v7-drops-20261207-v1",
            "revision": "23fab1d4c64766868cf93022566d7f90c61e57d4",
            "url": (
                "https://huggingface.co/datasets/"
                "open-athena/polaris-project-polaris-dataset-53k-contracts-v7-drops-20261207-v1"
                "/tree/23fab1d4c64766868cf93022566d7f90c61e57d4"
            ),
        }
