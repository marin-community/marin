# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from sqlalchemy import create_engine, text

from infra.marina.apps.rl_data_catalog.server.curriculum import (
    CONFIDENCE_AGG_SQL,
    CoverageQuery,
    atlas_ground_truth_source_ids,
    coverage_document,
)


def test_atlas_ground_truth_returns_only_top_level_available_sources() -> None:
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE atlas_v2_source_registry (
                    source_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    parent_source_id TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO atlas_v2_source_registry (source_id, status, parent_source_id) VALUES
                    ('OrgA:top-avail', 'Available', NULL),
                    ('OrgA:child-avail', 'Available', 'OrgA:top-avail'),
                    ('OrgA:excluded', 'Excluded', NULL),
                    ('OrgA:pending', 'Pending', NULL)
                """
            )
        )
        ids = atlas_ground_truth_source_ids(conn)
    assert ids is not None
    assert "OrgA:top-avail" in ids
    assert "OrgA:child-avail" not in ids
    assert "OrgA:excluded" not in ids
    assert "OrgA:pending" not in ids


def test_atlas_ground_truth_returns_none_without_registry_table() -> None:
    engine = create_engine("sqlite:///:memory:")
    with engine.connect() as conn:
        assert atlas_ground_truth_source_ids(conn) is None


def test_coverage_document_uses_dynamic_confidence_agg_when_ground_truth_active() -> None:
    seen_sql: list[str] = []
    seen_params: list[dict] = []

    def fake_query(sql: str, params: dict) -> list[dict]:
        seen_sql.append(sql)
        seen_params.append(params)
        if "FROM curriculum_sources WHERE" in sql:
            return [{"source_id": "OrgA:top-avail", "name": "Top", "family": "math", "alignment": None}]
        return []

    metadata = {
        "load_id": "load-1",
        "release_id": "rel-1",
        "manifest": {
            "created_at": "2026-12-26T00:00:00Z",
            "population": "converted",
            "sample_size": None,
            "curriculum_key": "k",
            "coverage": {
                "subject_distance": 0.3,
                "capability_distance": 0.3,
                "sample_task_count": 100,
                "source_sample_size": 10,
                "area_sample_size": 10,
            },
            "nodes": [],
            "lineage": {},
            "confidence": {"levels": [{"id": "l1"}, {"id": "l2"}]},
        },
    }
    doc = coverage_document(
        fake_query,
        metadata,
        CoverageQuery("all", "", ""),
        "",
        atlas_ground_truth=["OrgA:top-avail"],
    )
    assert [s["source_id"] for s in doc["sources"]] == ["OrgA:top-avail"]
    assert any(sql == CONFIDENCE_AGG_SQL for sql in seen_sql)
    assert all(p.get("atlas_ground_truth") == ["OrgA:top-avail"] for p in seen_params)
