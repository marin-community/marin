# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Atlas v2 bridge QC receipt projection (inline sample_rows and panel_uri summary scalars)."""

import json
from collections.abc import Iterator
from uuid import uuid4

import pytest
from marina.db import UrlDatabase, engine_for
from rl_data_catalog.migrate import apply_migrations
from rl_data_catalog.server.atlas_v2_bridge import (
    _canonical_qc_verdict_and_rate,
    _synthesize_usable_v2_source,
    _v2_frozen_stage_receipts_by_source,
    _v2_load_sources_by_id,
    active_v2_load,
    apply_atlas_v2_schema,
    overlay_v2_sources_payload,
    v2_assessment_response,
    v2_source_response,
)
from sqlalchemy import Engine, text

APP = "atlas_v2_qc_projection"
LOAD_ID = "load-qc-projection"
MAIN_COMMIT = "a" * 40
RUN_ID = str(uuid4())

GRAPH_WALKS = "Evalchemy:graphwalks"
TACO = "Marin:taco"
PARTIAL = "Marin:partial"
GRAPH_WALKS_PANEL = "s3://marin-us-east-02a/marin/rl-data/atlas/qc/Evalchemy__graphwalks/sample/panel.parquet"
TACO_PANEL = "s3://marin-us-east-02a/marin/rl-data/atlas/qc/Marin__taco/sample/panel.parquet"
PARTIAL_PANEL = "s3://marin-us-east-02a/marin/rl-data/atlas/qc/Marin__partial/sample/panel.parquet"
JUDGE_MODEL = "zai-org/GLM-5.3-Flash"

# The live summary-only shape: a canonical verdict, an issue_rate, an empty sample_rows list,
# no qc_result key and no inline per-task rows to count reviewed tasks from.
GRAPHWALKS_QC = {
    "qc_tier": "SAMPLE",
    "verdict": "GOOD",
    "issue_rate": 0.01,
    "judge_model": JUDGE_MODEL,
    "panel_size": 100,
    "verdict_counts": {"good": 99, "some_issues": 0, "bad": 1, "unknown": 0},
    "defect_counts": {},
    "panel_uri": GRAPH_WALKS_PANEL,
    "sample_rows": [],
}

# The qc_review stage's canonical shape: qc_result plus per-defect counts and no sample_rows key at all.
TACO_QC = {
    "qc_tier": "SAMPLE",
    "qc_result": "SOME_ISSUES",
    "issue_rate": 0.216495,
    "judge_model": JUDGE_MODEL,
    "panel_size": 100,
    "reviewed": 97,
    "unavailable_count": 0,
    "uncertain_count": 3,
    "defect_counts": {"some_issues": 12, "bad": 9},
    "panel_uri": TACO_PANEL,
}

# A panel short of its required reviews beyond the 5% SAMPLE tolerance is provisional.
PARTIAL_QC = {
    "qc_tier": "SAMPLE",
    "qc_result": "GOOD",
    "issue_rate": 0.04,
    "judge_model": JUDGE_MODEL,
    "panel_size": 100,
    "reviewed": 90,
    "unavailable_count": 10,
    "uncertain_count": 0,
    "defect_counts": {"some_issues": 4},
    "panel_uri": PARTIAL_PANEL,
}

SOURCES = (
    (GRAPH_WALKS, "Available", 100, GRAPHWALKS_QC),
    (TACO, "Available", 200, TACO_QC),
    (PARTIAL, "Available", 30, PARTIAL_QC),
)


@pytest.fixture(scope="module")
def qc_engine(database_url: str) -> Iterator[Engine]:
    engine = engine_for(UrlDatabase(url=database_url), APP)
    with engine.begin() as connection:
        apply_migrations(connection)
        apply_atlas_v2_schema(connection)
        connection.execute(
            text(
                """
            INSERT INTO atlas_v2_loads (
                load_id, main_commit_sha, run_id, available_sources, drifted_sources, pending_sources,
                excluded_sources, deprecated_sources, total_tasks, open_action_items_json, created_at
            ) VALUES (
                :load_id, :main_commit_sha, :run_id, 3, 0, 0, 0, 0, 330, '[]'::jsonb, NOW()
            )
            """
            ),
            {"load_id": LOAD_ID, "main_commit_sha": MAIN_COMMIT, "run_id": RUN_ID},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_current (singleton_id, load_id, previous_load_id, flipped_by_run_id) "
                "VALUES (1, :load_id, NULL, :run_id)"
            ),
            {"load_id": LOAD_ID, "run_id": RUN_ID},
        )
        for source_id, status, task_count, qc_ref in SOURCES:
            receipt_id = str(uuid4())
            connection.execute(
                text(
                    """
                INSERT INTO atlas_v2_load_sources (
                    load_id, source_id, status, final_tasks_uri, final_tasks_sha256, final_task_count,
                    receipts_json, drift_json
                ) VALUES (
                    :load_id, :source_id, :status, :final_tasks_uri, :final_tasks_sha256, :final_task_count,
                    CAST(:receipts_json AS jsonb), NULL
                )
                """
                ),
                {
                    "load_id": LOAD_ID,
                    "source_id": source_id,
                    "status": status,
                    "final_tasks_uri": f"file:///fixture/{source_id}/tasks.parquet",
                    "final_tasks_sha256": "b" * 64,
                    "final_task_count": task_count,
                    "receipts_json": json.dumps({"qc_review": receipt_id}),
                },
            )
            connection.execute(
                text(
                    """
                INSERT INTO atlas_v2_stage_receipts (
                    receipt_id, source_id, stage, status, stage_commit_sha, input_pin, output_ref, created_at
                ) VALUES (
                    :receipt_id, :source_id, 'qc_review', 'valid', :main_commit_sha,
                    '{}'::jsonb, CAST(:output_ref AS jsonb), NOW()
                )
                """
                ),
                {
                    "receipt_id": receipt_id,
                    "source_id": source_id,
                    "main_commit_sha": MAIN_COMMIT,
                    "output_ref": json.dumps(qc_ref),
                },
            )
    yield engine
    engine.dispose()


def _overlay_rows(engine: Engine) -> dict[str, dict]:
    with engine.connect() as connection:
        payload = overlay_v2_sources_payload(connection, active_v2_load(connection), {"sources": []})
    return {row["id"]: row for row in payload["sources"]}


def _source_and_receipts(engine: Engine, source_id: str) -> tuple[dict, dict, dict]:
    with engine.connect() as connection:
        v2 = _v2_load_sources_by_id(connection, LOAD_ID)[source_id]
        receipts = _v2_frozen_stage_receipts_by_source(connection, {source_id: v2})
        v2_load = active_v2_load(connection)
    assert v2_load is not None
    return v2, receipts[source_id], v2_load


def test_canonical_qc_verdict_falls_back_to_receipt_scalars_without_sample_rows() -> None:
    qc_ref = {
        "qc_result": "SOME_ISSUES",
        "issue_rate": 0.216495,
        "panel_uri": "s3://marin-us-east-02a/marin/rl-data/atlas/qc/taco/sample/panel.parquet",
        "panel_size": 100,
        "reviewed": 97,
        "defect_counts": {"some_issues": 12, "bad": 9},
    }
    verdict, rate, counts = _canonical_qc_verdict_and_rate(qc_ref)
    assert verdict == "SOME_ISSUES"
    assert rate == 0.216495
    assert counts == {"good": 76, "some_issues": 12, "bad": 9, "unknown": 0}


def test_canonical_qc_verdict_reads_verdict_key_when_qc_result_absent() -> None:
    qc_ref = {
        "verdict": "GOOD",
        "issue_rate": 0.01,
        "panel_uri": "s3://marin-us-east-02a/marin/rl-data/atlas/qc/graphwalks/sample/panel.parquet",
        "sample_rows": [],
        "verdict_counts": {"good": 99, "bad": 1},
    }
    verdict, rate, counts = _canonical_qc_verdict_and_rate(qc_ref)
    assert verdict == "GOOD"
    assert rate == 0.01
    assert counts["good"] == 99
    assert counts["bad"] == 1


def test_overlay_projects_verdict_only_summary_receipt(qc_engine: Engine) -> None:
    row = _overlay_rows(qc_engine)[GRAPH_WALKS]
    assert row["status"] == "Available"
    assert row["quality"] == "SAMPLE"
    assert row["review_scope"] == "SAMPLE"
    assert row["result"] == "GOOD"
    assert row["issue_rate"] == 0.01
    assert row["quality_result"] == {
        "reviewed": 100,
        "issue_count": 1,
        "issues": [],
        "repair_recommendation": "See the sampled assessment evidence",
        "unavailable_count": 0,
        "uncertain_count": 0,
        "sample_count": 100,
        "issue_rate": 0.01,
        "verdict": "good",
    }
    assert row["review_coverage"] == {
        "reviewed": 100,
        "required": 100,
        "coverage_complete": True,
        "provisional": False,
        "uncertain": 0,
        "unavailable": 0,
        "finalization": None,
        "waiver": None,
    }
    assert row["review_completeness"] == {
        "reviewed": 100,
        "required": 100,
        "coverage_complete": True,
        "provisional": False,
    }
    assert row["result_provisional"] is False
    assert row["independent_qc"]["verdict"] == "good"
    assert row["independent_qc"]["reviewed"] == 100
    assert row["independent_qc"]["evidence_url"] == GRAPH_WALKS_PANEL
    assert row["independent_qc"]["panel_currency"] == "current-pin"
    assert "qc_review" in row["independent_qc"]["method"]
    assert row["assessment"] == {"status": "complete"}


def test_overlay_projects_qc_result_summary_receipt_with_partial_panel(qc_engine: Engine) -> None:
    row = _overlay_rows(qc_engine)[TACO]
    assert row["result"] == "SOME_ISSUES"
    assert row["issue_rate"] == pytest.approx(21 / 97)
    assert row["quality_result"]["reviewed"] == 97
    assert row["quality_result"]["issue_count"] == 21
    assert row["quality_result"]["unavailable_count"] == 0
    assert row["quality_result"]["uncertain_count"] == 3
    assert row["quality_result"]["sample_count"] == 100
    assert row["quality_result"]["verdict"] == "some_issues"
    assert row["review_coverage"]["reviewed"] == 97
    assert row["review_coverage"]["required"] == 100
    assert row["review_coverage"]["coverage_complete"] is False
    # Three missing reviews stay inside the 5% SAMPLE tolerance.
    assert row["review_coverage"]["provisional"] is False
    assert row["assessment"] == {"status": "complete"}


def test_overlay_marks_panel_short_beyond_sample_tolerance_provisional(qc_engine: Engine) -> None:
    row = _overlay_rows(qc_engine)[PARTIAL]
    assert row["review_coverage"]["reviewed"] == 90
    assert row["review_coverage"]["required"] == 100
    assert row["review_coverage"]["coverage_complete"] is False
    assert row["review_coverage"]["provisional"] is True
    assert row["result_provisional"] is True
    assert row["assessment"] == {"status": "complete"}


def test_overlay_fills_a_quick_row_from_the_qc_receipt(qc_engine: Engine) -> None:
    legacy = {
        "id": GRAPH_WALKS,
        "quality": "QUICK",
        "review_scope": "QUICK",
        "result": None,
        "issue_rate": None,
        "quality_result": None,
        "review_coverage": None,
        "review_completeness": None,
        "independent_qc": None,
        "assessment": {"status": "pending"},
    }
    with qc_engine.connect() as connection:
        payload = overlay_v2_sources_payload(connection, active_v2_load(connection), {"sources": [legacy]})
    row = {row["id"]: row for row in payload["sources"]}[GRAPH_WALKS]
    assert row["quality"] == "SAMPLE"
    assert row["review_scope"] == "SAMPLE"
    assert row["result"] == "GOOD"
    assert row["quality_result"]["verdict"] == "good"
    assert row["review_coverage"]["required"] == 100
    assert row["independent_qc"]["evidence_url"] == GRAPH_WALKS_PANEL
    assert row["assessment"] == {"status": "complete"}


def test_overlay_preserves_stored_assessment_fields(qc_engine: Engine) -> None:
    stored = {
        "id": GRAPH_WALKS,
        "quality": "FULL",
        "review_scope": "FULL",
        "result": "BAD",
        "issue_rate": 0.7,
        "quality_result": {"reviewed": 100, "issue_count": 70},
        "review_coverage": {"reviewed": 100, "required": 100},
        "independent_qc": {"reviewed": 100, "evidence_url": "s3://stored"},
        "assessment": {"status": "complete", "pipeline_key": "legacy-pipeline"},
    }
    with qc_engine.connect() as connection:
        payload = overlay_v2_sources_payload(connection, active_v2_load(connection), {"sources": [stored]})
    row = {row["id"]: row for row in payload["sources"]}[GRAPH_WALKS]
    assert row["quality"] == "FULL"
    assert row["result"] == "BAD"
    assert row["issue_rate"] == 0.7
    assert row["quality_result"] == stored["quality_result"]
    assert row["review_coverage"] == stored["review_coverage"]
    assert row["independent_qc"] == stored["independent_qc"]
    assert row["assessment"] == stored["assessment"]


def test_synthesize_usable_v2_source_carries_the_qc_projection(qc_engine: Engine) -> None:
    v2, receipts, v2_load = _source_and_receipts(qc_engine, GRAPH_WALKS)
    row = _synthesize_usable_v2_source(GRAPH_WALKS, v2, v2_load, None, stage_receipts=receipts)
    assert row["result"] == "GOOD"
    assert row["quality"] == "SAMPLE"
    assert row["issue_rate"] == 0.01
    assert row["quality_result"]["verdict"] == "good"
    assert row["review_coverage"]["reviewed"] == 100
    assert row["review_completeness"]["required"] == 100
    assert row["result_provisional"] is False
    assert row["independent_qc"]["reviewed"] == 100
    assert row["assessment"] == {"status": "complete"}


def test_assessment_response_serves_a_verdict_only_summary_receipt(qc_engine: Engine) -> None:
    with qc_engine.connect() as connection:
        response = v2_assessment_response(connection, active_v2_load(connection), GRAPH_WALKS)
    assert response is not None
    assert response["source"] == "Evalchemy · graphwalks"
    assert response["scope"] == "SAMPLE"
    assert response["result"] == "GOOD"
    assert response["issue_rate"] == 0.01
    assert response["waiver"] is None
    assert response["finalization"] is None
    assert response["review_completeness"] == {
        "required": 100,
        "reviewed": 100,
        "provisional": False,
        "coverage_complete": True,
    }
    admitted = response["report"]["assessment"]["admitted"]
    assert admitted["grade"] == "good"
    assert admitted["reviewed"] == 100
    assert admitted["sample_count"] == 100
    assert admitted["population"] == 100
    assert admitted["verdict_counts"] == {"good": 99, "some_issues": 0, "bad": 1, "unknown": 0}
    assert admitted["good_fraction"] == 0.99
    counts = response["report"]["counts"]
    assert counts["item_count"] == 0
    assert counts["population"] == 100
    assert counts["reviewed"] == 100
    assert response["report"]["evidence"] == {"total": 0, "offset": 0, "limit": 100, "items": []}
    assert response["report"]["model"]["model"] == JUDGE_MODEL


def test_assessment_response_serves_a_qc_result_summary_receipt(qc_engine: Engine) -> None:
    with qc_engine.connect() as connection:
        response = v2_assessment_response(connection, active_v2_load(connection), TACO)
    assert response is not None
    assert response["source"] == "Marin · taco"
    assert response["result"] == "SOME_ISSUES"
    assert response["issue_rate"] == pytest.approx(21 / 97)
    assert response["review_completeness"]["reviewed"] == 97
    assert response["review_completeness"]["required"] == 100
    assert response["review_completeness"]["provisional"] is False
    admitted = response["report"]["assessment"]["admitted"]
    assert admitted["grade"] == "some_issues"
    assert admitted["verdict_counts"] == {"good": 76, "some_issues": 12, "bad": 9, "unknown": 0}
    assert admitted["defect_counts"] == {"some_issues": 12, "bad": 9}
    assert admitted["good_fraction"] == pytest.approx(76 / 97)
    assert response["report"]["counts"]["item_count"] == 0


def test_assessment_response_reports_a_provisional_panel(qc_engine: Engine) -> None:
    with qc_engine.connect() as connection:
        response = v2_assessment_response(connection, active_v2_load(connection), PARTIAL)
    assert response is not None
    assert response["review_completeness"]["reviewed"] == 90
    assert response["review_completeness"]["coverage_complete"] is False
    assert response["review_completeness"]["provisional"] is True
    assert response["report"]["assessment"]["admitted"]["missing_evidence"] == 10


def test_source_response_exposes_the_qc_projection(qc_engine: Engine) -> None:
    with qc_engine.connect() as connection:
        response = v2_source_response(connection, active_v2_load(connection), GRAPH_WALKS)
    assert response is not None
    assert response["declaration"]["quality_result"]["verdict"] == "good"
    assert response["declaration"]["independent_qc"]["evidence_url"] == GRAPH_WALKS_PANEL
    assert response["quality"] == "SAMPLE"
    assert response["result"] == "GOOD"
    assert response["issue_rate"] == 0.01
    assert response["review_coverage"]["required"] == 100
    assert response["review_completeness"]["reviewed"] == 100
    assert response["result_provisional"] is False
