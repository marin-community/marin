# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from typing import Any, cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from finestore.rl.curation import (
    ASSESSMENTS,
    CURRENT,
    INVENTORY,
    ITEMS,
    POPULATIONS,
    SNAPSHOTS,
    Assessment,
    AssessmentItem,
    AssessmentPopulation,
    CatalogSnapshot,
    CurationCatalog,
    CurationSummary,
    CurrentCatalog,
    DeconReceiptStatus,
    SnapshotSource,
    SourceDeclaration,
    Verdict,
    register_catalog,
)
from finestore.rl.status_taxonomy import ExclusionReason
from finestore.sft import (
    SFT_FILE_STAGES,
    DatasetVariantInput,
    SftDecontaminationEvidence,
    SftEvalFamily,
    SftEvidenceReference,
    SftMixingStats,
    SftPreparationReceipt,
    SftStage,
)
from finestore.sft_mixing import ConversationMeasurement, SftMixingMeasurements
from finestore.sft_qc import (
    SFT_QC_CHECKS,
    SFT_QC_PANEL_SIZE,
    SftPiiHit,
    SftPiiKind,
    SftPiiScan,
    SftQcFinding,
    SftQcRecord,
)
from finestore.sft_sample import SFT_SAMPLE_SEED
from finestore.store import DataStore
from marin.datakit.sft_license import review_sft_license, unresolved_teacher_license
from marin.datakit.sft_sources import all_sft_registrations, registered_source_pin
from marina.applets import AppletServices, validate_query
from marina.client import AppletQuery
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from taskcompendium.pipeline.curriculum.models import AlignmentRelease, CurriculumCoverage

from infra.marina.apps.rl_data_catalog.load import assessment_belongs_to_source, load_catalog, load_is_current
from infra.marina.apps.rl_data_catalog.load_curriculum import load_curriculum
from infra.marina.apps.rl_data_catalog.server.app import create_api, migrate
from infra.marina.apps.rl_data_catalog.sft_inventory import (
    datakit_sft_inventory,
    filer_url,
    license_blocked_sft_source,
    read_sft_receipts,
)


def test_a_selected_assessment_may_carry_its_source_historical_id():
    """The Atlas load matches a stored assessment through the alias table, so a
    renamed source's published row keeps its pre-rewrite assessment."""
    assert assessment_belongs_to_source("MarinSkyRL:verifiable_code", "Open-R1:verifiable_code")
    assert not assessment_belongs_to_source("MarinSkyRL:eurus2_code", "Open-R1:verifiable_code")


@pytest.fixture
def catalog_database(database_url: str) -> Iterator[Engine]:
    admin = create_engine(database_url)
    schema = "catalog_test_" + uuid.uuid4().hex
    with admin.begin() as connection:
        connection.execute(text(f"CREATE SCHEMA {schema}"))
    engine = create_engine(database_url)

    @event.listens_for(engine, "connect")
    def select_schema(connection, _record):
        with connection.cursor() as cursor:
            cursor.execute(f"SET search_path TO {schema}, public")

    try:
        with engine.begin() as connection:
            migrate(connection)
        yield engine
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        admin.dispose()


@pytest.fixture
def catalog_query(catalog_database: Engine) -> AppletQuery:
    def query(sql: str, parameters: dict[str, Any]) -> dict[str, Any]:
        validate_query(sql)
        with catalog_database.begin() as connection:
            result = connection.execute(text(sql), parameters)
            return {
                "rows": [dict(row) for row in result.mappings()] if result.returns_rows else [],
                "row_count": result.rowcount,
            }

    return query


def publish_sample(root: str, snapshot_id: str, *, missing_packet: bool = False, source_id: str = "math") -> None:
    declaration = SourceDeclaration(
        id=source_id,
        name="math",
        display_name="Math",
        origin="native",
        family="math",
        tags=[],
        notes="",
        dataset_id=None,
        dataset_revision=None,
        url=None,
        type="RLVR",
        turns="Single-turn",
        is_benchmark=False,
        kind="Dataset",
        status="Available",
        pipeline=None,
    )
    curation = CurationSummary(
        status="completed",
        mode="full",
        source_revision=None,
        recipe_revision="1",
        raw_population_count=3,
        raw_sample_count=3,
        processed_rows=3,
        unprocessed_rows=0,
        admission_counts={"admitted": 2, "rejected": 1},
        verification=None,
    )
    key = snapshot_id
    with DataStore.open(root, writer_id=snapshot_id) as store:
        register_catalog(store)
        items = []
        for task_id, cohort, verdict, has_task in (
            ("one", "admitted", "good", True),
            ("two", "admitted", "unknown", False),
            ("three", "excluded", "bad", True),
        ):
            packet = {"task": {"id": task_id, "prompt": "Null: \u0000; Unicode: π"}} if has_task else {}
            uri = store.write_object(f"{key}/{task_id}.json", json.dumps(packet).encode())
            if missing_packet and task_id == "one":
                uri = "finestore://blobs/absent.json"
            items.append(
                AssessmentItem(
                    pipeline_key=key,
                    task_id=task_id,
                    cohort=cohort,
                    status="reviewed",
                    verdict=verdict,
                    explanation="sample finding",
                    evidence_ids=["task"] if has_task else ["curation"],
                    packet_uri=uri,
                    has_task=has_task,
                    omissions=[] if has_task else ["TaskSpec unavailable"],
                    exclusion_reason="Reference contradiction" if cohort == "excluded" else None,
                )
            )
        curation_uri = store.write_object(f"{key}/curation.json", curation.model_dump_json().encode())
        store.flush()
        assessment = Assessment(
            pipeline_key=key,
            source_id=source_id,
            scope="full",
            model={"model": "glm", "revision": "1", "max_tokens": 4096, "max_attempts": 3, "retry_max_tokens": 8192},
            rubric="Check answerability",
            curation=curation,
            curation_uri=curation_uri,
            traces=[],
        )
        snapshot = CatalogSnapshot(snapshot_id=snapshot_id, created_at="2026-10-13T00:00:00Z", source_count=1)
        source = SnapshotSource(
            snapshot_id=snapshot_id,
            id=source_id,
            declaration=declaration,
            assessment_key=key,
            latest_attempt_key=key,
            latest_attempt_status="complete",
            reason=None,
            curation=curation,
            measured_task_count=3,
        )
        with store.transaction() as tx:
            tx.table(ASSESSMENTS).add(assessment.model_dump(mode="json"))
            tx.table(ITEMS).extend(i.model_dump(mode="json") for i in items)
            tx.table(POPULATIONS).extend(
                AssessmentPopulation(pipeline_key=key, cohort=cohort, population=count, sample_count=count).model_dump(
                    mode="json"
                )
                for cohort, count in (("admitted", 2), ("excluded", 1))
            )
            tx.table(INVENTORY).add(source.model_dump(mode="json"))
            tx.table(SNAPSHOTS).add(snapshot.model_dump())
            tx.table(CURRENT).add(CurrentCatalog(name="latest", snapshot_id=snapshot_id).model_dump())


@dataclass(frozen=True)
class CatalogServices:
    database_engine: Engine

    def engine(self) -> Engine:
        return self.database_engine


def count_declaration(source_id: str) -> SourceDeclaration:
    return SourceDeclaration(
        id=source_id,
        name=source_id,
        display_name=source_id.title(),
        origin="native",
        family="count",
        tags=[],
        notes="",
        dataset_id=None,
        dataset_revision=None,
        url=None,
        type="RLVR",
        turns="Single-turn",
        is_benchmark=False,
        kind="Dataset",
        status="Available",
        pipeline=None,
    )


def publish_count_rows(root: str, rows: list[SnapshotSource]) -> None:
    with DataStore.open(root, writer_id="counts") as store:
        register_catalog(store)
        store.flush()
        with store.transaction() as tx:
            tx.table(SNAPSHOTS).add(
                CatalogSnapshot(
                    snapshot_id="counts", created_at="2026-10-13T00:00:00Z", source_count=len(rows)
                ).model_dump()
            )
            tx.table(INVENTORY).extend(row.model_dump(mode="json") for row in rows)
            tx.table(CURRENT).add(CurrentCatalog(name="latest", snapshot_id="counts").model_dump())


def test_source_task_count_is_the_published_measurement(catalog_database, catalog_query, tmp_path):
    """A published row's task count is the measurement publication wrote; an unmeasured
    source publishes null and the interface reports it as not measured."""
    publish_count_rows(
        str(tmp_path / "catalog"),
        [
            SnapshotSource(
                snapshot_id="counts",
                id="measured",
                declaration=count_declaration("measured"),
                measured_task_count=7,
                assessment_key=None,
                latest_attempt_key=None,
                latest_attempt_status="skipped",
                reason=None,
            ),
            SnapshotSource(
                snapshot_id="counts",
                id="unmeasured",
                declaration=count_declaration("unmeasured"),
                assessment_key=None,
                latest_attempt_key=None,
                latest_attempt_status="skipped",
                reason=None,
            ),
        ],
    )
    load_catalog(CurationCatalog(str(tmp_path / "catalog")), catalog_query, sft_sources=[])
    with TestClient(create_api(cast(AppletServices, CatalogServices(catalog_database)))) as client:
        sources = {row["id"]: row for row in client.get("/sources").json()["sources"]}
        assert sources["measured"]["task_count"] == 7
        assert sources["unmeasured"]["task_count"] is None


def curriculum_release(tmp_path: Path, unavailable_status: str = "insufficient_context") -> Path:
    declarations = [
        SourceDeclaration(
            id=identifier,
            name=identifier,
            display_name=identifier.upper(),
            origin="fixture",
            family="Numbers",
            tags=[],
            notes="",
            dataset_id=None,
            dataset_revision=None,
            url=None,
            type="RLVR",
            turns="Single-turn",
            is_benchmark=False,
            kind="Dataset",
            status="Available",
            pipeline=None,
        )
        for identifier in ("a", "b", "inventory")
    ]
    records = []
    for source_id, task_id, content, capability_score in (
        ("a", "one", "h1", 0.9),
        ("a", "two", "h2", 0.65),
        ("a", "three", "h3", None),
        ("b", "one", "h1", 0.9),
    ):
        records.append(
            {
                "source_id": source_id,
                "source_key": source_id + "-key",
                "task_id": task_id,
                "task_hash": source_id + task_id,
                "content_hash": content,
                "intended_use": "train",
                "population": "converted",
                "description_status": "ready" if capability_score is not None else unavailable_status,
                "description": content if capability_score is not None else "",
                "reason": "",
                "task_preview": "Count public objects.",
                "preview_truncated": False,
                "instruction_characters": 21,
                "matches": (
                    {
                        "subjects": [
                            {
                                "subject_id": "D01",
                                "facet": "subject_domain",
                                "membership_similarity": 0.9,
                                "capability_id": "add",
                                "candidates": [
                                    {
                                        "subject_id": "D01",
                                        "capability_id": "add",
                                        "similarity": capability_score,
                                        "anchor_id": "addition",
                                    }
                                ],
                            }
                        ],
                        "capabilities": [],
                    }
                    if capability_score is not None
                    else None
                ),
            }
        )
    data = tmp_path / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist(records), data)
    release = AlignmentRelease(
        release_id="first",
        created_at="2026-10-14T00:00:00Z",
        curriculum_key="curriculum-1",
        population="converted",
        sample_size=None,
        task_count=400,
        ready_count=300,
        insufficient_context_count=100 * int(unavailable_status == "insufficient_context"),
        sources=[
            {
                "source_id": identifier,
                "source_key": identifier + "-key",
                "population": "converted",
                "intended_use": "train",
                "basis": "matched",
                "task_count": count,
                "ready_count": ready,
                "insufficient_context_count": count - ready if unavailable_status == "insufficient_context" else 0,
            }
            for identifier, count, ready in (("a", 300, 200), ("b", 100, 100))
        ],
        inventory=declarations,
        nodes=[
            {
                "node_id": "subject:D01",
                "subject_id": "D01",
                "parent_id": None,
                "kind": "subject",
                "name": "Mathematics",
                "description": "Numbers",
            },
            {
                "node_id": "arithmetic",
                "subject_id": "D01",
                "parent_id": "subject:D01",
                "kind": "group",
                "name": "Arithmetic",
                "description": "Calculate",
            },
            {
                "node_id": "add",
                "subject_id": "D01",
                "parent_id": "arithmetic",
                "kind": "capability",
                "name": "Addition",
                "description": "Add numbers",
            },
        ],
        paths=[str(tmp_path / "full-corpus-not-loaded-by-atlas.parquet")],
        lineage={"alignment_root": "fixture"},
        embedding_spec={
            "model": "fixture",
            "revision": "fixture",
            "tokenizer_revision": "fixture",
            "dimensions": 2,
            "max_tokens": 512,
            "compute_dtype": "float32",
        },
    )
    path = tmp_path / "release.json"
    path.write_text(release.model_dump_json())
    statistics = []
    for source, denominator, assigned, subject_only, unavailable in (("a", 300, 100, 100, 100), ("b", 100, 100, 0, 0)):
        for metric, count in (
            ("denominator", denominator),
            ("assigned", assigned),
            ("subject_only", subject_only),
            (unavailable_status, unavailable),
        ):
            if count:
                statistics.append(dict(source_id=source, metric=metric, subject_id="", node_id="", instances=count))
        for node_id, count in (("subject:D01", assigned + subject_only), ("arithmetic", assigned), ("add", assigned)):
            statistics.append(
                dict(source_id=source, metric="placement", subject_id="D01", node_id=node_id, instances=count)
            )
        statistics.append(
            dict(source_id=source, metric="capability", subject_id="D01", node_id="subject:D01", instances=assigned)
        )
    statistics_path = tmp_path / "statistics.parquet"
    pq.write_table(pa.Table.from_pylist(statistics), statistics_path)
    coverage = CurriculumCoverage(
        coverage_id="first",
        alignment_release_id="first",
        curriculum_key="curriculum-1",
        subject_distance=0.45,
        capability_distance=0.25,
        task_count=400,
        paths=[str(statistics_path)],
        sample_paths=[str(data)],
        sample_task_count=4,
        source_sample_size=100,
        area_sample_size=10,
    )
    (tmp_path / "coverage.json").write_text(coverage.model_dump_json())
    return path


@pytest.mark.parametrize("unavailable_status", ["insufficient_context", "skipped"])
def test_curriculum_precomputed_population_samples_pagination_and_atomic_load(
    catalog_database, catalog_query, tmp_path, monkeypatch, unavailable_status
):
    monkeypatch.setattr("infra.marina.apps.rl_data_catalog.load.MAX_BATCH_BYTES", 2500)
    monkeypatch.setattr("infra.marina.apps.rl_data_catalog.load_curriculum.DELETE_BATCH_SIZE", 1)
    engine = catalog_database
    query = catalog_query

    path = curriculum_release(tmp_path, unavailable_status)
    coverage_path = tmp_path / "coverage.json"
    assert load_curriculum(str(path), str(coverage_path), query)["counts"]["tasks"] == 4
    assert load_curriculum(str(path), str(coverage_path), query)["changed"] is False
    catalog_root = str(tmp_path / "catalog")
    publish_sample(catalog_root, "graded", source_id="a")
    load_catalog(CurationCatalog(catalog_root), query, sft_sources=[])
    with TestClient(create_api(cast(AppletServices, CatalogServices(engine)))) as client:
        source = client.get("/sources").json()["sources"][0]
        assert source["task_count"] == 3
        assert source["coverage"] == {
            "example_count": 300,
            "intended_use": "train",
            "basis": "matched",
            "top_area": {"subject_id": "D01", "node_id": "subject:D01", "name": "Mathematics", "instances": 200},
        }
        assert source["assessment"]["admitted"]["grade"] == "unknown"
        first = client.get("/curriculum").json()
        assert first["totals"] == {
            "denominator": 400,
            "assigned": 200,
            "subject_only": 100,
            "out_of_scope": 0,
            "insufficient_context": 100 * int(unavailable_status == "insufficient_context"),
            "skipped": 100 * int(unavailable_status == "skipped"),
        }
        assert {row["source_id"] for row in first["sources"]} == {"a", "b", "inventory"}
        assert next(row for row in first["sources"] if row["source_id"] == "inventory")["alignment"] is None
        assert {(row["node_id"], row["count"]) for row in first["area_counts"]} == {
            ("subject:D01", 300),
            ("arithmetic", 200),
            ("add", 200),
        }
        assert first["examples"]["sample_task_count"] == 4
        default = client.get("/curriculum", params={"subject_id": "D01"}).json()
        assert default["scope_summary"] == {"subject_members": 300, "capability_matches": 200}
        source_view = client.get("/curriculum", params={"source_id": "a"}).json()
        assert source_view["totals"]["denominator"] == 300
        assert {(row["node_id"], row["count"]) for row in source_view["area_counts"]} == {
            ("subject:D01", 200),
            ("arithmetic", 100),
            ("add", 100),
        }
        assert client.get("/curriculum", params={"intended_use": "eval"}).json()["totals"]["denominator"] == 0
        source_tasks = client.get("/curriculum/tasks", params={"source_id": "b"}).json()
        assert [(row["source_id"], row["task_id"]) for row in source_tasks["tasks"]] == [("b", "one")]
        diverse = client.get("/curriculum/tasks", params={"limit": 2}).json()
        remainder = client.get("/curriculum/tasks", params={"limit": 2, "cursor": diverse["next_cursor"]}).json()
        assert [(row["source_id"], row["task_id"]) for row in diverse["tasks"] + remainder["tasks"]] == [
            ("a", "one"),
            ("b", "one"),
            ("a", "three"),
            ("a", "two"),
        ]
        assert not remainder["next_cursor"]
        params = {"node_id": "add", "subject_id": "D01", "limit": 1}
        page = client.get("/curriculum/tasks", params=params).json()
        next_page = client.get("/curriculum/tasks", params={**params, "cursor": page["next_cursor"]}).json()
        assert [(row["source_id"], row["task_id"]) for row in page["tasks"] + next_page["tasks"]] == [
            ("a", "one"),
            ("b", "one"),
        ]
        assert not next_page["next_cursor"]
        assert client.get("/curriculum/task", params={"source_id": "a", "task_id": "one"}).json()["task"]["task_preview"]
        manifest = json.loads(path.read_text())
        coverage = json.loads(coverage_path.read_text())
        path.write_text(json.dumps({**manifest, "release_id": "bad", "task_count": 401}))
        coverage_path.write_text(
            json.dumps({**coverage, "coverage_id": "bad", "alignment_release_id": "bad", "task_count": 401})
        )
        with pytest.raises(ValueError, match="population counts"):
            load_curriculum(str(path), str(coverage_path), query)
        assert client.get("/curriculum").json()["release_id"] == "first"
        path.write_text(json.dumps({**manifest, "release_id": "next", "curriculum_key": "curriculum-2"}))
        coverage_path.write_text(
            json.dumps(
                {**coverage, "coverage_id": "next", "alignment_release_id": "next", "curriculum_key": "curriculum-2"}
            )
        )
        assert load_curriculum(str(path), str(coverage_path), query)["changed"]
        shutil.rmtree(tmp_path)
        assert client.get("/curriculum").json()["release_id"] == "next"
        assert client.get("/curriculum", params={"release": "first"}).json()["release_id"] == "first"
        with engine.begin() as connection:
            connection.execute(text("DROP TABLE curriculum_matches"))
            connection.execute(text("DROP TABLE curriculum_tasks"))
        assert client.get("/curriculum").json()["totals"] == first["totals"]
        assert client.get("/sources").json()["sources"][0]["coverage"] == source["coverage"]


def test_atlas_load_serves_grades_packets_and_archive_without_object_storage(
    catalog_database, catalog_query, tmp_path: Path
) -> None:
    engine = catalog_database
    root = str(tmp_path / "catalog")
    publish_sample(root, "first")

    query = catalog_query

    loaded = load_catalog(CurationCatalog(root), query, sft_sources=[])
    assert loaded["counts"] == {"sources": 1, "assessments": 1, "populations": 2, "items": 3, "packets": 3}
    assert load_catalog(CurationCatalog(root), query, sft_sources=[])["changed"] is False
    with engine.begin() as connection:
        connection.execute(
            text(
                """
            INSERT INTO catalog_reviews (id,source_id,collection,updated_at)
            VALUES ('legacy','math','{"quality":"good","reviews":[]}'::jsonb,NOW())
        """
            )
        )
        connection.execute(
            text(
                """
            INSERT INTO review_artifacts (review_id,path,content,sha256)
            VALUES ('legacy','nested/trace.txt','saved trace','digest')
        """
            )
        )
    services = cast(AppletServices, CatalogServices(engine))
    with TestClient(create_api(services)) as client:
        inventory = client.get("/sources").json()
        assert inventory["sources"][0]["coverage"] is None
        assessment = inventory["sources"][0]["assessment"]
        assert inventory["snapshot_id"] == "first"
        assert assessment["admitted"]["grade"] == "unknown"
        assert assessment["admitted"]["verdict_counts"] == {"good": 1, "some_issues": 0, "bad": 0, "unknown": 1}
        assert assessment["excluded"]["grade"] == "bad"
        report = client.get("/assessment", params={"source_id": "math"}).json()["report"]
        assert report["assessment"]["admitted"]["missing_evidence"] == 1
        assert report["evidence"]["samples"][2]["exclusion_reason"] == "Reference contradiction"
        packet = client.get("/evidence", params={"source_id": "math", "task_id": "one"}).json()
        assert packet["packet"]["task"]["prompt"] == "Null: \u0000; Unicode: π"
        assert client.get("/evidence", params={"source_id": "math", "task_id": "other"}).status_code == 404
        assert client.get("/assessment", params={"source_id": "absent"}).status_code == 404
        assert client.get("/archive").json()["reviews"][0]["id"] == "legacy"
        assert client.get("/archive/reviews/legacy").json()["collection"]["quality"] == "good"
        assert client.get("/archive/reviews/legacy/artifacts/nested/trace.txt").text == "saved trace"
        publish_sample(root, "broken", missing_packet=True)
        with pytest.raises(FileNotFoundError):
            load_catalog(CurationCatalog(root), query, sft_sources=[])
        assert client.get("/sources").json()["snapshot_id"] == "first"
        assert client.get("/evidence", params={"source_id": "math", "task_id": "one"}).json() == packet
        publish_sample(root, "next")
        assert load_catalog(CurationCatalog(root), query, sft_sources=[])["changed"] is True
        shutil.rmtree(root)
        assert client.get("/sources").json()["snapshot_id"] == "next"
        assert client.get("/evidence", params={"source_id": "math", "task_id": "one"}).json() == packet
        assert client.get("/archive/reviews/legacy/artifacts/nested/trace.txt").text == "saved trace"


def test_a_competing_atlas_cutover_prevents_an_older_load_from_being_selected(catalog_query, tmp_path):
    older, newer = str(tmp_path / "older"), str(tmp_path / "newer")
    publish_sample(older, "older")
    publish_sample(newer, "newer")
    interrupted = False

    def overlapping_query(sql, parameters):
        nonlocal interrupted
        result = catalog_query(sql, parameters)
        if sql.startswith("INSERT INTO atlas_packets") and not interrupted:
            interrupted = True
            assert load_catalog(CurationCatalog(newer), catalog_query, sft_sources=[])["changed"]
        return result

    with pytest.raises(RuntimeError, match="Atlas selection changed"):
        load_catalog(CurationCatalog(older), overlapping_query, sft_sources=[])
    selected = catalog_query(
        "SELECT l.snapshot_id, count(p.*) AS packets FROM atlas_current c JOIN atlas_loads l USING(load_id) "
        "JOIN atlas_packets p USING(load_id) GROUP BY l.snapshot_id",
        {},
    )["rows"]
    assert selected == [{"snapshot_id": "newer", "packets": 3}]


def test_a_new_catalog_snapshot_during_import_leaves_the_serving_load_unchanged(catalog_query, tmp_path):
    root = str(tmp_path / "catalog")
    publish_sample(root, "first")
    load_catalog(CurationCatalog(root), catalog_query, sft_sources=[])
    publish_sample(root, "next")

    def changing_catalog_query(sql, parameters):
        result = catalog_query(sql, parameters)
        if sql.startswith("INSERT INTO atlas_packets"):
            publish_sample(root, "later")
        return result

    with pytest.raises(RuntimeError, match="Catalog selection changed"):
        load_catalog(CurationCatalog(root), changing_catalog_query, sft_sources=[])
    assert catalog_query("SELECT l.snapshot_id FROM atlas_current c JOIN atlas_loads l USING(load_id)", {})["rows"] == [
        {"snapshot_id": "first"}
    ]
    assert load_catalog(CurationCatalog(root), catalog_query, sft_sources=[])["changed"]


def test_atlas_cleanup_preserves_a_load_started_after_its_cutover(catalog_query, tmp_path):
    roots = [str(tmp_path / name) for name in ("baseline", "first", "later")]
    for root, name in zip(roots, ("baseline", "first", "later"), strict=True):
        publish_sample(root, name)
    load_catalog(CurationCatalog(roots[0]), catalog_query, sft_sources=[])
    staged, continue_load = Event(), Event()
    later = None

    def later_query(sql, parameters):
        result = catalog_query(sql, parameters)
        if sql.startswith("INSERT INTO atlas_packets"):
            staged.set()
            assert continue_load.wait(timeout=15)
        return result

    with ThreadPoolExecutor(max_workers=1) as executor:

        def first_query(sql, parameters):
            nonlocal later
            if sql.startswith("DELETE FROM atlas_sources") and later is None:
                later = executor.submit(load_catalog, CurationCatalog(roots[2]), later_query)
                assert staged.wait(timeout=15)
            return catalog_query(sql, parameters)

        try:
            assert load_catalog(CurationCatalog(roots[1]), first_query, sft_sources=[])["changed"]
        finally:
            continue_load.set()
        assert later is not None
        assert later.result(timeout=30)["changed"]
    assert catalog_query(
        "SELECT l.snapshot_id, count(p.*) AS packets FROM atlas_current c JOIN atlas_loads l USING(load_id) "
        "JOIN atlas_packets p USING(load_id) GROUP BY l.snapshot_id",
        {},
    )["rows"] == [{"snapshot_id": "later", "packets": 3}]


@pytest.mark.parametrize(
    "verdicts, curation_status, expected",
    [
        (["good"] * 99 + ["bad"], "completed", "good"),
        (["good"] * 80 + ["bad"] * 20, "completed", "good"),
        (["good"] * 79 + ["bad"] * 21, "completed", "bad"),
        (["good"] * 79 + ["some_issues"] * 21, "completed", "some_issues"),
        (["good"] * 80 + ["unknown"] * 20, "completed", "good"),
        (["good"] * 79 + ["unknown"] * 21, "completed", "unknown"),
        (["good", "missing_task"], "completed", "unknown"),
        ([], "completed", "bad"),
        ([], "gated", "bad"),
        ([], "incomplete", "unknown"),
    ],
)
def test_source_grade_uses_sample_fractions_and_zero_output(catalog_database, verdicts, curation_status, expected):
    with catalog_database.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO atlas_assessments VALUES
                ('load', 'pipeline', 'source', 'full', '{}'::jsonb, 'rubric',
                 :curation, 'curation-uri', '[]'::jsonb)
            """
            ),
            {"curation": json.dumps({"status": curation_status, "processed_rows": 100})},
        )
        connection.execute(
            text("INSERT INTO atlas_populations VALUES ('load', 'pipeline', 'admitted', :count, :count)"),
            {"count": len(verdicts)},
        )
        for index, verdict in enumerate(verdicts):
            connection.execute(
                text(
                    """
                    INSERT INTO atlas_items VALUES
                    ('load', 'pipeline', :id, 'admitted', 'reviewed', :verdict, 'finding',
                     '[]'::jsonb, 'packet-uri', :has_task, '[]'::jsonb, NULL)
                """
                ),
                {
                    "id": str(index),
                    "verdict": "good" if verdict == "missing_task" else verdict,
                    "has_task": verdict != "missing_task",
                },
            )
        row = connection.execute(text("SELECT grade, good_fraction FROM atlas_cohort_summary")).mappings().one()
    assert row["grade"] == expected
    if verdicts == ["good"] * 99 + ["bad"]:
        assert row["good_fraction"] == 0.99


def sft_mixing(rows: int, conversations: int) -> SftMixingStats:
    """A mixing summary over ``conversations`` retained single-turn conversations of 100 tokens."""
    measurements = SftMixingMeasurements()
    for _ in range(conversations):
        measurements.add(ConversationMeasurement(token_length=100, supervised_tokens=50, turns=1, language_id="und"))
    return measurements.stats(rows=rows)


def sft_content_qc(*, population: int, verdict: Verdict, issues: int) -> SftQcRecord:
    """A content-QC record over a 100-conversation panel of one source."""
    return SftQcRecord(
        judge_spec_id="1" * 64,
        judge_model="reviewer",
        population_size=population,
        sample_size=min(population, SFT_QC_PANEL_SIZE),
        seed=SFT_SAMPLE_SEED,
        sample_sha256="2" * 64,
        reviewed=min(population, SFT_QC_PANEL_SIZE),
        inconclusive_count=0,
        issue_count=issues,
        verdict=verdict,
        checks=tuple(sorted(SFT_QC_CHECKS)),
        findings=[
            SftQcFinding(conversation_id=f"row-{index}", verdict=Verdict.BAD, note="cut off mid-sentence")
            for index in range(issues)
        ],
    )


def sft_receipt(
    name: str,
    *,
    chat_rows: int = 1_000,
    training_rows: int = 1_000,
    revision: str | None = None,
    qc: SftQcRecord | None = None,
) -> SftPreparationReceipt:
    """A registration receipt for one registered source with the requested population."""
    repository, source_revision = registered_source_pin(name)
    evidence = SftEvidenceReference(uri=f"evidence/{name}", sha256="0" * 64)
    dropped = chat_rows - training_rows
    return SftPreparationReceipt(
        input=DatasetVariantInput(
            source_id=name,
            variant_id=name,
            repository=repository,
            revision=revision or source_revision,
            data_sha256="0" * 64,
        ),
        registry_source=name,
        implementation_sha256="0" * 64,
        stages={stage: evidence for stage in SftStage},
        status=DeconReceiptStatus.REMEDIATED if dropped else DeconReceiptStatus.CLEAN,
        decontaminated_against=SftDecontaminationEvidence(
            eval_corpus_version="corpus-1",
            items_version="items-1",
            key_width=20,
            scorer_version="scorer-1",
            cutoff=0.5,
            eval_keys_uri="s3://keys/corpus-1",
            aa=("aa/benchmark",),
            lm_eval=("lm-eval/benchmark",),
            uncheatable=("uncheatable/benchmark",),
            atlas_references=("atlas/reference",),
            matched_evals={"lm-eval/benchmark": dropped} if dropped else {},
        ),
        eval_manifests={family: evidence for family in SftEvalFamily},
        eval_policy_sha256="0" * 64,
        output_manifest=evidence,
        tokenizer=evidence,
        chat_template_sha256="0" * 64,
        input_rows=chat_rows,
        training_rows=training_rows,
        dropped_rows=dropped,
        duplicate_dropped_rows=0,
        chat_rows=chat_rows,
        normalization_counters={"conversion": {"rows": chat_rows}},
        stage_files={stage: evidence for stage in SFT_FILE_STAGES},
        training_tokens=chat_rows * 10,
        supervised_tokens=chat_rows * 5,
        mixing_stats=sft_mixing(chat_rows, training_rows),
        pii_scan=(
            SftPiiScan(
                population_size=training_rows,
                sample_size=min(training_rows, SFT_QC_PANEL_SIZE),
                seed=SFT_SAMPLE_SEED,
                sample_sha256="2" * 64 if qc is not None else "3" * 64,
                hits=[],
                kind_counts={},
            )
            if qc is not None
            else None
        ),
        qc=qc,
        training_sha256="0" * 64,
        completed_at=datetime(2026, 12, 29, tzinfo=UTC),
    )


def sft_receipts(*, chat_rows: int = 1_000, training_rows: int = 1_000) -> dict[str, SftPreparationReceipt]:
    """A receipt for every registered SFT source."""
    return {
        name: sft_receipt(name, chat_rows=chat_rows, training_rows=training_rows) for name in all_sft_registrations()
    }


def test_atlas_serves_admitted_and_excluded_sft_sources_beside_rl_rows(catalog_database, catalog_query, tmp_path):
    """Datakit SFT rows join one catalog load. Admitted rows publish the receipt's
    pin and population, excluded rows publish a typed claim with its evidence, and
    neither changes the RL row's sampled grade."""
    root = str(tmp_path / "catalog")
    publish_sample(root, "graded")
    sft = datakit_sft_inventory(sft_receipts(chat_rows=1_000, training_rows=900))
    loaded = load_catalog(CurationCatalog(root), catalog_query, sft_sources=sft)
    assert loaded["counts"]["sources"] == len(sft) + 1

    with TestClient(create_api(cast(AppletServices, CatalogServices(catalog_database)))) as client:
        sources = {row["id"]: row for row in client.get("/sources").json()["sources"]}

    assert sources["math"]["task_count"] == 3
    assert sources["math"]["assessment"]["admitted"]["grade"] == "unknown"
    assert sources["math"]["assessment"]["excluded"]["grade"] == "bad"

    admitted = [row for row in sources.values() if row["status"] == "Available" and row["type"] == "SFT"]
    excluded = [row for row in sources.values() if row["status"] == "Excluded" and row["type"] == "SFT"]
    assert len(admitted) + len(excluded) == len(sft)
    assert admitted and excluded

    for row in admitted:
        registration = row["sft_registration"]
        assert row["intended_use"] == "train"
        assert registration["status"] == "remediated"
        assert row["task_count"] == 900 == row["independent_qc"]["admitted"]
        assert row["independent_qc"]["reviewed"] == registration["chat_rows"] == 1_000
        assert (row["dataset_id"], row["dataset_revision"]) == registered_source_pin(registration["registry_source"])
        receipt_uri = all_sft_registrations()[registration["registry_source"]].receipt_uri
        assert row["independent_qc"]["evidence_url"] == filer_url(receipt_uri)
        assert row["assessment"]["status"] == "skipped"

    for row in excluded:
        claim = row["exclusion_claims"][0]
        assert claim["reason"] in {reason.value for reason in ExclusionReason}
        assert claim["label"] and claim["detail"]
        assert claim["evidence_url"].startswith("https://")
        assert row["intended_use"] == "train"
        assert row["independent_qc"] is None
        assert row["task_count"] is None
        assert row["assessment"]["status"] == "skipped"


def test_a_content_qc_record_is_the_rows_independent_qc_and_never_excludes_it():
    """A review reports the source: its verdict reaches the served row unchanged, with
    its PII findings beside it, and a bad verdict leaves the source Available."""
    name = "matlab-questions-answers"
    receipts = sft_receipts(chat_rows=1_000, training_rows=900)
    receipt = sft_receipt(
        name,
        chat_rows=1_000,
        training_rows=900,
        qc=sft_content_qc(population=900, verdict=Verdict.BAD, issues=60),
    )
    assert receipt.pii_scan is not None
    receivers = receipt.pii_scan.model_copy(
        update={
            "hits": [
                SftPiiHit(kind=SftPiiKind.EMAIL, conversation_id="row-0", message_index=1, matches=1, characters=21)
            ],
            "kind_counts": {SftPiiKind.EMAIL: 1},
        }
    )
    receipts[name] = receipt.model_copy(update={"pii_scan": receivers})
    rows = datakit_sft_inventory(receipts)
    row = next(row for row in rows if row.declaration.name == name)
    assert row.declaration.status == "Available"
    qc = row.declaration.independent_qc
    assert qc is not None
    assert (qc.verdict, qc.reviewed, qc.admitted) == (Verdict.BAD, SFT_QC_PANEL_SIZE, None)
    assert qc.method.startswith("Datakit SFT registration receipt content QC by reviewer")
    assert qc.evidence_url == filer_url(all_sft_registrations()[name].receipt_uri)
    assert row.declaration.sft_registration == receipts[name]
    # The PII finding is published beside the review and changes neither the verdict nor the status.
    assert row.declaration.sft_registration.pii_scan.hits[0].kind is SftPiiKind.EMAIL
    assert row.measured_task_count == 900


def test_the_atlas_load_refuses_a_qc_record_that_cites_an_undefined_reviewer():
    receipts = sft_receipts(chat_rows=1_000, training_rows=900)
    name = "matlab-questions-answers"
    receipts[name] = sft_receipt(
        name,
        chat_rows=1_000,
        training_rows=900,
        qc=sft_content_qc(population=900, verdict=Verdict.GOOD, issues=0),
    )
    registrations = all_sft_registrations()
    stored = {key: receipt.model_dump_json() for key, receipt in receipts.items()}
    stored[name] = json.dumps(
        {
            **json.loads(stored[name]),
            "qc": {**json.loads(stored[name])["qc"], "judge_spec_id": "9" * 64},
        }
    )
    by_uri = {registration.receipt_uri: key for key, registration in registrations.items()}
    with pytest.raises(ValueError, match="cites an undefined SFT reviewer"):
        read_sft_receipts(registrations, lambda uri: stored[by_uri[uri]].encode())


def test_a_published_sft_row_carries_the_receipt_and_review_that_admitted_it():
    """SFT mixing and licensing read the row the registration already publishes, so the
    projection hands back the receipt's own mixing summary and the review unchanged."""
    receipts = sft_receipts(chat_rows=1_000, training_rows=900)
    rows = datakit_sft_inventory(receipts)
    admitted = [row for row in rows if row.declaration.status == "Available"]
    assert len(admitted) == len(all_sft_registrations())
    for row in admitted:
        name = row.declaration.name
        assert row.declaration.sft_registration == receipts[name]
        review = row.declaration.sft_license_review
        assert review is not None and review.disposition == "admit"
        assert review.declared_license == row.declaration.sft_license
        assert row.declaration.exclusion_claims == []
    # The typed summary has to survive the row's JSON encoding into the declaration column.
    payload = admitted[0].row()["declaration"]
    assert payload["sft_registration"]["mixing_stats"]["turns_per_conversation"]["mean"] == 1.0
    assert payload["sft_license_review"]["disposition"] == "admit"


def test_a_registered_source_its_license_review_excludes_publishes_claims_without_a_population():
    """A card license the policy leaves unestablished withholds the row: no population, no
    receipt, and the review's typed claim carries its pinned evidence."""
    registration = all_sft_registrations()["matlab-questions-answers"]
    unestablished = replace(registration, license="other")
    decision = review_sft_license(unestablished, teacher_models=(), teacher_licenses=unresolved_teacher_license)
    assert not decision.admitted

    row = license_blocked_sft_source(unestablished, decision)
    assert row.declaration.status == "Excluded"
    assert row.measured_task_count is None
    assert row.declaration.sft_registration is None
    assert [claim.reason for claim in row.declaration.exclusion_claims] == [ExclusionReason.LICENSE_NOT_ESTABLISHED]
    assert row.declaration.exclusion_claims[0].evidence_url.startswith("https://huggingface.co/datasets/")
    assert row.declaration.sft_license_review == decision.review
    assert (row.declaration.dataset_id, row.declaration.dataset_revision) == (
        registration.hf_repo,
        registration.revision,
    )


def test_a_changed_sft_inventory_alone_selects_a_new_atlas_load(catalog_database, catalog_query, tmp_path):
    """Registering or dropping an SFT source refreshes Atlas even when the curation
    snapshot it is loaded beside has not changed."""
    root = str(tmp_path / "catalog")
    publish_sample(root, "graded")
    sft = datakit_sft_inventory(sft_receipts())
    assert load_catalog(CurationCatalog(root), catalog_query, sft_sources=sft)["changed"] is True
    assert load_catalog(CurationCatalog(root), catalog_query, sft_sources=sft)["changed"] is False
    assert load_catalog(CurationCatalog(root), catalog_query, sft_sources=sft[:-1])["changed"] is True

    with TestClient(create_api(cast(AppletServices, CatalogServices(catalog_database)))) as client:
        served = {row["id"] for row in client.get("/sources").json()["sources"]}
    assert sft[-1].id not in served
    assert {row.id for row in sft[:-1]} | {"math"} == served


def test_a_serving_load_is_current_only_for_its_snapshot_and_sft_inventory():
    """A catalog whose publication predates SFT tracking (null digest) reloads once,
    and a re-published SFT registry reloads without a new curation snapshot."""
    current = {"catalog_root": "root", "snapshot_id": "graded", "sft_inventory_sha256": "a" * 64}
    assert load_is_current(current, catalog_root="root", snapshot_id="graded", sft_inventory_sha256="a" * 64)
    assert not load_is_current(current, catalog_root="root", snapshot_id="graded", sft_inventory_sha256="b" * 64)
    assert not load_is_current(
        {**current, "sft_inventory_sha256": None},
        catalog_root="root",
        snapshot_id="graded",
        sft_inventory_sha256="a" * 64,
    )
    assert not load_is_current(None, catalog_root="root", snapshot_id="graded", sft_inventory_sha256="a" * 64)


def test_a_receipt_must_cover_the_source_it_registers(tmp_path):
    """Atlas publishes the receipt's own pin and name, so a receipt written for
    another pin or another source is refused instead of shown."""
    registration = all_sft_registrations()["matlab-questions-answers"]
    path = tmp_path / "receipt.json"

    def read(_uri: str) -> bytes:
        return path.read_bytes()

    path.write_text(sft_receipt(registration.registry_source).model_dump_json())
    receipts = read_sft_receipts({registration.registry_source: registration}, read)
    assert set(receipts) == {registration.registry_source}

    path.write_text(sft_receipt(registration.registry_source, revision="1" * 40).model_dump_json())
    with pytest.raises(ValueError, match="another dataset pin"):
        read_sft_receipts({registration.registry_source: registration}, read)

    path.write_text(
        sft_receipt(registration.registry_source)
        .model_copy(update={"registry_source": "another-source"})
        .model_dump_json()
    )
    with pytest.raises(ValueError, match="names another source"):
        read_sft_receipts({registration.registry_source: registration}, read)
