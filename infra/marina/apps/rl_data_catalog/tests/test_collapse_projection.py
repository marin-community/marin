# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The served catalog folds subset sources under the parent the duplicate map elected."""

import hashlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marina.applets import AppletServices
from marina.db import UrlDatabase, engine_for
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from starlette.testclient import TestClient

from infra.marina.apps.rl_data_catalog.server.app import create_api, migrate
from infra.marina.apps.rl_data_catalog.server.collapse import (
    apply_collapse_schema,
    collapse_counts,
    collapse_groups,
    collapse_members,
    load_collapse_groups,
)
from infra.marina.apps.rl_data_catalog.server.dedup import SourceDedupCounts, load_dedup_snapshot
from infra.marina.apps.rl_data_catalog.sync_dedup import read_snapshot, sync
from taskcompendium.source_fingerprints import (
    CollapseRule,
    SourceContainment,
    collapse_contained_sources,
    duplicate_group_id,
)

APP = "rl_data_catalog"


def stats(source_id: str, *, raw: int, unique: int, exact: int = 0, subset: int = 0) -> SourceDedupCounts:
    return SourceDedupCounts(
        source_id=source_id,
        raw_task_count=raw,
        unique_task_count=unique,
        duplicate_task_count=raw - unique,
        exact_duplicate_count=exact,
        subset_duplicate_count=subset,
    )


def write_snapshot(prefix: Path, source_stats: Sequence[SourceDedupCounts], members: Sequence[tuple[str, str]]):
    """Write a duplicate-map snapshot whose member rows name the canonical owner of each duplicate task."""
    rows = [
        {
            "cluster_id": f"cluster-{index}",
            "canonical_source_id": owner,
            "canonical_task_id": f"task-{index}",
            "member_source_id": member,
            "member_task_id": f"task-{index}",
            "is_canonical": False,
            "match_type": "exact_dedup_key",
            "exact_dedup_key": "key",
            "subset_content_hash": "hash",
        }
        for index, (member, owner) in enumerate(members)
    ]
    buffer = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows), buffer, compression="zstd")
    map_bytes = buffer.getvalue().to_pybytes()
    (prefix / "duplicate_map.parquet").write_bytes(map_bytes)
    digest = hashlib.sha256(map_bytes).hexdigest()
    with (prefix / "source_stats.parquet").open("wb") as f:
        pq.write_table(pa.Table.from_pylist([row.__dict__ for row in source_stats]), f)
    manifest = {
        "raw_total_tasks": sum(row.raw_task_count for row in source_stats),
        "unique_total_tasks": sum(row.unique_task_count for row in source_stats),
        "exact_duplicate_tasks": sum(row.exact_duplicate_count for row in source_stats),
        "subset_duplicate_tasks": sum(row.subset_duplicate_count for row in source_stats),
        "duplicate_map_uri": str(prefix / "duplicate_map.parquet"),
        "duplicate_map_sha256": digest,
    }
    (prefix / "manifest.json").write_text(json.dumps(manifest))
    return digest


def stage_load(engine: Engine, sources: dict[str, str]) -> str:
    """Stage and serve a load whose declarations carry the given display name and status."""
    load_id = uuid4().hex
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO atlas_loads (load_id, catalog_root, snapshot_id, created_at)
                VALUES (:load_id, 's3://catalog/fixture', :snapshot_id, NOW())
            """
            ),
            {"load_id": load_id, "snapshot_id": f"snapshot-{load_id}"},
        )
        connection.execute(text("UPDATE atlas_current SET load_id = :load_id WHERE name = 'latest'"), {"load_id": load_id})
        for source_id, status in sources.items():
            connection.execute(
                text(
                    """
                    INSERT INTO atlas_sources (load_id, id, declaration, latest_attempt_status, diagnostics)
                    VALUES (:load_id, :source_id, CAST(:declaration AS JSONB), 'unassessed', '{}'::jsonb)
                """
                ),
                {
                    "load_id": load_id,
                    "source_id": source_id,
                    "declaration": json.dumps(
                        {"id": source_id, "display_name": source_id, "status": status}
                    ),
                },
            )
    return load_id


def stage_snapshot(engine: Engine, load_id: str, prefix: Path) -> str:
    """Read a fixture snapshot and apply exactly what the sync command stores for one load."""
    snapshot = read_snapshot(str(prefix), _digest(prefix))
    with engine.begin() as connection:
        load_dedup_snapshot(
            connection, load_id=load_id, totals=snapshot.totals, source_stats=snapshot.source_stats
        )
        load_collapse_groups(connection, collapse_members(snapshot.collapsed))
    return load_id


def _digest(prefix: Path) -> str:
    return hashlib.sha256((prefix / "duplicate_map.parquet").read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def engine(database_url: str) -> Iterator[Engine]:
    engine = engine_for(UrlDatabase(url=database_url), APP)
    with engine.begin() as connection:
        migrate(connection)
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def client(engine: Engine, database_url: str) -> Iterator[TestClient]:
    services = AppletServices(uuid4(), 1, UrlDatabase(url=database_url), APP, "", APP, assume_role=False)
    with TestClient(create_api(services)) as test_client:
        yield test_client


def test_a_subset_source_is_nested_under_its_parent_and_stops_counting_as_available(
    engine: Engine, client: TestClient, tmp_path: Path
):
    load_id = stage_load(engine, {"parent-source": "Available", "subset-source": "Available"})
    write_snapshot(
        tmp_path,
        [stats("parent-source", raw=1_000, unique=1_000), stats("subset-source", raw=100, unique=0, exact=100)],
        [("subset-source", "parent-source")] * 100,
    )
    stage_snapshot(engine, load_id, tmp_path)

    payload = client.get("/sources").json()
    sources = {source["id"]: source for source in payload["sources"]}

    assert sources["subset-source"]["duplicate_group"]["canonical_source_id"] == "parent-source"
    assert sources["subset-source"]["duplicate_group"]["group_id"] == "overlap:parent-source"
    assert sources["parent-source"]["duplicate_group"]["canonical_source_id"] == "parent-source"
    assert payload["counts"] == {"sources": 2, "available": 1, "collapsed": 1, "groups": 1}
    assert client.get("/status").json()["collapsed_sources"] == 1


def test_a_near_subset_above_the_threshold_folds_and_below_it_stays_a_top_level_row(
    engine: Engine, client: TestClient, tmp_path: Path
):
    load_id = stage_load(engine, {"parent-source": "Available", "near-source": "Available"})
    write_snapshot(
        tmp_path,
        [stats("parent-source", raw=1_000, unique=1_000), stats("near-source", raw=100, unique=4, exact=96)],
        [("near-source", "parent-source")] * 96,
    )
    stage_snapshot(engine, load_id, tmp_path)
    assert client.get("/sources").json()["counts"]["collapsed"] == 1

    shared_load = stage_load(engine, {"parent-source": "Available", "shared-source": "Available"})
    shared = Path(tmp_path) / "shared"
    shared.mkdir()
    write_snapshot(
        shared,
        [stats("parent-source", raw=1_000, unique=1_000), stats("shared-source", raw=100, unique=6, exact=94)],
        [("shared-source", "parent-source")] * 94,
    )
    stage_snapshot(engine, shared_load, shared)

    payload = client.get("/sources").json()
    assert {source["id"]: source["duplicate_group"] for source in payload["sources"]}["shared-source"] is None
    assert payload["counts"] == {"sources": 2, "available": 2, "collapsed": 0, "groups": 0}


def test_the_collapse_rule_names_the_share_and_the_rule_that_folded_each_source():
    collapsed = collapse_contained_sources(
        [
            SourceContainment(source_id="parent", raw_task_count=1_000),
            SourceContainment(source_id="subset", raw_task_count=100, duplicate_owner_counts={"parent": 100}),
            SourceContainment(source_id="near", raw_task_count=200, duplicate_owner_counts={"parent": 195}),
        ]
    )

    assert [(row.source_id, row.parent_source_id, row.rule) for row in collapsed] == [
        ("near", "parent", CollapseRule.CONTAINMENT),
        ("subset", "parent", CollapseRule.CONTAINMENT),
    ]
    assert [row.duplicate_share for row in collapsed] == pytest.approx([0.975, 1.0])


def test_the_command_stores_the_collapse_with_the_dedup_snapshot(tmp_path: Path):
    prefix = tmp_path / "snapshot"
    prefix.mkdir()
    write_snapshot(
        prefix,
        [stats("parent-source", raw=1_000, unique=1_000), stats("subset-source", raw=100, unique=0, exact=100)],
        [("subset-source", "parent-source")] * 100,
    )
    dsn = f"sqlite:///{tmp_path / 'catalog.db'}"

    summary = sync(read_snapshot(str(prefix), _digest(prefix)), dsn=dsn, load_id="load-1", dry_run=False)

    engine = create_engine(dsn)
    with engine.connect() as connection:
        counts = collapse_counts(connection)
        groups = collapse_groups(connection)
    engine.dispose()

    assert summary["collapsed_sources"] == 1
    assert summary["duplicate_groups"] == 1
    assert counts == {"collapsed": 1, "groups": 1}
    assert groups["subset-source"]["canonical_source_id"] == "parent-source"


def test_the_group_rows_round_trip_on_a_local_sqlite_copy():
    engine = create_engine("sqlite://")
    collapsed = collapse_contained_sources(
        [
            SourceContainment(source_id="AI-MO:numina_math", raw_task_count=1_000),
            SourceContainment(
                source_id="EleutherAI:hendrycks_math",
                raw_task_count=100,
                duplicate_owner_counts={"AI-MO:numina_math": 100},
            ),
        ]
    )
    with engine.begin() as connection:
        apply_collapse_schema(connection)
        load_collapse_groups(connection, collapse_members(collapsed))
        groups = collapse_groups(connection)
        counts = collapse_counts(connection)

    assert counts == {"collapsed": 1, "groups": 1}
    assert groups["EleutherAI:hendrycks_math"]["group_id"] == duplicate_group_id("AI-MO:numina_math")
    assert groups["AI-MO:numina_math"]["members"] == [
        {"source_id": "AI-MO:numina_math", "overlap_with_canonical": 1.0, "relation": "canonical_parent"},
        {"source_id": "EleutherAI:hendrycks_math", "overlap_with_canonical": 1.0, "relation": "cross_source_overlap"},
    ]
