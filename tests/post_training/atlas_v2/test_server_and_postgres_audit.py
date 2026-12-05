# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for real localhost HTTP compat_probe, origin/main E2E, and PostgreSQL 15+ SQL audit."""

import ast
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.dialects import postgresql

from experiments.post_training.atlas_v2.adapters.marina_release import (
    DistMeasurementAssetValidator,
    HttpApiProber,
)
from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.clean_room import (
    LiveSourceSnapshot,
    recreate_catalog_clean_room,
)
from experiments.post_training.atlas_v2.db import SCHEMA_SQL_PATH, LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    PostFlipSmokeFailedError,
    SourceStatus,
)
from experiments.post_training.atlas_v2.runner import (
    ReleaseDeps,
    run_batch_pipeline,
    run_release_pipeline,
)
from experiments.post_training.atlas_v2.server import LocalAtlasServerFactory
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from experiments.post_training.task_curation.datasets.skyrl import math as skyrl_math
from tests.post_training.atlas_v2.support import (
    FakeMarinaClient,
    FakePlaywrightRunner,
    make_per_source_deps,
    write_jsonl_fixture,
)


def test_real_localhost_http_release_pipeline_and_post_flip_rollback(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    snapshots = [
        LiveSourceSnapshot(source_id="src/avail-1", status=SourceStatus.AVAILABLE, task_count=250),
        LiveSourceSnapshot(source_id="src/avail-2", status=SourceStatus.AVAILABLE, task_count=150),
        LiveSourceSnapshot(source_id="src/excl-1", status=SourceStatus.EXCLUDED, primary_exclusion_reason="license-ban"),
        LiveSourceSnapshot(source_id="src/pend-1", status=SourceStatus.PENDING, stage_label="Intake queued"),
        LiveSourceSnapshot(
            source_id="src/depr-1",
            status=SourceStatus.DEPRECATED,
            replacement_source_id="src/avail-1",
            task_count=100,
        ),
    ]
    recreate_catalog_clean_room(db=atlas_db, snapshots=snapshots)

    dist_dir = Path("infra/marina/apps/rl_data_catalog/dist")
    marina = FakeMarinaClient()
    release_deps = ReleaseDeps(
        store=object_store,
        asset_validator=DistMeasurementAssetValidator(dist_dir),
        server_factory=LocalAtlasServerFactory(atlas_db),
        api_prober=HttpApiProber(),
        playwright=FakePlaywrightRunner(),
        marina=marina,
    )

    rel_1 = run_release_pipeline(
        db=atlas_db,
        deps=release_deps,
        specs=[],
        candidate_app_sha="app_real_http_111111",
        main_commit_sha="1" * 40,
        stage_commit_sha="1" * 40,
    )
    current = atlas_db.get_atlas_current()
    assert current is not None
    assert current.load_id == rel_1.load_id
    assert current.app_sha == "app_real_http_111111"
    rev_1 = current.marina_revision

    # Post-flip Playwright failure must automatically roll back atlas_current and Marina revision.
    bad_live_deps = ReleaseDeps(
        store=object_store,
        asset_validator=DistMeasurementAssetValidator(dist_dir),
        server_factory=LocalAtlasServerFactory(atlas_db),
        api_prober=HttpApiProber(),
        playwright=FakePlaywrightRunner(fail_on_prefix="https://atlas.oa.dev"),
        marina=marina,
    )
    with pytest.raises(PostFlipSmokeFailedError):
        run_release_pipeline(
            db=atlas_db,
            deps=bad_live_deps,
            specs=[],
            candidate_app_sha="app_real_http_222222",
            main_commit_sha="1" * 40,
            stage_commit_sha="1" * 40,
        )

    rolled = atlas_db.get_atlas_current()
    assert rolled is not None
    assert rolled.load_id == rel_1.load_id
    assert rolled.app_sha == "app_real_http_111111"
    assert rolled.marina_revision == rev_1
    assert marina.rolled_back == [("rl_data_catalog", rev_1)]


def test_real_origin_main_source_end_to_end_through_real_http_compat_probe(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    real_raw = skyrl_math.sources()[0]
    sha = "a" * 40
    spec = convert_rl_data_source(real_raw, spec_commit_sha=sha)

    # Provide a local parquet fixture matching the converted spec's upstream repo & source_format.
    fixture_dir = tmp_path / "real_fixture"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    if spec.converter.source_format.value == "parquet":
        store_tmp = LocalObjectStore(fixture_dir)
        store_tmp.write_parquet_immutable(
            "tasks.parquet",
            [{"task_id": "t1", "prompt": "Solve 6 * 7", "answer": "42", "reference_solution": "42"}],
        )
    else:
        write_jsonl_fixture(
            fixture_dir,
            [{"task_id": "t1", "prompt": "Solve 6 * 7", "answer": "42", "reference_solution": "42"}],
        )

    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={spec.upstream.repo: fixture_dir},
        licenses_by_repo={spec.upstream.repo: ("Apache-2.0",)},
    )
    batch = run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[spec],
        stage_commit_sha=sha,
        main_commit_sha=sha,
    )
    assert batch.outcomes[0].final_status == SourceStatus.AVAILABLE

    release_deps = ReleaseDeps(
        store=object_store,
        asset_validator=DistMeasurementAssetValidator(Path("infra/marina/apps/rl_data_catalog/dist")),
        server_factory=LocalAtlasServerFactory(atlas_db),
        api_prober=HttpApiProber(),
        playwright=FakePlaywrightRunner(),
        marina=FakeMarinaClient(),
    )
    rel = run_release_pipeline(
        db=atlas_db,
        deps=release_deps,
        specs=[spec],
        candidate_app_sha="app_e2e_123456",
        main_commit_sha=sha,
        stage_commit_sha=sha,
    )
    assert atlas_db.get_atlas_current() is not None
    assert rel.snapshot_receipt.output_ref["available_sources"] == 1


def test_postgres_schema_and_all_postgres_queries_compile_for_pg15() -> None:
    ddl = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
    statements = [s.strip() for s in ddl.split(";") if s.strip()]
    assert len(statements) >= 12
    assert any("CREATE UNIQUE INDEX" in s and "WHERE status = 'valid'" in s for s in statements)
    assert any("atlas_duplicate_groups" in s for s in statements)

    pg_dialect = postgresql.dialect()
    for stmt in statements:
        assert stmt.count("(") == stmt.count(")"), f"Unbalanced parens in DDL: {stmt[:80]}"
        compiled = text(stmt).compile(dialect=pg_dialect)
        assert str(compiled).strip()

    # Extract every sqlalchemy text("...") literal from db.py and verify Postgres dialect compilation.
    db_src = Path("experiments/post_training/atlas_v2/db.py").read_text(encoding="utf-8")
    tree = ast.parse(db_src)
    sql_literals: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "text"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            sql_literals.append(node.args[0].value)

    assert len(sql_literals) >= 25
    for sql in sql_literals:
        assert sql.count("(") == sql.count(")"), f"Unbalanced parens in SQL: {sql[:80]}"
        compiled = text(sql).compile(dialect=pg_dialect)
        assert str(compiled).strip()
        # Ensure no bare `ANY(:param)` without explicit text[] cast.
        assert "ANY(:" not in sql, f"Uncast ANY(:param) in Postgres SQL: {sql[:100]}"
