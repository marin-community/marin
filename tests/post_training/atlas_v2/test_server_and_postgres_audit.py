# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for real localhost HTTP compat_probe, origin/main E2E, and snapshot immutability."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from experiments.post_training.atlas_v2.adapters.marina_release import (
    DistMeasurementAssetValidator,
    HttpApiProber,
)
from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.clean_room import (
    LiveSourceSnapshot,
    recreate_catalog_clean_room,
)
from experiments.post_training.atlas_v2.cli import cli
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    PostFlipSmokeFailedError,
    SourceStatus,
)
from experiments.post_training.atlas_v2.projection import project_api_sources, project_api_status
from experiments.post_training.atlas_v2.runner import (
    ReleaseDeps,
    run_batch_pipeline,
    run_release_pipeline,
)
from experiments.post_training.atlas_v2.server import LocalAtlasServerFactory
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from experiments.post_training.task_curation.datasets.skyrl import math as skyrl_math
from tests.post_training.atlas_v2.support import (
    FakePlaywrightRunner,
    make_per_source_deps,
    write_jsonl_fixture,
)


def test_real_localhost_http_release_pipeline_and_snapshot_immutability(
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
    release_deps = ReleaseDeps(
        store=object_store,
        asset_validator=DistMeasurementAssetValidator(dist_dir),
        server_factory=LocalAtlasServerFactory(atlas_db),
        api_prober=HttpApiProber(),
        playwright=FakePlaywrightRunner(),
    )

    rel_1 = run_release_pipeline(
        db=atlas_db,
        deps=release_deps,
        specs=[],
        main_commit_sha="1" * 40,
        stage_commit_sha="1" * 40,
    )
    current = atlas_db.get_atlas_current()
    assert current is not None and current.load_id == rel_1.load_id

    # Mutating the registry AFTER snapshot must NOT alter projections of rel_1.load_id!
    with atlas_db.transaction() as tx:
        tx.set_source_status("src/excl-1", SourceStatus.EXCLUDED, exclusion_reason="grader-broken")
    projected_status = project_api_status(atlas_db, rel_1.load_id)
    assert projected_status["excluded_by_reason"] == {"license-ban": 1}
    projected_sources = {s["id"]: s for s in project_api_sources(atlas_db, rel_1.load_id)["sources"]}
    assert projected_sources["src/excl-1"]["exclusion_reason"] == "license-ban"

    # A subsequent release failing post-flip Playwright smoke rolls back cleanly to rel_1.load_id.
    bad_live_deps = ReleaseDeps(
        store=object_store,
        asset_validator=DistMeasurementAssetValidator(dist_dir),
        server_factory=LocalAtlasServerFactory(atlas_db),
        api_prober=HttpApiProber(),
        playwright=FakePlaywrightRunner(fail_on_prefix="https://atlas.oa.dev"),
    )
    with pytest.raises(PostFlipSmokeFailedError):
        run_release_pipeline(
            db=atlas_db,
            deps=bad_live_deps,
            specs=[],
            main_commit_sha="2" * 40,
            stage_commit_sha="2" * 40,
        )

    rolled = atlas_db.get_atlas_current()
    assert rolled is not None and rolled.load_id == rel_1.load_id


def test_real_origin_main_source_end_to_end_through_real_http_compat_probe(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    real_raw = skyrl_math.sources()[0]
    sha = "a" * 40
    spec = convert_rl_data_source(real_raw, spec_commit_sha=sha)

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
    )
    rel = run_release_pipeline(
        db=atlas_db,
        deps=release_deps,
        specs=[spec],
        main_commit_sha=sha,
        stage_commit_sha=sha,
    )
    assert atlas_db.get_atlas_current() is not None
    assert rel.snapshot_receipt.output_ref["available_sources"] == 1


def test_cli_run_source_end_to_end() -> None:
    runner = CliRunner()
    res = runner.invoke(cli, ["run-source", "--source", "AI-MO:numina_math", "--no-playwright"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["source_id"] == "AI-MO:numina_math"
    assert payload["final_status"] == "Available"
    assert len(payload["executed_stages"]) == 9
    assert payload["compat_probe_routes"] == ["/", "/status.html", "/difficulty.html", "/curriculum.html"]
