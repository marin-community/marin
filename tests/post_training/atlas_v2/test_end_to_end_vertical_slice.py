# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end vertical slice tests for Atlas v2 (Stages 0..9 + Release 1..3 + CLI)."""

import json
from pathlib import Path

from click.testing import CliRunner

from experiments.post_training.atlas_v2.cli import cli
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    PER_SOURCE_STAGES,
    SourceStatus,
    StageName,
)
from experiments.post_training.atlas_v2.runner import (
    run_batch_pipeline,
    run_release_pipeline,
)
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import (
    FakeMarinaClient,
    FakePlaywrightRunner,
    make_per_source_deps,
    make_release_deps,
    make_source,
    write_jsonl_fixture,
)


def test_vertical_slice_ingest_to_flip_live_and_idempotent_rerun(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(
        tmp_path / "upstream_math",
        [
            {"task_id": "t1", "prompt": "What is 2 + 2?", "answer": "4", "reference_solution": "4"},
            {"task_id": "t2", "prompt": "what is   2 + 2?  ", "answer": "4", "reference_solution": "4"},
            {"task_id": "t3", "prompt": "What is 3 * 7?", "answer": "21", "reference_solution": "21"},
        ],
    )
    source = make_source(source_id="demo/math-tiny", repo="demo/math-tiny")
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/math-tiny": fixture_dir},
        licenses_by_repo={"demo/math-tiny": ("Apache-2.0",)},
    )

    batch = run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[source],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    assert len(batch.outcomes) == 1
    outcome = batch.outcomes[0]
    assert outcome.final_status == SourceStatus.AVAILABLE
    assert outcome.executed_stages == list(PER_SOURCE_STAGES)
    assert outcome.receipts[StageName.DEDUP].output_ref["unique_tasks"] == 2
    assert outcome.receipts[StageName.DEDUP].output_ref["within_source_duplicates"] == 1
    assert outcome.receipts[StageName.DEDUP].output_ref["has_oracle"] is True
    assert outcome.receipts[StageName.DEDUP].output_ref["assigned_backend"] == "local"
    assert outcome.receipts[StageName.RUNTIME_CHECK].output_ref["oracle_status"] == "tested"
    assert outcome.receipts[StageName.COMMIT_DB].output_ref["final_task_count"] == 2
    assert batch.action_list == []

    # Second run is a pure no-op: zero stages execute because all 9 valid receipts exist.
    rerun = run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[source],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    assert rerun.outcomes[0].executed_stages == []

    # Release Stages 1 -> 2 -> 3
    marina = FakeMarinaClient()
    playwright = FakePlaywrightRunner()
    rel_deps = make_release_deps(store=object_store, playwright=playwright, marina=marina)

    release = run_release_pipeline(
        db=atlas_db,
        deps=rel_deps,
        specs=[source],
        candidate_app_sha="app111111111111",
        main_commit_sha="1" * 40,
        stage_commit_sha="1" * 40,
    )
    current = atlas_db.get_atlas_current()
    assert current is not None
    assert current.load_id == release.load_id
    assert current.app_sha == "app111111111111"
    assert len(marina.released) == 1
    assert release.snapshot_receipt.output_ref["available_sources"] == 1
    assert release.snapshot_receipt.output_ref["total_tasks"] == 2
    assert release.compat_probe_receipt.output_ref["routes_verified"] == 4

    # Idempotent re-release of the exact same (load_id, app_sha) short-circuits.
    release_same = run_release_pipeline(
        db=atlas_db,
        deps=rel_deps,
        specs=[source],
        candidate_app_sha="app111111111111",
        main_commit_sha="1" * 40,
        stage_commit_sha="1" * 40,
    )
    assert release_same.load_id == release.load_id
    assert release_same.flip_live_receipt.receipt_id == release.flip_live_receipt.receipt_id
    assert len(marina.released) == 1

    # Data-only release (new source -> new load_id, same app_sha) skips Marina deploy.
    fixture_dir_2 = write_jsonl_fixture(
        tmp_path / "upstream_math_2",
        [{"task_id": "t9", "prompt": "What is 10 - 3?", "answer": "7"}],
    )
    source_2 = make_source(source_id="demo/math-tiny-2", repo="demo/math-tiny-2")
    deps_2 = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/math-tiny": fixture_dir, "demo/math-tiny-2": fixture_dir_2},
        licenses_by_repo={"demo/math-tiny": ("Apache-2.0",), "demo/math-tiny-2": ("MIT",)},
    )
    run_batch_pipeline(
        db=atlas_db,
        deps=deps_2,
        specs=[source, source_2],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    release_data_only = run_release_pipeline(
        db=atlas_db,
        deps=rel_deps,
        specs=[source, source_2],
        candidate_app_sha="app111111111111",
        main_commit_sha="1" * 40,
        stage_commit_sha="1" * 40,
    )
    assert release_data_only.load_id != release.load_id
    assert release_data_only.snapshot_receipt.output_ref["available_sources"] == 2
    assert len(marina.released) == 1


def test_cli_status_revoke_and_current_roundtrip(tmp_path: Path) -> None:
    db_file = tmp_path / "atlas.sqlite"
    db = LocalAtlasDb(db_file)
    store = LocalObjectStore(tmp_path / "store")
    fixture_dir = write_jsonl_fixture(
        tmp_path / "upstream",
        [{"task_id": "t1", "prompt": "Solve x + 1 = 3", "answer": "2"}],
    )
    source = make_source(source_id="demo/cli-test", repo="demo/cli-test")
    deps = make_per_source_deps(
        store=store,
        fixtures_by_repo={"demo/cli-test": fixture_dir},
        licenses_by_repo={"demo/cli-test": ("MIT",)},
    )
    run_batch_pipeline(
        db=db,
        deps=deps,
        specs=[source],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    db.close()

    runner = CliRunner()
    status_res = runner.invoke(cli, ["status", "--dsn", str(db_file), "--source", "demo/cli-test"])
    assert status_res.exit_code == 0
    assert json.loads(status_res.output)["status"] == "Available"

    revoke_res = runner.invoke(
        cli,
        [
            "revoke",
            "--dsn",
            str(db_file),
            "--source",
            "demo/cli-test",
            "--stage",
            "decontaminate",
            "--reason",
            "benchmark corpus bump",
        ],
    )
    assert revoke_res.exit_code == 0
    revoked_payload = json.loads(revoke_res.output)
    assert revoked_payload["demoted_from_available"] is True
    assert set(revoked_payload["revoked_stages"]) == {"decontaminate", "commit_db"}

    after_status = runner.invoke(cli, ["status", "--dsn", str(db_file), "--source", "demo/cli-test"])
    assert json.loads(after_status.output)["status"] == "Pending"
