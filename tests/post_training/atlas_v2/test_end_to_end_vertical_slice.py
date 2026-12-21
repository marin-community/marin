# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end vertical slice tests for Atlas v2 (Stages 0..9 + Release 1..3 + CLI)."""

import json
from pathlib import Path
from uuid import uuid4

import pytest
from click.testing import CliRunner

from experiments.post_training.atlas_v2.cli import cli
from experiments.post_training.atlas_v2.db import LocalAtlasDb, deprecate_source, revoke_source
from experiments.post_training.atlas_v2.models import (
    PER_SOURCE_STAGES,
    PLAYWRIGHT_ROUTES,
    SourceStatus,
    StageName,
)
from experiments.post_training.atlas_v2.projection import project_api_sources, project_api_status
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.runner import (
    run_batch_pipeline,
    run_release_pipeline,
)
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import (
    FakePlaywrightRunner,
    make_per_source_deps,
    make_release_deps,
    make_source,
    write_jsonl_fixture,
)


def test_vertical_slice_ingest_to_flip_live_and_removed_source_reconciliation(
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
    outcome = batch.outcomes[0]
    assert outcome.final_status == SourceStatus.AVAILABLE
    assert outcome.executed_stages == list(PER_SOURCE_STAGES)
    assert outcome.receipts[StageName.DEDUP].output_ref["unique_tasks"] == 2
    assert outcome.receipts[StageName.DEDUP].output_ref["within_source_duplicates"] == 1
    assert outcome.receipts[StageName.DEDUP].output_ref["has_oracle"] is True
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
    playwright = FakePlaywrightRunner()
    rel_deps = make_release_deps(store=object_store, playwright=playwright)

    release = run_release_pipeline(
        db=atlas_db,
        deps=rel_deps,
        specs=[source],
        main_commit_sha="1" * 40,
        stage_commit_sha="1" * 40,
    )
    current = atlas_db.get_atlas_current()
    assert current is not None
    assert current.load_id == release.load_id
    assert release.snapshot_receipt.output_ref["available_sources"] == 1
    assert release.snapshot_receipt.output_ref["total_tasks"] == 2
    assert set(release.compat_probe_receipt.output_ref["routes_verified"]) == set(PLAYWRIGHT_ROUTES)

    # Idempotent re-release of the exact same load_id short-circuits.
    release_same = run_release_pipeline(
        db=atlas_db,
        deps=rel_deps,
        specs=[source],
        main_commit_sha="1" * 40,
        stage_commit_sha="1" * 40,
    )
    assert release_same.load_id == release.load_id
    assert release_same.flip_live_receipt.receipt_id == release.flip_live_receipt.receipt_id

    # Adding a second source cuts a new load_id; removing the first source from specs reconciles it out!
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
    release_only_2 = run_release_pipeline(
        db=atlas_db,
        deps=rel_deps,
        specs=[source_2],
        main_commit_sha="2" * 40,
        stage_commit_sha="2" * 40,
    )
    assert release_only_2.load_id != release.load_id
    assert release_only_2.snapshot_receipt.output_ref["available_sources"] == 1
    removed_row = atlas_db.get_registry_row("demo/math-tiny")
    assert removed_row is not None and removed_row.status == SourceStatus.REMOVED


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
    assert json.loads(after_status.output)["status"] == "Drifted"


def test_cli_deprecate_validation_audit_snapshot_and_enrich_overlap(tmp_path: Path) -> None:
    db_file = tmp_path / "atlas_deprecate.db"
    store_root = tmp_path / "store"
    db = LocalAtlasDb(db_file)
    store = LocalObjectStore(store_root)
    f_old = write_jsonl_fixture(
        tmp_path / "old_src",
        [{"task_id": "t1", "prompt": "What is the capital of France?", "answer": "Paris"}],
    )
    f_new = write_jsonl_fixture(
        tmp_path / "new_src",
        [
            {"task_id": "n1", "prompt": "What is the capital of France?", "answer": "Paris"},
            {"task_id": "n2", "prompt": "What is the capital of Germany?", "answer": "Berlin"},
        ],
    )
    old_src = make_source(source_id="demo/old-v1", repo="demo/old-v1")
    new_src = make_source(source_id="demo/new-v2", repo="demo/new-v2")
    deps = make_per_source_deps(
        store=store,
        fixtures_by_repo={"demo/old-v1": f_old, "demo/new-v2": f_new},
        licenses_by_repo={"demo/old-v1": ("MIT",), "demo/new-v2": ("MIT",)},
    )
    sha = "1" * 40
    run_batch_pipeline(db=db, deps=deps, specs=[old_src, new_src], stage_commit_sha=sha, main_commit_sha=sha)

    # Validation failures: self-deprecation and missing replacement fail loudly.
    with pytest.raises(ValueError, match="cannot deprecate itself"):
        deprecate_source(db, source_id="demo/old-v1", replacement_source_id="demo/old-v1", reason="self")
    with pytest.raises(ValueError, match="Unknown replacement_source_id"):
        deprecate_source(db, source_id="demo/old-v1", replacement_source_id="demo/missing", reason="missing")
    db.close()

    runner = CliRunner()

    # Exercise enrich-overlap CLI before deprecation while both sources are Available.
    overlap_res = runner.invoke(
        cli,
        ["enrich-overlap", "--dsn", str(db_file), "--storage-root", str(store_root)],
    )
    assert overlap_res.exit_code == 0, overlap_res.output
    overlap_payload = json.loads(overlap_res.stdout)
    assert overlap_payload["overlap_pairs"] == 1
    assert overlap_payload["duplicate_group_members"] == 2

    # CLI self-deprecation & missing replacement must fail with non-zero exit code.
    bad_self = runner.invoke(
        cli,
        ["deprecate", "--dsn", str(db_file), "--source", "demo/old-v1", "--replacement", "demo/old-v1", "--reason", "x"],
    )
    assert bad_self.exit_code != 0
    bad_missing = runner.invoke(
        cli,
        [
            "deprecate",
            "--dsn",
            str(db_file),
            "--source",
            "demo/old-v1",
            "--replacement",
            "demo/does-not-exist",
            "--reason",
            "x",
        ],
    )
    assert bad_missing.exit_code != 0

    # Happy path via CLI.
    dep_res = runner.invoke(
        cli,
        [
            "deprecate",
            "--dsn",
            str(db_file),
            "--source",
            "demo/old-v1",
            "--replacement",
            "demo/new-v2",
            "--reason",
            "superseded by rebuilt v2",
        ],
    )
    assert dep_res.exit_code == 0, dep_res.output
    dep_payload = json.loads(dep_res.stdout)
    assert dep_payload["status"] == "Deprecated"
    assert dep_payload["previous_status"] == "Available"
    assert dep_payload["replacement_source_id"] == "demo/new-v2"

    # Verify DB state, immutable audit event, rejection of deprecated replacement, and snapshot freeze.
    db2 = LocalAtlasDb(db_file)
    try:
        reg_old = db2.get_registry_row("demo/old-v1")
        assert reg_old is not None
        assert reg_old.status == SourceStatus.DEPRECATED
        assert reg_old.replacement_source_id == "demo/new-v2"
        assert reg_old.exclusion_reason is None

        audits = db2.list_source_audit_events("demo/old-v1")
        assert len(audits) == 1
        assert audits[0]["event_type"] == "deprecate"
        assert audits[0]["replacement_source_id"] == "demo/new-v2"
        assert audits[0]["reason"] == "superseded by rebuilt v2"

        # Replacement that is itself Deprecated must be rejected.
        with pytest.raises(ValueError, match="itself Deprecated"):
            deprecate_source(db2, source_id="demo/new-v2", replacement_source_id="demo/old-v1", reason="cycle")

        snap = run_snapshot_db(
            db=db2,
            specs=[old_src, new_src],
            run_id=uuid4(),
            iris_job_id=None,
            stage_commit_sha=sha,
            main_commit_sha=sha,
        )
        load_id = str(snap.output_ref["load_id"])
        assert snap.output_ref["deprecated_sources"] == 1
        assert project_api_status(db2, load_id)["status_counts"]["Deprecated"] == 1
        by_id = {row["id"]: row for row in project_api_sources(db2, load_id)["sources"]}
        assert by_id["demo/old-v1"]["status"] == "Deprecated"
        assert by_id["demo/old-v1"]["replacement_source_id"] == "demo/new-v2"

        revoke_source(db2, source_id=old_src.source_id, stage=StageName.DECONTAMINATE, reason="refresh checks")
        refreshed = run_batch_pipeline(
            db=db2, deps=deps, specs=[old_src, new_src], stage_commit_sha=sha, main_commit_sha=sha
        )
        refreshed_old = next(outcome for outcome in refreshed.outcomes if outcome.source_id == old_src.source_id)
        assert refreshed_old.final_status == SourceStatus.DEPRECATED
        assert StageName.COMMIT_DB not in refreshed_old.receipts
    finally:
        db2.close()

    # Optional --replacement: retiring a source without a replacement succeeds with replacement_source_id=None.
    retire_res = runner.invoke(
        cli,
        [
            "deprecate",
            "--dsn",
            str(db_file),
            "--source",
            "demo/new-v2",
            "--reason",
            "retired without replacement",
        ],
    )
    assert retire_res.exit_code == 0, retire_res.output
    retire_payload = json.loads(retire_res.stdout)
    assert retire_payload["status"] == "Deprecated"
    assert retire_payload["replacement_source_id"] is None
