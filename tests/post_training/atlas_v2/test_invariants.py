# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Atlas v2 core invariants: unique valid receipts, locks/TTL, spec_sync, and revoke."""

from pathlib import Path
from uuid import uuid4

import pytest

from experiments.post_training.atlas_v2.db import LocalAtlasDb, revoke_source
from experiments.post_training.atlas_v2.models import (
    DuplicateValidReceiptError,
    LockHeldError,
    PromotionBlockedError,
    SourceStatus,
    StageName,
)
from experiments.post_training.atlas_v2.runner import run_batch_pipeline
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import (
    FakeClock,
    make_per_source_deps,
    make_source,
    write_jsonl_fixture,
)


def test_partial_unique_index_enforces_single_valid_receipt_per_source_stage(
    atlas_db: LocalAtlasDb,
) -> None:
    with atlas_db.transaction() as tx:
        tx.insert_stage_receipt(
            source_id="src/a",
            stage=StageName.LICENSE_CHECK,
            stage_commit_sha="1" * 40,
            input_pin={},
            output_ref={"disposition": "permit"},
        )

    # Inserting a second valid receipt without revoking the first must fail at the DB index level.
    with pytest.raises(DuplicateValidReceiptError):
        with atlas_db.transaction() as tx:
            tx.insert_stage_receipt(
                source_id="src/a",
                stage=StageName.LICENSE_CHECK,
                stage_commit_sha="2" * 40,
                input_pin={},
                output_ref={"disposition": "permit"},
            )

    # After authorized revocation, inserting a new valid receipt succeeds.
    revoke_source(atlas_db, source_id="src/a", stage=StageName.LICENSE_CHECK, reason="policy update")
    with atlas_db.transaction() as tx:
        new_receipt = tx.insert_stage_receipt(
            source_id="src/a",
            stage=StageName.LICENSE_CHECK,
            stage_commit_sha="2" * 40,
            input_pin={},
            output_ref={"disposition": "permit"},
        )
    assert atlas_db.get_valid_receipt("src/a", StageName.LICENSE_CHECK) == new_receipt


def test_source_lock_exclusivity_and_ttl_expiry_takeover(
    atlas_db: LocalAtlasDb,
    fake_clock: FakeClock,
) -> None:
    run_1 = uuid4()
    run_2 = uuid4()

    lock_1 = atlas_db.acquire_source_lock(
        source_id="src/locked",
        stage=StageName.ARCHIVE,
        run_id=run_1,
        iris_job_id="iris-1",
        ttl=60,
    )
    with pytest.raises(LockHeldError):
        atlas_db.acquire_source_lock(
            source_id="src/locked",
            stage=StageName.ARCHIVE,
            run_id=run_2,
            iris_job_id="iris-2",
            ttl=60,
        )

    # Renew extends the lease; still blocked at +50s.
    fake_clock.advance(50)
    atlas_db.renew_source_lock(lock_1, ttl=60)
    fake_clock.advance(30)
    with pytest.raises(LockHeldError):
        atlas_db.acquire_source_lock(
            source_id="src/locked",
            stage=StageName.ARCHIVE,
            run_id=run_2,
            iris_job_id="iris-2",
            ttl=60,
        )

    # Once lease expires (+35s more -> past 60s TTL), run_2 takes over cleanly.
    fake_clock.advance(35)
    lock_2 = atlas_db.acquire_source_lock(
        source_id="src/locked",
        stage=StageName.ARCHIVE,
        run_id=run_2,
        iris_job_id="iris-2",
        ttl=60,
    )
    assert lock_2.run_id == run_2
    atlas_db.release_source_lock(lock_2)


def test_spec_sync_targeted_cascade_drifts_available_source(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(
        tmp_path / "upstream",
        [{"task_id": "t1", "prompt": "Compute 5 * 5", "answer": "25"}],
    )
    source_v1 = make_source(source_id="demo/sync", repo="demo/sync", grader_version="v1")
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/sync": fixture_dir},
        licenses_by_repo={"demo/sync": ("Apache-2.0",)},
    )
    run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[source_v1],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    row_before = atlas_db.get_registry_row("demo/sync")
    assert row_before is not None and row_before.status == SourceStatus.AVAILABLE

    # Unchanged spec -> zero revocations (fast path).
    assert run_spec_sync(atlas_db, [source_v1], git_commit_sha="1" * 40, on_main=True) == []

    # QC and decontamination both consume the retained population from runtime checks.
    source_v2 = make_source(source_id="demo/sync", repo="demo/sync", grader_version="v2")
    events = run_spec_sync(atlas_db, [source_v2], git_commit_sha="2" * 40, on_main=True)
    assert len(events) == 1
    rerun_stages = [StageName.RUNTIME_CHECK, StageName.QC_REVIEW, StageName.DECONTAMINATE, StageName.COMMIT_DB]
    assert set(events[0].revoked_stages) == set(rerun_stages)
    assert events[0].demoted_from_available is True
    assert events[0].entry_stage == StageName.RUNTIME_CHECK

    row_mid = atlas_db.get_registry_row("demo/sync")
    assert row_mid is not None and row_mid.status == SourceStatus.DRIFTED
    assert row_mid.source_drift is not None
    assert row_mid.source_drift.entry_stage == StageName.RUNTIME_CHECK
    assert row_mid.source_drift.changed_components == ("grader",)
    assert row_mid.final_tasks_uri == row_before.final_tasks_uri
    valid_mid = atlas_db.get_valid_receipts("demo/sync")
    assert StageName.BUILD_ENV in valid_mid
    assert not set(rerun_stages).intersection(valid_mid)

    rerun = run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[source_v2],
        stage_commit_sha="2" * 40,
        main_commit_sha="2" * 40,
    )
    assert rerun.outcomes[0].executed_stages == rerun_stages
    assert rerun.outcomes[0].final_status == SourceStatus.AVAILABLE


def test_commit_db_blocks_unmerged_spec_commit(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(
        tmp_path / "upstream",
        [{"task_id": "t1", "prompt": "Compute 9 + 1", "answer": "10"}],
    )
    source = make_source(
        source_id="demo/branch-only",
        repo="demo/branch-only",
        spec_commit_sha="b" * 40,
    )
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/branch-only": fixture_dir},
        licenses_by_repo={"demo/branch-only": ("MIT",)},
        on_main_commits={"m" * 40},
    )

    with pytest.raises(PromotionBlockedError):
        run_batch_pipeline(
            db=atlas_db,
            deps=deps,
            specs=[source],
            stage_commit_sha="b" * 40,
            main_commit_sha="m" * 40,
            on_main=False,
        )

    # Stages 1..8 all committed valid receipts, but registry stays Pending until merged.
    row = atlas_db.get_registry_row("demo/branch-only")
    assert row is not None and row.status == SourceStatus.PENDING
    assert len(atlas_db.get_valid_receipts("demo/branch-only")) == 8
