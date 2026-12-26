# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Atlas v2 Drifted status: entry, use while drifted, exit, and repeated drift."""

from pathlib import Path
from uuid import uuid4

from experiments.post_training.atlas_v2.db import AtlasDb, LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    SourceStatus,
    StageName,
    TriageClassification,
)
from experiments.post_training.atlas_v2.projection import (
    project_api_load_meta,
    project_api_source_statuses,
    project_api_sources,
    project_api_status,
)
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.runner import run_batch_pipeline
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import (
    FakeRuntimeRunner,
    FakeTriageJudge,
    infra_failure_runner,
    make_per_source_deps,
    make_source,
    write_jsonl_fixture,
)

SOURCE_ID = "demo/drift"
FIRST_COMMIT = "1" * 40
DRIFT_COMMIT = "2" * 40
LATER_COMMIT = "3" * 40
TASKS = [
    {"task_id": "t1", "prompt": "Compute 5 * 5", "answer": "25"},
    {"task_id": "t2", "prompt": "Compute 6 * 6", "answer": "36"},
]


def _deps(
    object_store: LocalObjectStore,
    fixture_dir: Path,
    *,
    licenses: tuple[str, ...] = ("MIT",),
    runtime_runner: FakeRuntimeRunner | None = None,
    triage_judge: FakeTriageJudge | None = None,
):
    return make_per_source_deps(
        store=object_store,
        fixtures_by_repo={SOURCE_ID: fixture_dir},
        licenses_by_repo={SOURCE_ID: licenses} if licenses else {},
        runtime_runner=runtime_runner,
        triage_judge=triage_judge,
    )


def _run(db: AtlasDb, deps, source, *, stage_commit_sha: str = FIRST_COMMIT):
    return run_batch_pipeline(
        db=db,
        deps=deps,
        specs=[source],
        stage_commit_sha=stage_commit_sha,
        main_commit_sha=stage_commit_sha,
    )


def _sync(db: AtlasDb, source, *, commit_sha: str = DRIFT_COMMIT):
    return run_spec_sync(db, [source], git_commit_sha=commit_sha, on_main=True)


def _snapshot(db: AtlasDb, source, *, stage_commit_sha: str):
    return run_snapshot_db(
        db=db,
        specs=[source],
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha=stage_commit_sha,
        main_commit_sha=stage_commit_sha,
    )


def test_available_source_drifts_and_keeps_serving_its_committed_release(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(tmp_path / "upstream", TASKS)
    source_v1 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID, grader_version="v1")
    _run(atlas_db, _deps(object_store, fixture_dir), source_v1)
    committed = atlas_db.get_registry_row(SOURCE_ID)
    assert committed is not None and committed.status == SourceStatus.AVAILABLE

    baseline = _snapshot(atlas_db, source_v1, stage_commit_sha=FIRST_COMMIT)
    baseline_rows = {row.source_id: row for row in atlas_db.list_load_sources(str(baseline.output_ref["load_id"]))}
    baseline_row = baseline_rows[SOURCE_ID]
    assert baseline_row.qc_result is not None

    source_v2 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID, grader_version="v2")
    events = _sync(atlas_db, source_v2)

    assert events[0].entry_stage == StageName.RUNTIME_CHECK
    assert events[0].demoted_from_available is True
    drifted = atlas_db.get_registry_row(SOURCE_ID)
    assert drifted is not None and drifted.status == SourceStatus.DRIFTED
    assert drifted.exclusion_reason is None
    assert drifted.final_tasks_uri == committed.final_tasks_uri
    assert drifted.final_tasks_sha256 == committed.final_tasks_sha256
    assert drifted.final_task_count == committed.final_task_count
    assert drifted.commit_receipt_id == committed.commit_receipt_id
    drift = drift_of(drifted)
    assert drift.entry_stage == StageName.RUNTIME_CHECK
    assert drift.changed_components == ("grader",)
    assert drift.old_digests is not None and drift.old_digests.grader_digest == committed.grader_digest
    assert drift.new_digests is not None and drift.new_digests.grader_digest != committed.grader_digest
    assert drift.spec_commit_sha == DRIFT_COMMIT

    # The drifted source stays in the frozen load with its committed tasks and its caveat.
    receipt = _snapshot(atlas_db, source_v2, stage_commit_sha=DRIFT_COMMIT)
    load_id = str(receipt.output_ref["load_id"])
    assert receipt.output_ref["drifted_sources"] == 1
    assert receipt.output_ref["available_sources"] == 0
    load_rows = {row.source_id: row for row in atlas_db.list_load_sources(load_id)}
    assert load_rows[SOURCE_ID].status == SourceStatus.DRIFTED
    assert load_rows[SOURCE_ID].final_tasks_sha256 == committed.final_tasks_sha256
    # The drifted row keeps the frozen assessment its committed release was admitted with.
    assert load_rows[SOURCE_ID].qc_result == baseline_row.qc_result
    assert load_rows[SOURCE_ID].qc_panel_sha256 == baseline_row.qc_panel_sha256
    assert load_rows[SOURCE_ID].receipts == baseline_row.receipts
    assert load_rows[SOURCE_ID].grader_type == baseline_row.grader_type
    assert load_id != str(baseline.output_ref["load_id"])
    frozen_drift = drift_of(load_rows[SOURCE_ID])
    assert frozen_drift.entry_stage == StageName.RUNTIME_CHECK
    assert frozen_drift.changed_components == ("grader",)
    meta = atlas_db.get_load_metadata(load_id)
    assert meta is not None
    assert meta.drifted_sources == 1
    assert meta.total_tasks == committed.final_task_count

    load_meta = project_api_load_meta(atlas_db, load_id)
    assert load_meta["drifted_sources"] == 1
    assert project_api_status(atlas_db, load_id)["status_counts"] == {
        "Available": 0,
        "Drifted": 1,
        "Pending": 0,
        "Excluded": 0,
        "Deprecated": 0,
    }
    served = next(entry for entry in project_api_sources(atlas_db, load_id)["sources"] if entry["id"] == SOURCE_ID)
    assert served["status"] == "Drifted"
    assert served["filtration"]["admitted_count"] == committed.final_task_count
    assert "drift" not in served
    statuses = project_api_source_statuses(atlas_db, load_id)
    status_drift = statuses["sources"][0]["drift"]
    assert status_drift["entry_stage"] == "runtime_check"
    assert status_drift["changed_components"] == ["grader"]
    assert "reason" not in status_drift


def test_pending_excluded_and_deprecated_sources_keep_todays_spec_sync_behavior(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(tmp_path / "upstream", TASKS)

    # An infra-blocked run leaves the source Pending; a changed declaration keeps it Pending.
    reader_failure = infra_failure_runner()
    pending_source = make_source(source_id="demo/pending", repo="demo/pending")
    pending_deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/pending": fixture_dir},
        licenses_by_repo={"demo/pending": ("MIT",)},
        runtime_runner=reader_failure,
        triage_judge=FakeTriageJudge(
            default_classification=TriageClassification.INFRA_OR_NON_SOURCE,
            signature="daytona_disk_limit",
        ),
    )
    _run(atlas_db, pending_deps, pending_source)
    assert atlas_db.get_registry_row("demo/pending").status == SourceStatus.PENDING
    pending_v2 = make_source(source_id="demo/pending", repo="demo/pending", grader_version="v2")
    _sync(atlas_db, pending_v2)
    pending_row = atlas_db.get_registry_row("demo/pending")
    assert pending_row is not None and pending_row.status == SourceStatus.PENDING
    assert pending_row.source_drift is None

    # An Excluded source stays Excluded through a declaration change and records no drift.
    excluded_source = make_source(source_id="demo/excluded", repo="demo/excluded")
    excluded_deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/excluded": fixture_dir},
        licenses_by_repo={"demo/excluded": ("cc-by-nc-4.0",)},
    )
    _run(atlas_db, excluded_deps, excluded_source)
    excluded_row = atlas_db.get_registry_row("demo/excluded")
    assert excluded_row is not None and excluded_row.status == SourceStatus.EXCLUDED
    excluded_v2 = make_source(source_id="demo/excluded", repo="demo/excluded", grader_version="v2")
    _sync(atlas_db, excluded_v2)
    excluded_after = atlas_db.get_registry_row("demo/excluded")
    assert excluded_after is not None and excluded_after.status == SourceStatus.EXCLUDED
    assert excluded_after.source_drift is None

    # A Deprecated source keeps its status and carries no drift record.
    available_source = make_source(source_id=SOURCE_ID, repo=SOURCE_ID)
    _run(atlas_db, _deps(object_store, fixture_dir), available_source)
    with atlas_db.transaction() as tx:
        tx.deprecate_source(source_id=SOURCE_ID, reason="superseded by a newer ingest")
    deprecated_v2 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID, grader_version="v2")
    _sync(atlas_db, deprecated_v2)
    deprecated_row = atlas_db.get_registry_row(SOURCE_ID)
    assert deprecated_row is not None and deprecated_row.status == SourceStatus.DEPRECATED
    assert deprecated_row.source_drift is None


def test_later_drift_only_moves_the_entry_stage_earlier(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(tmp_path / "upstream", TASKS)
    source_v1 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID)
    _run(atlas_db, _deps(object_store, fixture_dir), source_v1)
    committed = atlas_db.get_registry_row(SOURCE_ID)
    assert committed is not None

    grader_v2 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID, grader_version="v2")
    _sync(atlas_db, grader_v2)
    first = atlas_db.get_registry_row(SOURCE_ID)
    assert first is not None and drift_of(first).entry_stage == StageName.RUNTIME_CHECK

    # A converter change invalidates an earlier stage: the entry stage moves earlier.
    converter_v2 = make_source(
        source_id=SOURCE_ID,
        repo=SOURCE_ID,
        grader_version="v2",
        converter_version="v2",
    )
    _sync(atlas_db, converter_v2, commit_sha=LATER_COMMIT)
    earlier = atlas_db.get_registry_row(SOURCE_ID)
    assert earlier is not None
    earlier_drift = drift_of(earlier)
    assert earlier_drift.entry_stage == StageName.CONVERT
    assert earlier_drift.changed_components == ("converter", "grader")
    assert earlier_drift.old_digests is not None
    assert earlier_drift.old_digests.grader_digest == committed.grader_digest
    assert earlier_drift.spec_commit_sha == LATER_COMMIT

    # A later-stage change never moves the entry stage later.
    grader_v3 = make_source(
        source_id=SOURCE_ID,
        repo=SOURCE_ID,
        grader_version="v3",
        converter_version="v2",
    )
    _sync(atlas_db, grader_v3, commit_sha="4" * 40)
    latest = atlas_db.get_registry_row(SOURCE_ID)
    assert latest is not None
    latest_drift = drift_of(latest)
    assert latest.status == SourceStatus.DRIFTED
    assert latest_drift.entry_stage == StageName.CONVERT
    assert latest_drift.changed_components == ("converter", "grader")
    assert latest_drift.old_digests is not None
    assert latest_drift.old_digests.grader_digest == committed.grader_digest
    assert latest_drift.spec_commit_sha == "4" * 40


def test_drifted_source_resumes_from_its_entry_stage_and_commit_promotes_it(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(tmp_path / "upstream", TASKS)
    source_v1 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID, revision="a" * 40)
    _run(atlas_db, _deps(object_store, fixture_dir), source_v1)
    committed = atlas_db.get_registry_row(SOURCE_ID)
    assert committed is not None and committed.status == SourceStatus.AVAILABLE

    # An upstream pin change drifts the source from archive (carrying forward ingest-time license_check).
    source_v2 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID, revision="b" * 40)
    events = _sync(atlas_db, source_v2)
    assert events[0].entry_stage == StageName.ARCHIVE
    assert atlas_db.get_registry_row(SOURCE_ID).status == SourceStatus.DRIFTED

    resume = _run(
        atlas_db,
        _deps(object_store, fixture_dir),
        source_v2,
        stage_commit_sha=DRIFT_COMMIT,
    )
    outcome = resume.outcomes[0]
    assert outcome.executed_stages[0] == StageName.ARCHIVE
    assert outcome.final_status == SourceStatus.AVAILABLE
    assert outcome.source_drift is None
    recommitted = atlas_db.get_registry_row(SOURCE_ID)
    assert recommitted is not None
    assert recommitted.status == SourceStatus.AVAILABLE
    assert recommitted.source_drift is None
    assert recommitted.commit_receipt_id != committed.commit_receipt_id
    assert recommitted.final_tasks_uri == committed.final_tasks_uri


def test_drifted_source_moves_to_excluded_on_a_terminal_license_ban(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(tmp_path / "upstream", TASKS)
    source_v1 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID, revision="a" * 40)
    _run(atlas_db, _deps(object_store, fixture_dir), source_v1)
    assert atlas_db.get_registry_row(SOURCE_ID).status == SourceStatus.AVAILABLE

    # Explicit license re-check on a drifted source ends in a terminal ban when license is noncommercial.
    source_v2 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID, revision="b" * 40)
    events = _sync(atlas_db, source_v2)
    assert events[0].entry_stage == StageName.ARCHIVE
    with atlas_db.transaction() as tx:
        tx.revoke_stages(
            source_id=SOURCE_ID,
            stages=[StageName.LICENSE_CHECK],
            revoked_by_stage="manual",
            revoked_reason="explicit license re-check",
        )
    assert atlas_db.get_registry_row(SOURCE_ID).status == SourceStatus.DRIFTED

    batch = _run(
        atlas_db,
        _deps(object_store, fixture_dir, licenses=("cc-by-nc-4.0",)),
        source_v2,
        stage_commit_sha=DRIFT_COMMIT,
    )

    outcome = batch.outcomes[0]
    assert outcome.final_status == SourceStatus.EXCLUDED
    excluded = atlas_db.get_registry_row(SOURCE_ID)
    assert excluded is not None
    assert excluded.status == SourceStatus.EXCLUDED
    assert excluded.exclusion_reason == "license-ban"
    assert excluded.source_drift is None


def test_drifted_source_stays_drifted_on_an_infra_failure(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(tmp_path / "upstream", TASKS)
    source_v1 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID)
    _run(atlas_db, _deps(object_store, fixture_dir), source_v1)
    committed = atlas_db.get_registry_row(SOURCE_ID)
    assert committed is not None

    source_v2 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID, grader_version="v2")
    _sync(atlas_db, source_v2)
    assert atlas_db.get_registry_row(SOURCE_ID).status == SourceStatus.DRIFTED

    failing_runner = infra_failure_runner(stderr="sandbox host unreachable")
    batch = _run(
        atlas_db,
        _deps(
            object_store,
            fixture_dir,
            runtime_runner=failing_runner,
            triage_judge=FakeTriageJudge(
                default_classification=TriageClassification.INFRA_OR_NON_SOURCE,
                signature="sandbox_host_unreachable",
            ),
        ),
        source_v2,
        stage_commit_sha=DRIFT_COMMIT,
    )

    outcome = batch.outcomes[0]
    assert outcome.infra_block is not None
    assert outcome.executed_stages == [StageName.RUNTIME_CHECK]
    assert outcome.final_status == SourceStatus.DRIFTED
    still_drifted = atlas_db.get_registry_row(SOURCE_ID)
    assert still_drifted is not None
    assert still_drifted.status == SourceStatus.DRIFTED
    assert still_drifted.final_tasks_uri == committed.final_tasks_uri
    assert still_drifted.final_tasks_sha256 == committed.final_tasks_sha256
    assert still_drifted.final_task_count == committed.final_task_count
    assert drift_of(still_drifted).entry_stage == StageName.RUNTIME_CHECK
    assert [item.signature for item in batch.action_list] == ["sandbox_host_unreachable"]


def test_upstream_revision_inherits_ingest_license_and_enters_at_archive(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(tmp_path / "upstream", TASKS)
    source_v1 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID, revision="a" * 40)
    _run(atlas_db, _deps(object_store, fixture_dir), source_v1)
    original_license = atlas_db.get_valid_receipt(SOURCE_ID, StageName.LICENSE_CHECK)
    assert original_license is not None

    source_v2 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID, revision="b" * 40)
    events = _sync(atlas_db, source_v2)

    assert events[0].entry_stage == StageName.ARCHIVE
    row = atlas_db.get_registry_row(SOURCE_ID)
    assert row is not None and row.status == SourceStatus.DRIFTED
    assert drift_of(row).entry_stage == StageName.ARCHIVE
    preserved_license = atlas_db.get_valid_receipt(SOURCE_ID, StageName.LICENSE_CHECK)
    assert preserved_license is not None
    assert preserved_license.receipt_id == original_license.receipt_id


def test_drifted_source_stays_drifted_when_license_receipt_is_missing(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(tmp_path / "upstream", TASKS)
    source_v1 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID, revision="a" * 40)
    _run(atlas_db, _deps(object_store, fixture_dir), source_v1)
    committed = atlas_db.get_registry_row(SOURCE_ID)
    assert committed is not None

    source_v2 = make_source(source_id=SOURCE_ID, repo=SOURCE_ID, revision="b" * 40)
    _sync(atlas_db, source_v2)
    with atlas_db.transaction() as tx:
        tx.revoke_stages(
            source_id=SOURCE_ID,
            stages=[StageName.LICENSE_CHECK],
            revoked_by_stage="manual",
            revoked_reason="explicit license re-check",
        )
    assert atlas_db.get_registry_row(SOURCE_ID).status == SourceStatus.DRIFTED

    # Empty SPDX / unresolved receipt is not a terminal ban verdict: Drifted stays Drifted.
    outcome = _run(
        atlas_db,
        _deps(object_store, fixture_dir, licenses=()),
        source_v2,
        stage_commit_sha=DRIFT_COMMIT,
    ).outcomes[0]

    assert outcome.executed_stages == [StageName.LICENSE_CHECK]
    assert outcome.final_status == SourceStatus.DRIFTED
    row = atlas_db.get_registry_row(SOURCE_ID)
    assert row is not None and row.status == SourceStatus.DRIFTED
    assert row.final_tasks_uri == committed.final_tasks_uri


def test_promotion_load_preserves_non_promoted_drifted_sources_and_total_counts(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    """Promoting one DRIFTED source and snapshotting preserves all non-promoted DRIFTED sources and counts."""
    fixture_a = write_jsonl_fixture(tmp_path / "upstream_a", TASKS)
    tasks_b = [
        {**task, "task_id": f"b-{i}", "prompt": f"Distinct prompt B-{i}: {task['prompt']}"}
        for i, task in enumerate(TASKS)
    ]
    fixture_b = write_jsonl_fixture(tmp_path / "upstream_b", tasks_b)
    src_a_v1 = make_source(source_id="test/src_a", repo="test/src_a")
    src_b_v1 = make_source(source_id="test/src_b", repo="test/src_b")

    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"test/src_a": fixture_a, "test/src_b": fixture_b},
        licenses_by_repo={"test/src_a": ("MIT",), "test/src_b": ("MIT",)},
    )
    _run(atlas_db, deps, src_a_v1)
    _run(atlas_db, deps, src_b_v1)
    committed_b = atlas_db.get_registry_row("test/src_b")
    assert committed_b is not None

    # Drift both sources via converter version bump.
    src_a_v2 = make_source(source_id="test/src_a", repo="test/src_a", converter_version="v2")
    src_b_v2 = make_source(source_id="test/src_b", repo="test/src_b", converter_version="v2")
    run_spec_sync(atlas_db, specs=[src_a_v2, src_b_v2], git_commit_sha=DRIFT_COMMIT, on_main=True)
    assert atlas_db.get_registry_row("test/src_a").status == SourceStatus.DRIFTED
    assert atlas_db.get_registry_row("test/src_b").status == SourceStatus.DRIFTED

    # Promote ONLY src_a back to Available; leave src_b DRIFTED.
    _run(atlas_db, deps, src_a_v2, stage_commit_sha=DRIFT_COMMIT)
    assert atlas_db.get_registry_row("test/src_a").status == SourceStatus.AVAILABLE
    assert atlas_db.get_registry_row("test/src_b").status == SourceStatus.DRIFTED

    snap = run_snapshot_db(
        db=atlas_db,
        specs=[],
        run_id=uuid4(),
        iris_job_id="test-promotion",
        stage_commit_sha=DRIFT_COMMIT,
        main_commit_sha=DRIFT_COMMIT,
    )
    load_id = snap.output_ref["load_id"]
    status_payload = project_api_status(atlas_db, load_id=load_id)
    assert status_payload["status_counts"]["Available"] == 1
    assert status_payload["status_counts"]["Drifted"] == 1
    assert status_payload["total_tasks"] == len(TASKS) * 2
    rows = {r["id"]: r for r in project_api_sources(atlas_db, load_id=load_id)["sources"]}
    assert set(rows) == {"test/src_a", "test/src_b"}
    assert rows["test/src_a"]["status"] == SourceStatus.AVAILABLE.value
    assert rows["test/src_b"]["status"] == SourceStatus.DRIFTED.value
    assert rows["test/src_b"]["final_tasks_uri"] == committed_b.final_tasks_uri


def drift_of(row):
    assert row.source_drift is not None
    return row.source_drift
