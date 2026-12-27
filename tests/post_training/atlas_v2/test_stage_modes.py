# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Stage 5/6/7/8 modes, LLM triage auto-resume, and Release Stage 3 auto-rollback."""

from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import pytest
from taskcompendium.pipeline.qc_record import IncompleteQcRecord
from taskcompendium.task_key import TaskKey, parse_task_key

from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    ExecutionMode,
    PostFlipSmokeFailedError,
    SourceStatus,
    StageModes,
    StageName,
    TaskSpec,
    TriageClassification,
)
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.runner import (
    format_infra_action_list,
    run_batch_pipeline,
    run_release_pipeline,
)
from experiments.post_training.atlas_v2.stages.convert import ConversionResult
from experiments.post_training.atlas_v2.stages.qc_review import QcPanelJudgment
from experiments.post_training.atlas_v2.stages.runtime_check import ControlFailure
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import (
    FakeApiProber,
    FakeEnvBuilder,
    FakePlaywrightRunner,
    FakeQcJudge,
    FakeRuntimeRunner,
    FakeTriageJudge,
    make_per_source_deps,
    make_release_deps,
    make_source,
    write_jsonl_fixture,
)


@pytest.mark.parametrize(
    ("mode", "expected_status", "expected_dropped"),
    [
        (ExecutionMode.PERMISSIVE, SourceStatus.AVAILABLE, ["t_bad"]),
        (ExecutionMode.STRICT, SourceStatus.EXCLUDED, None),
    ],
)
def test_build_env_permissive_vs_strict(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
    mode: ExecutionMode,
    expected_status: SourceStatus,
    expected_dropped: list[str] | None,
) -> None:
    fixture_dir = write_jsonl_fixture(
        tmp_path / "env_src",
        [
            {
                "task_id": "t_good",
                "prompt": "Run good container task",
                "dockerfile": "FROM python:3.12-slim\nRUN echo ok",
                "declared_startup_timeout": 30.0,
            },
            {
                "task_id": "t_bad",
                "prompt": "Run unpinned latest container task",
                "dockerfile": "FROM python:latest\nRUN echo bad",
                "declared_startup_timeout": 30.0,
            },
        ],
    )
    source = make_source(
        source_id=f"demo/env-{mode.value}",
        repo="demo/env",
        modes=StageModes(build_mode=mode),
    )
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/env": fixture_dir},
        licenses_by_repo={"demo/env": ("Apache-2.0",)},
        env_builder=FakeEnvBuilder(default_startup=5.0),
    )

    batch = run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[source],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    outcome = batch.outcomes[0]
    assert outcome.final_status == expected_status
    if expected_dropped is not None:
        assert outcome.receipts[StageName.BUILD_ENV].output_ref["dropped_task_ids"] == expected_dropped
        assert outcome.receipts[StageName.COMMIT_DB].output_ref["final_task_count"] == 1
    else:
        row = atlas_db.get_registry_row(source.source_id)
        assert row is not None and row.exclusion_reason == "environment-build-failed"


def test_runtime_check_infra_triage_holds_pending_and_auto_resumes_without_revoke(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(
        tmp_path / "rt_src",
        [
            {"task_id": "t1", "prompt": "Task one", "answer": "1"},
            {"task_id": "t2", "prompt": "Task two", "answer": "2"},
        ],
    )
    source = make_source(source_id="demo/infra-hold", repo="demo/infra-hold")

    # First run: infra failure occurs -> LLM triage classifies as infra_or_non_source.
    failing_runner = FakeRuntimeRunner(
        failures=[
            ControlFailure(
                task_id="t1",
                control_kind="infra",
                reward=None,
                exit_code=137,
                stderr="No space left on device",
            )
        ]
    )
    infra_judge = FakeTriageJudge(
        default_classification=TriageClassification.INFRA_OR_NON_SOURCE,
        signature="daytona_disk_limit",
        diagnosis="Daytona sandbox ran out of ephemeral disk",
    )
    deps_broken = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/infra-hold": fixture_dir},
        licenses_by_repo={"demo/infra-hold": ("MIT",)},
        runtime_runner=failing_runner,
        triage_judge=infra_judge,
    )

    batch_1 = run_batch_pipeline(
        db=atlas_db,
        deps=deps_broken,
        specs=[source],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    outcome_1 = batch_1.outcomes[0]
    assert outcome_1.final_status == SourceStatus.PENDING
    assert outcome_1.infra_block is not None
    assert StageName.RUNTIME_CHECK not in outcome_1.receipts
    assert len(batch_1.action_list) == 1
    assert batch_1.action_list[0].signature == "daytona_disk_limit"
    assert batch_1.action_list[0].affected_sources == ["demo/infra-hold"]
    assert "daytona_disk_limit" in format_infra_action_list(batch_1.action_list)
    # No oracles declared -> run_oracle must be False!
    assert failing_runner.observed_oracle_flags == [False]

    deps_fixed = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/infra-hold": fixture_dir},
        licenses_by_repo={"demo/infra-hold": ("MIT",)},
        runtime_runner=FakeRuntimeRunner(failures=[]),
        triage_judge=infra_judge,
    )
    batch_2 = run_batch_pipeline(
        db=atlas_db,
        deps=deps_fixed,
        specs=[source],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    outcome_2 = batch_2.outcomes[0]
    assert outcome_2.executed_stages == [
        StageName.RUNTIME_CHECK,
        StageName.QC_REVIEW,
        StageName.DECONTAMINATE,
        StageName.COMMIT_DB,
    ]
    assert outcome_2.final_status == SourceStatus.AVAILABLE
    assert batch_2.action_list == []


@pytest.mark.parametrize(
    ("qc_mode", "expected_dropped", "expected_final_count"),
    [
        (ExecutionMode.PERMISSIVE, [], 2),
        (ExecutionMode.STRICT, ["t1"], 1),
    ],
)
def test_qc_review_never_excludes_even_on_bad_verdict(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
    qc_mode: ExecutionMode,
    expected_dropped: list[str],
    expected_final_count: int,
) -> None:
    fixture_dir = write_jsonl_fixture(
        tmp_path / "qc_src",
        [
            {"task_id": "t1", "prompt": "Ambiguous prompt one", "answer": "a"},
            {"task_id": "t2", "prompt": "Clear prompt two", "answer": "b"},
        ],
    )
    source = make_source(
        source_id=f"demo/qc-{qc_mode.value}",
        repo="demo/qc",
        modes=StageModes(qc_mode=qc_mode),
    )
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/qc": fixture_dir},
        licenses_by_repo={"demo/qc": ("MIT",)},
        qc_judge=FakeQcJudge(defective_task_ids=["t1"]),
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
    qc_out = outcome.receipts[StageName.QC_REVIEW].output_ref
    assert qc_out["verdict"] == "Bad"
    assert qc_out["disposition"] == "pass"
    assert qc_out["dropped_task_ids"] == expected_dropped
    assert qc_out["judge_spec"] == FakeQcJudge.judge_spec_id
    assert qc_out["issue_count"] == 1
    assert qc_out["findings"] == [
        {"task_id": "t1", "verdict": "bad", "note": "Task prompt is ambiguous"},
    ]
    published = outcome.receipts[StageName.COMMIT_DB].output_ref
    assert published["final_task_count"] == expected_final_count
    release = run_snapshot_db(
        db=atlas_db,
        specs=[source],
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    (frozen,) = atlas_db.list_load_sources(release.output_ref["load_id"])
    assert frozen.grading_environment is not None
    assert frozen.grading_environment["assessed_tasks"] == expected_final_count
    assert frozen.grading_environment["evidence_url"] == published["final_tasks_uri"]
    panel_rows = object_store.read_parquet_verified(qc_out["panel_uri"], expected_sha256=qc_out["panel_sha256"])
    assert panel_rows
    for row in panel_rows:
        assert parse_task_key(str(row["task_key"])) == TaskKey(source.source_id, str(row["task_id"]))


def test_qc_review_refuses_a_panel_without_per_task_findings(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    """A judge that reports counts but no per-task verdict or note cannot write a QC record."""

    @dataclass
    class _CountsOnlyQcJudge:
        model_id: str = FakeQcJudge.model_id
        judge_spec_id: str = FakeQcJudge.judge_spec_id

        def review_panel(self, tasks: list[TaskSpec]) -> QcPanelJudgment:
            return QcPanelJudgment(
                verdict="Bad",
                defective_task_ids=["t1"],
                rows=[{"task_id": task.task_id, "defective": task.task_id == "t1"} for task in tasks],
            )

    fixture_dir = write_jsonl_fixture(
        tmp_path / "counts_only",
        [
            {"task_id": "t1", "prompt": "Ambiguous prompt one", "answer": "a"},
            {"task_id": "t2", "prompt": "Clear prompt two", "answer": "b"},
        ],
    )
    source = make_source(source_id="demo/qc-counts-only", repo="demo/qc-counts-only")
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/qc-counts-only": fixture_dir},
        licenses_by_repo={"demo/qc-counts-only": ("MIT",)},
        qc_judge=_CountsOnlyQcJudge(),
    )

    with pytest.raises(IncompleteQcRecord, match="demo/qc-counts-only"):
        run_batch_pipeline(
            db=atlas_db,
            deps=deps,
            specs=[source],
            stage_commit_sha="1" * 40,
            main_commit_sha="1" * 40,
        )
    assert StageName.QC_REVIEW not in atlas_db.get_valid_receipts(source.source_id)


def test_flip_live_auto_rollback_and_clean_retry_on_post_flip_playwright_failure(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(
        tmp_path / "rel_src",
        [{"task_id": "t1", "prompt": "First release task", "answer": "1"}],
    )
    source = make_source(source_id="demo/rel", repo="demo/rel")
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/rel": fixture_dir},
        licenses_by_repo={"demo/rel": ("ODC-By",)},
    )
    run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[source],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )

    # First release failing post-flip smoke must leave atlas_v2_current unset and no stale flip_live receipt.
    rel_deps_bad_live = make_release_deps(
        store=object_store,
        playwright=FakePlaywrightRunner(fail_on_prefix="https://atlas.oa.dev"),
    )
    with pytest.raises(PostFlipSmokeFailedError):
        run_release_pipeline(
            db=atlas_db,
            deps=rel_deps_bad_live,
            specs=[source],
            main_commit_sha="1" * 40,
            stage_commit_sha="1" * 40,
        )
    assert atlas_db.get_atlas_current() is None

    # Retrying the exact same load_id after fixing live smoke succeeds without DuplicateValidReceiptError!
    rel_deps_ok = make_release_deps(store=object_store, playwright=FakePlaywrightRunner())
    rel_1 = run_release_pipeline(
        db=atlas_db,
        deps=rel_deps_ok,
        specs=[source],
        main_commit_sha="1" * 40,
        stage_commit_sha="1" * 40,
    )
    live_1 = atlas_db.get_atlas_current()
    assert live_1 is not None and live_1.load_id == rel_1.load_id

    # A second load failing post-flip smoke rolls back cleanly to rel_1.load_id.
    fixture_dir_2 = write_jsonl_fixture(
        tmp_path / "rel_src_2",
        [{"task_id": "t2", "prompt": "Second release task", "answer": "2"}],
    )
    source_2 = make_source(source_id="demo/rel-2", repo="demo/rel-2")
    deps_2 = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/rel": fixture_dir, "demo/rel-2": fixture_dir_2},
        licenses_by_repo={"demo/rel": ("ODC-By",), "demo/rel-2": ("MIT",)},
    )
    run_batch_pipeline(
        db=atlas_db,
        deps=deps_2,
        specs=[source, source_2],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    rel_deps_bad_live_2 = make_release_deps(
        store=object_store,
        api_prober=FakeApiProber(available_sources=2),
        playwright=FakePlaywrightRunner(fail_on_prefix="https://atlas.oa.dev"),
    )
    with pytest.raises(PostFlipSmokeFailedError):
        run_release_pipeline(
            db=atlas_db,
            deps=rel_deps_bad_live_2,
            specs=[source, source_2],
            main_commit_sha="1" * 40,
            stage_commit_sha="1" * 40,
        )

    rolled_back = atlas_db.get_atlas_current()
    assert rolled_back is not None and rolled_back.load_id == rel_1.load_id


def test_convert_distinguishes_format_mismatch_from_truly_empty_dataset(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    # 1) Archive has a .csv file while converter expects JSONL -> converter-format-mismatch (NOT empty-source).
    mismatch_dir = tmp_path / "csv_only"
    mismatch_dir.mkdir()
    (mismatch_dir / "data.csv").write_text("prompt,answer\nhello,world\n", encoding="utf-8")
    src_mismatch = make_source(source_id="demo/format-mismatch", repo="demo/format-mismatch")
    deps_mismatch = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/format-mismatch": mismatch_dir},
        licenses_by_repo={"demo/format-mismatch": ("MIT",)},
    )
    out_mismatch = run_batch_pipeline(
        db=atlas_db,
        deps=deps_mismatch,
        specs=[src_mismatch],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    assert out_mismatch.outcomes[0].final_status == SourceStatus.EXCLUDED
    row_mismatch = atlas_db.get_registry_row("demo/format-mismatch")
    assert row_mismatch is not None and row_mismatch.exclusion_reason == "converter-format-mismatch"
    conv_receipt = atlas_db.get_valid_receipt("demo/format-mismatch", StageName.CONVERT)
    assert conv_receipt is not None
    assert conv_receipt.output_ref["archived_extensions"] == [".csv"]
    assert conv_receipt.output_ref["archived_files"] == ["data.csv"]

    # 2) Archive has a matching .jsonl file with 0 rows -> empty-source.
    empty_dir = tmp_path / "empty_jsonl"
    empty_dir.mkdir()
    (empty_dir / "tasks.jsonl").write_text("", encoding="utf-8")
    src_empty = make_source(source_id="demo/truly-empty", repo="demo/truly-empty")
    deps_empty = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/truly-empty": empty_dir},
        licenses_by_repo={"demo/truly-empty": ("MIT",)},
    )
    out_empty = run_batch_pipeline(
        db=atlas_db,
        deps=deps_empty,
        specs=[src_empty],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    assert out_empty.outcomes[0].final_status == SourceStatus.EXCLUDED
    row_empty = atlas_db.get_registry_row("demo/truly-empty")
    assert row_empty is not None and row_empty.exclusion_reason == "empty-source"

    # 3) Archive has valid rows, but converter rejects every row -> all-rows-rejected with histogram.
    rej_dir = tmp_path / "all_rejected"
    rej_dir.mkdir()
    (rej_dir / "tasks.jsonl").write_text('{"prompt": "p1"}\n{"prompt": "p2"}\n', encoding="utf-8")
    src_rej = make_source(source_id="demo/all-rejected", repo="demo/all-rejected")

    class _AllRejectConverter:
        def convert_rows(self, **kwargs: object) -> ConversionResult:
            _ = kwargs
            return ConversionResult(
                tasks=[],
                raw_rows=2,
                rejection_reasons={"proof_excluded": 2},
            )

    deps_rej = replace(
        make_per_source_deps(
            store=object_store,
            fixtures_by_repo={"demo/all-rejected": rej_dir},
            licenses_by_repo={"demo/all-rejected": ("MIT",)},
        ),
        row_converter=_AllRejectConverter(),
    )
    out_rej = run_batch_pipeline(
        db=atlas_db,
        deps=deps_rej,
        specs=[src_rej],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    assert out_rej.outcomes[0].final_status == SourceStatus.EXCLUDED
    row_rej = atlas_db.get_registry_row("demo/all-rejected")
    assert row_rej is not None and row_rej.exclusion_reason == "all-rows-rejected"
    conv_rej = atlas_db.get_valid_receipt("demo/all-rejected", StageName.CONVERT)
    assert conv_rej is not None
    assert conv_rej.output_ref["raw_rows"] == 2
    assert conv_rej.output_ref["rejected_rows"] == 2
    assert conv_rej.output_ref["rejection_reasons"] == {"proof_excluded": 2}
