# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for PR #12956 per-task math-grader reply drop-QC in Atlas v2."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import taskcompendium.pipeline.verification as tc_verification
from click.testing import CliRunner
from taskcompendium.convert.answers import math_answer_task
from taskcompendium.models import Source as TcSource
from taskcompendium.models import TaskSpec as TcTaskSpec
from taskcompendium.models import VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.models import RawRow
from taskcompendium.task_key import format_task_key
from verifyit.spec import MathSpec

from experiments.post_training.atlas_v2.cli import cli
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.enrichment.math_grader_qc import (
    AnswerControl,
    evaluate_math_grader_replies,
    math_answer_controls,
)
from experiments.post_training.atlas_v2.enrichment.qc_drop import QcDropApproach, run_qc_drop
from experiments.post_training.atlas_v2.models import (
    TASKCOMPENDIUM_SPEC_KEY,
    GraderType,
    RLSource,
    RunVerb,
    SourceStatus,
    StageName,
    TaskSpec,
)
from experiments.post_training.atlas_v2.runner import run_batch_pipeline, run_source_pipeline
from experiments.post_training.atlas_v2.stages.convert import ConversionResult
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import make_per_source_deps, make_source, write_jsonl_fixture

MATH_SRC = "demo/math-qc-src"

# Reproduces the exact PR #12956 regression cases plus a second healthy task.
SAMPLE_MATH_ROWS: list[dict[str, str]] = [
    {"task_id": "healthy_sum", "problem": "What is three plus four?", "answer": "7"},
    {"task_id": "healthy_prod", "problem": "Compute six times seven.", "answer": "42"},
    {"task_id": "bad_echo", "problem": "Evaluate the following expression.\n\n$3+4$", "answer": "7"},
    {"task_id": "bad_decimal", "problem": "What is 102.4 divided by one billion?", "answer": "0.0000001024"},
    {
        "task_id": "bad_variant",
        "problem": "What is the length of one side of a square with perimeter $12 L$?",
        "answer": "3 L",
    },
]


def _make_atlas_math_task(*, task_id: str, problem: str, answer: str) -> TaskSpec:
    raw_row = RawRow(
        id=task_id,
        source=TcSource(dataset=MATH_SRC, revision="rev1", row=task_id, importer_revision="1"),
        data={"problem": problem, "answer": answer},
    )
    tc_spec = math_answer_task(raw_row, prompt=problem, answer=answer)
    assert isinstance(tc_spec, TcTaskSpec)
    return TaskSpec(
        task_id=task_id,
        prompt=problem,
        reference_solution=rf"\boxed{{{answer}}}",
        grader_type=GraderType.RULE_BASED,
        grader_config={TASKCOMPENDIUM_SPEC_KEY: tc_spec.model_dump(mode="json")},
        metadata={"source_id": MATH_SRC},
    )


class _MathRowConverter:
    """Stage 3 RowConverter emitting Atlas TaskSpecs backed by TaskCompendium math_answer_task."""

    def convert_rows(
        self,
        *,
        source: RLSource,
        raw_rows: Sequence[Mapping[str, Any]],
        revision: str,
        stage_commit_sha: str,
    ) -> ConversionResult:
        _ = (source, revision, stage_commit_sha)
        tasks = [
            _make_atlas_math_task(
                task_id=str(row["task_id"]),
                problem=str(row["problem"]),
                answer=str(row["answer"]),
            )
            for row in raw_rows
        ]
        return ConversionResult(tasks=tasks, raw_rows=len(raw_rows), rejection_reasons={})


def _seed_available_math_source(
    db: LocalAtlasDb,
    store: LocalObjectStore,
    tmp_path: Path,
    *,
    rows: list[dict[str, str]],
    source_id: str = MATH_SRC,
    storage_root: str | None = None,
) -> tuple[RLSource, Any]:
    fixture = write_jsonl_fixture(tmp_path / "math_fixture", rows)
    src = make_source(source_id=source_id, repo=source_id)
    deps = replace(
        make_per_source_deps(
            store=store,
            fixtures_by_repo={source_id: fixture},
            licenses_by_repo={source_id: ("MIT",)},
        ),
        row_converter=_MathRowConverter(),
        **({"storage_root": storage_root} if storage_root is not None else {}),
    )
    sha = "1" * 40
    batch = run_batch_pipeline(db=db, deps=deps, specs=[src], stage_commit_sha=sha, main_commit_sha=sha)
    assert batch.outcomes[0].final_status == SourceStatus.AVAILABLE
    return src, deps


def test_evaluate_math_grader_replies_matches_pr12956_contract() -> None:
    """PR #12956 checks flag prompt echo, small-decimal perturbation, and refused sentence variants."""
    tasks = [_make_atlas_math_task(**row) for row in SAMPLE_MATH_ROWS]
    tasks.append(
        TaskSpec(
            task_id="non_math_task",
            prompt="Write a haiku.",
            grader_type=GraderType.NO_GRADER,
            grader_config={},
        )
    )

    report = evaluate_math_grader_replies(source_id=MATH_SRC, tasks=tasks)

    assert report.checked_math_tasks == 5
    assert report.skipped_non_math_tasks == 1
    assert report.dropped_task_keys == sorted(
        [
            format_task_key(MATH_SRC, "bad_echo"),
            format_task_key(MATH_SRC, "bad_decimal"),
            format_task_key(MATH_SRC, "bad_variant"),
        ]
    )
    failures_by_id = {f.task_id: f.failed_checks for f in report.failures}
    assert failures_by_id == {
        "bad_echo": ("check:prompt_echo",),
        "bad_decimal": ("check:perturbed", "check:unboxed_perturbed"),
        "bad_variant": ("check:reference_variant",),
    }
    assert report.check_failure_counts == {
        "check:perturbed": 1,
        "check:prompt_echo": 1,
        "check:reference_variant": 1,
        "check:unboxed_perturbed": 1,
    }


def test_math_answer_controls_delegates_to_upstream_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """When PR #12956 is merged into taskcompendium, Atlas v2 delegates directly to upstream."""
    task = _make_atlas_math_task(task_id="t0", problem="What is 1+1?", answer="2")
    tc_spec = TcTaskSpec.model_validate(task.grader_config[TASKCOMPENDIUM_SPEC_KEY])

    assert isinstance(tc_spec.grader, VerifyitGrader)
    verifier = verifyit_spec(tc_spec.grader)
    assert isinstance(verifier, MathSpec)

    called = False

    def _fake_upstream(spec: TcTaskSpec, math_spec: MathSpec) -> list[AnswerControl]:
        nonlocal called
        called = True
        assert spec == tc_spec
        assert math_spec == verifier
        return [AnswerControl(name="upstream_probe", answer="2", expected_reward=1.0)]

    monkeypatch.setattr(tc_verification, "math_answer_controls", _fake_upstream, raising=False)
    controls = math_answer_controls(tc_spec, verifier)
    assert called is True
    assert controls == (("upstream_probe", "2", 1.0),)


def test_qc_drop_math_grader_replies_end_to_end_and_provenance(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    """math_grader_replies drops only defective math tasks, preserves healthy rows, and records provenance."""
    src, deps = _seed_available_math_source(atlas_db, object_store, tmp_path, rows=SAMPLE_MATH_ROWS)

    parent_dedup = atlas_db.get_valid_receipt(MATH_SRC, StageName.DEDUP)
    assert parent_dedup is not None
    parent_rows = object_store.read_parquet_verified(
        parent_dedup.output_ref["tasks_uri"], expected_sha256=parent_dedup.output_ref["tasks_sha256"]
    )

    result = run_qc_drop(
        storage_root=".",
        db=atlas_db,
        store=object_store,
        source_id=MATH_SRC,
        stage_commit_sha="2" * 40,
        approach=QcDropApproach.MATH_GRADER_REPLIES,
    )

    assert result.approach == QcDropApproach.MATH_GRADER_REPLIES
    assert result.parent_tasks == 5
    assert result.retained_tasks == 2
    assert result.dropped_task_keys == sorted(
        [
            format_task_key(MATH_SRC, "bad_echo"),
            format_task_key(MATH_SRC, "bad_decimal"),
            format_task_key(MATH_SRC, "bad_variant"),
        ]
    )
    assert result.check_failure_counts == {
        "check:perturbed": 1,
        "check:prompt_echo": 1,
        "check:reference_variant": 1,
        "check:unboxed_perturbed": 1,
    }

    # Retained rows are unmodified parent rows for the two healthy tasks only.
    new_dedup = atlas_db.get_valid_receipt(MATH_SRC, StageName.DEDUP)
    assert new_dedup is not None
    assert new_dedup.input_pin["qc_drop"] is True
    assert new_dedup.input_pin["qc_drop_approach"] == "math_grader_replies"
    assert new_dedup.input_pin["math_grader_checked_tasks"] == 5
    assert new_dedup.input_pin["math_grader_check_failure_counts"] == result.check_failure_counts
    assert new_dedup.output_ref["qc_drop_approach"] == "math_grader_replies"
    assert new_dedup.output_ref["qc_drop_check_failure_counts"] == result.check_failure_counts

    pruned_rows = object_store.read_parquet_verified(
        new_dedup.output_ref["tasks_uri"], expected_sha256=new_dedup.output_ref["tasks_sha256"]
    )
    assert sorted(r["task_id"] for r in pruned_rows) == ["healthy_prod", "healthy_sum"]
    parent_by_id = {r["task_id"]: r for r in parent_rows}
    for row in pruned_rows:
        parent = parent_by_id[row["task_id"]]
        assert row["prompt"] == parent["prompt"]
        assert row["reference_solution"] == parent["reference_solution"]
        assert row["grader_config_json"] == parent["grader_config_json"]

    # Drop-list manifest records per-task check failures and approach provenance.
    drop_list = object_store.read_json_verified(result.drop_list_uri, expected_sha256=result.drop_list_sha256)
    assert drop_list["approach"] == "math_grader_replies"
    assert drop_list["dropped_count"] == 3
    assert drop_list["math_grader_qc"]["checked_math_tasks"] == 5
    assert drop_list["math_grader_qc"]["check_failure_counts"] == result.check_failure_counts
    assert drop_list["math_grader_qc"]["task_failures"][format_task_key(MATH_SRC, "bad_echo")] == ["check:prompt_echo"]

    # Selective revocation + improve handoff re-promotes the pruned source to Available.
    assert atlas_db.get_registry_row(MATH_SRC) is not None
    assert atlas_db.get_registry_row(MATH_SRC).status == SourceStatus.PENDING
    outcome = run_source_pipeline(
        db=atlas_db,
        deps=deps,
        source=src,
        verb=RunVerb.IMPROVE,
        stage_commit_sha="2" * 40,
        main_commit_sha="1" * 40,
        on_main=True,
    )
    assert outcome.final_status == SourceStatus.AVAILABLE
    row = atlas_db.get_registry_row(MATH_SRC)
    assert row is not None and row.final_task_count == 2


def test_qc_drop_math_grader_replies_cli_and_error_guards(tmp_path: Path) -> None:
    """CLI --approach math_grader_replies prunes defective rows; clean/non-math sources raise ValueError."""
    db_file = tmp_path / "math_cli.db"
    store_root = tmp_path / "store"
    db = LocalAtlasDb(db_file)
    store = LocalObjectStore(store_root)
    _seed_available_math_source(
        db,
        store,
        tmp_path / "seed_bad",
        rows=SAMPLE_MATH_ROWS,
        storage_root=str(store_root),
    )

    # Clean math source -> nothing to drop.
    clean_src = "demo/math-clean"
    _seed_available_math_source(
        db,
        store,
        tmp_path / "seed_clean",
        rows=SAMPLE_MATH_ROWS[:2],
        source_id=clean_src,
        storage_root=str(store_root),
    )
    with pytest.raises(ValueError, match="found no defective math graders"):
        run_qc_drop(
            db=db,
            store=store,
            source_id=clean_src,
            stage_commit_sha="2" * 40,
            approach=QcDropApproach.MATH_GRADER_REPLIES,
            storage_root=str(store_root),
        )

    # Non-math source -> no eligible math tasks.
    non_math_src = "demo/non-math"
    fixture = write_jsonl_fixture(
        tmp_path / "non_math_fx",
        [{"task_id": "t0", "prompt": "Say hi", "answer": "hi"}],
    )
    non_math_spec = make_source(source_id=non_math_src, repo=non_math_src)
    non_math_deps = replace(
        make_per_source_deps(
            store=store,
            fixtures_by_repo={non_math_src: fixture},
            licenses_by_repo={non_math_src: ("MIT",)},
        ),
        storage_root=str(store_root),
    )
    batch = run_batch_pipeline(
        db=db, deps=non_math_deps, specs=[non_math_spec], stage_commit_sha="1" * 40, main_commit_sha="1" * 40
    )
    assert batch.outcomes[0].final_status == SourceStatus.AVAILABLE
    with pytest.raises(ValueError, match="no eligible in-process math tasks"):
        run_qc_drop(
            db=db,
            store=store,
            source_id=non_math_src,
            stage_commit_sha="2" * 40,
            approach=QcDropApproach.MATH_GRADER_REPLIES,
            storage_root=str(store_root),
        )
    db.close()

    # CLI end-to-end invocation.
    res = CliRunner().invoke(
        cli,
        [
            "qc-drop",
            "--dsn",
            str(db_file),
            "--source",
            MATH_SRC,
            "--approach",
            "math_grader_replies",
            "--storage-root",
            str(store_root),
            "--commit-sha",
            "3" * 40,
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["approach"] == "math_grader_replies"
    assert payload["dropped_count"] == 3
    assert payload["retained_tasks"] == 2
    assert payload["parent_tasks"] == 5
    assert payload["check_failure_counts"] == {
        "check:perturbed": 1,
        "check:prompt_echo": 1,
        "check:reference_variant": 1,
        "check:unboxed_perturbed": 1,
    }
