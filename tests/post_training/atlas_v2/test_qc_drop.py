# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Atlas v2 qc_drop enrichment and the atlas-improve re-queueing handoff."""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import pytest
from click.testing import CliRunner
from sqlalchemy import text
from taskcompendium.task_key import format_task_key

from experiments.post_training.atlas_v2 import cli as cli_module
from experiments.post_training.atlas_v2.adapters.main_converter import (
    MainRecipeRowConverter,
    TaskCompendiumControlExecutor,
)
from experiments.post_training.atlas_v2.adapters.s3_store import S3ObjectStore
from experiments.post_training.atlas_v2.adapters.source_specs import (
    convert_rl_data_source,
)
from experiments.post_training.atlas_v2.cli import _improve_local_or_report, _open_cli_store, cli
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.enrichment.qc_drop import (
    compute_qc_drop_keys,
    run_qc_drop,
    verify_pruned_subset_integrity,
)
from experiments.post_training.atlas_v2.models import (
    GraderType,
    IntegrityError,
    PrerequisiteMissingError,
    RunVerb,
    SourceFormat,
    SourceStatus,
    StageName,
    TaskSpec,
)
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.runner import (
    PerSourceDeps,
    run_batch_pipeline,
    run_source_pipeline,
)
from experiments.post_training.atlas_v2.stages.archive import LocalDirectoryUpstreamFetcher
from experiments.post_training.atlas_v2.stages.decontaminate import BenchmarkCorpusPin
from experiments.post_training.atlas_v2.stages.license_check import StaticLicenseFetcher
from experiments.post_training.atlas_v2.stages.qc_review import QcPanelJudgment
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from experiments.post_training.task_curation.sources import all_sources
from tests.post_training.atlas_v2.support import (
    FakeEnvBuilder,
    FakeQcJudge,
    FakeTriageJudge,
    make_per_source_deps,
    make_source,
    write_jsonl_fixture,
)

SRC = "demo/qc-src"


def _panel_rows(source_id: str, verdicts: dict[str, str]) -> list[dict[str, object]]:
    """Build stored-panel-shaped evidence rows (task_key + verdict + defective) for given task verdicts."""
    return [
        {
            "task_id": task_id,
            "task_key": format_task_key(source_id, task_id),
            "verdict": verdict,
            "defective": verdict in ("bad", "some_issues"),
        }
        for task_id, verdict in verdicts.items()
    ]


def _seed_available_source(
    db: LocalAtlasDb,
    store: LocalObjectStore,
    tmp_path: Path,
    *,
    source_id: str = SRC,
    num_tasks: int = 5,
    defective_task_ids: list[str] | None = None,
) -> tuple[object, object]:
    """Run one source end-to-end to Available with a deterministic defective-task QC panel."""
    fixture = write_jsonl_fixture(
        tmp_path / f"fixture_{uuid4().hex[:8]}",
        [{"task_id": f"t{idx}", "prompt": f"Question number {idx}?", "answer": str(idx)} for idx in range(num_tasks)],
    )
    src = make_source(source_id=source_id, repo=source_id)
    deps = make_per_source_deps(
        store=store,
        fixtures_by_repo={source_id: fixture},
        licenses_by_repo={source_id: ("MIT",)},
        qc_judge=FakeQcJudge(defective_task_ids=defective_task_ids or []),
    )
    sha = "1" * 40
    batch = run_batch_pipeline(db=db, deps=deps, specs=[src], stage_commit_sha=sha, main_commit_sha=sha)
    assert batch.outcomes[0].final_status == SourceStatus.AVAILABLE
    return src, deps


def test_task_key_join_and_round_trip_validation(tmp_path: Path) -> None:
    """compute_qc_drop_keys joins strictly by canonical TaskKey and rejects malformed keys."""
    rows = _panel_rows(
        SRC,
        {"t0": "good", "t1": "bad", "t2": "some_issues", "t3": "unknown", "t4": "good"},
    )
    assert compute_qc_drop_keys(source_id=SRC, panel_rows=rows) == [
        format_task_key(SRC, "t1"),
        format_task_key(SRC, "t2"),
    ]
    # Custom drop policy only drops exact verdict matches.
    assert compute_qc_drop_keys(source_id=SRC, panel_rows=rows, drop_verdicts=("bad",)) == [format_task_key(SRC, "t1")]
    # 'defective'-only rows (fake judge shape) map to bad/good.
    defective_only = [
        {"task_id": "t1", "task_key": format_task_key(SRC, "t1"), "defective": True},
        {"task_id": "t2", "task_key": format_task_key(SRC, "t2"), "defective": False},
    ]
    assert compute_qc_drop_keys(source_id=SRC, panel_rows=defective_only) == [format_task_key(SRC, "t1")]

    # Missing task_key, foreign source, key/task_id mismatch, duplicates, and non-canonical
    # formatting are all integrity errors.
    with pytest.raises(IntegrityError, match="missing its task_key"):
        compute_qc_drop_keys(source_id=SRC, panel_rows=[{"task_id": "t1", "verdict": "bad"}])
    with pytest.raises(IntegrityError, match="does not belong"):
        compute_qc_drop_keys(source_id=SRC, panel_rows=_panel_rows("other/src", {"t1": "bad"}))
    mismatch = [{"task_id": "t9", "task_key": format_task_key(SRC, "t1"), "verdict": "bad"}]
    with pytest.raises(IntegrityError, match="does not match its row task_id"):
        compute_qc_drop_keys(source_id=SRC, panel_rows=mismatch)
    with pytest.raises(IntegrityError, match="duplicate task_key"):
        compute_qc_drop_keys(source_id=SRC, panel_rows=[rows[0], rows[0]])
    non_canonical = [{"task_id": "t1", "task_key": f" {format_task_key(SRC, 't1')}", "verdict": "bad"}]
    with pytest.raises(IntegrityError, match="not a canonical TaskKey"):
        compute_qc_drop_keys(source_id=SRC, panel_rows=non_canonical)
    with pytest.raises(IntegrityError, match="neither a 'verdict' nor a 'defective'"):
        compute_qc_drop_keys(source_id=SRC, panel_rows=[{"task_id": "t1", "task_key": format_task_key(SRC, "t1")}])
    with pytest.raises(ValueError, match="non-empty"):
        compute_qc_drop_keys(source_id=SRC, panel_rows=rows, drop_verdicts=())


def test_pruned_subset_integrity_guards() -> None:
    """verify_pruned_subset_integrity refuses empty retained sets and prompt/answer/grader edits."""
    parent = [
        TaskSpec(task_id="t1", prompt="p1", grader_type=GraderType.RULE_BASED, grader_config={"answer": "1"}),
        TaskSpec(task_id="t2", prompt="p2", grader_type=GraderType.RULE_BASED, grader_config={"answer": "2"}),
    ]

    # Dropping every row must be refused (deterministic exclusion / empty-retained guard).
    with pytest.raises(IntegrityError, match="100% of the source's tasks"):
        verify_pruned_subset_integrity(parent_tasks=parent, retained_tasks=[], dropped_task_ids={"t1", "t2"})

    # Retaining a dropped task leaks it back into the pruned output.
    with pytest.raises(IntegrityError, match="diverges from parent minus drop list"):
        verify_pruned_subset_integrity(
            parent_tasks=parent,
            retained_tasks=[parent[0], parent[1]],
            dropped_task_ids={"t1"},
        )

    # Mutating any retained row is forbidden.
    with pytest.raises(IntegrityError, match="modified prompt"):
        verify_pruned_subset_integrity(
            parent_tasks=parent,
            retained_tasks=[
                TaskSpec(task_id="t2", prompt="EDITED", grader_type=GraderType.RULE_BASED, grader_config={})
            ],
            dropped_task_ids={"t1"},
        )
    with pytest.raises(IntegrityError, match="modified reference_solution"):
        verify_pruned_subset_integrity(
            parent_tasks=parent,
            retained_tasks=[
                TaskSpec(
                    task_id="t2",
                    prompt="p2",
                    reference_solution="NEW",
                    grader_type=GraderType.RULE_BASED,
                    grader_config={},
                )
            ],
            dropped_task_ids={"t1"},
        )


def test_qc_drop_prunes_bad_and_some_issues_rows_without_mutation(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    """qc_drop drops exactly the bad/some_issues rows; every retained row is an unmodified parent row."""
    # 5 tasks, 2 defective (40% >= 20% issue rate).
    _src, _deps = _seed_available_source(atlas_db, object_store, tmp_path, defective_task_ids=["t1", "t3"])

    parent_dedup = atlas_db.get_valid_receipt(SRC, StageName.DEDUP)
    parent_rows = object_store.read_parquet_verified(
        parent_dedup.output_ref["tasks_uri"], expected_sha256=parent_dedup.output_ref["tasks_sha256"]
    )
    qc = atlas_db.get_valid_receipt(SRC, StageName.QC_REVIEW)
    panel = object_store.read_parquet_verified(qc.output_ref["panel_uri"], expected_sha256=qc.output_ref["panel_sha256"])
    assert len(panel) == 5

    result = run_qc_drop(db=atlas_db, store=object_store, source_id=SRC, stage_commit_sha="2" * 40)

    assert result.dropped_task_keys == [format_task_key(SRC, "t1"), format_task_key(SRC, "t3")]
    assert result.parent_tasks == 5
    assert result.retained_tasks == 3

    new_dedup = atlas_db.get_valid_receipt(SRC, StageName.DEDUP)
    assert new_dedup.receipt_id == result.new_dedup_receipt.receipt_id
    assert new_dedup.input_pin["qc_drop"] is True
    assert new_dedup.input_pin["dropped_count"] == 2
    assert new_dedup.output_ref["qc_drop_dropped_count"] == 2
    assert new_dedup.output_ref["qc_drop_parent_tasks"] == 5
    assert new_dedup.output_ref["qc_drop_parent_tasks_sha256"] == parent_dedup.output_ref["tasks_sha256"]

    # Retained rows are the exact parent rows (task_key + prompt/answer/grader unmodified).
    pruned_rows = object_store.read_parquet_verified(
        new_dedup.output_ref["tasks_uri"], expected_sha256=new_dedup.output_ref["tasks_sha256"]
    )
    assert sorted(r["task_id"] for r in pruned_rows) == ["t0", "t2", "t4"]
    parent_by_id = {r["task_id"]: r for r in parent_rows}
    for row in pruned_rows:
        parent = parent_by_id[row["task_id"]]
        assert row["prompt"] == parent["prompt"]
        assert row["grader_config_json"] == parent["grader_config_json"]
        assert row["reference_solution"] == parent["reference_solution"]

    # Selective revocation: only dedup + downstream (5..9) revoked; 1..3 stay valid; source demoted.
    assert sorted(s.value for s in result.revocation_event.revoked_stages) == [
        "build_env",
        "commit_db",
        "decontaminate",
        "dedup",
        "qc_review",
        "runtime_check",
    ]
    valid = atlas_db.get_valid_receipts(SRC)
    assert sorted(s.value for s in valid) == ["archive", "convert", "dedup", "license_check"]
    assert atlas_db.get_registry_row(SRC) is not None and atlas_db.get_registry_row(SRC).status == SourceStatus.PENDING

    # Drop-list artifact persisted with the exact dropped task_keys.
    drop_list = object_store.read_json_verified(result.drop_list_uri, expected_sha256=result.drop_list_sha256)
    assert drop_list["dropped_task_keys"] == result.dropped_task_keys
    assert drop_list["dropped_count"] == 2
    assert drop_list["parent_task_count"] == 5

    # Immutable audit record.
    events = atlas_db.list_source_audit_events(SRC)
    qc_events = [e for e in events if e["event_type"] == "qc_drop"]
    assert len(qc_events) == 1
    assert qc_events[0]["previous_status"] == "Available"
    assert qc_events[0]["new_status"] == "Pending"

    # Re-running qc_drop without re-queued stages fails: the source is no longer Available.
    with pytest.raises(PrerequisiteMissingError, match="Available"):
        run_qc_drop(db=atlas_db, store=object_store, source_id=SRC, stage_commit_sha="2" * 40)


def test_qc_drop_hands_off_to_atlas_improve_keeping_prior_load_serving(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    """After qc_drop, the improve re-run re-queues 5..9 while the prior frozen load stays intact."""
    src, deps = _seed_available_source(atlas_db, object_store, tmp_path, defective_task_ids=["t1", "t3"])
    sha = "1" * 40

    # Freeze the prior Available load.
    snap = run_snapshot_db(
        db=atlas_db, specs=[src], run_id=uuid4(), iris_job_id=None, stage_commit_sha=sha, main_commit_sha=sha
    )
    prior_load_id = str(snap.output_ref["load_id"])
    prior = next(r for r in atlas_db.list_load_sources(prior_load_id) if r.source_id == SRC)
    assert prior.final_task_count == 5

    run_qc_drop(db=atlas_db, store=object_store, source_id=SRC, stage_commit_sha="2" * 40)

    # Improve re-queue: the runner executes exactly the due stages 5..9 and re-promotes Available.
    outcome = run_source_pipeline(
        db=atlas_db,
        deps=deps,
        source=src,
        verb=RunVerb.IMPROVE,
        stage_commit_sha="2" * 40,
        main_commit_sha=sha,
        on_main=True,
    )
    assert [s.value for s in outcome.executed_stages] == [
        "build_env",
        "runtime_check",
        "qc_review",
        "decontaminate",
        "commit_db",
    ]
    assert outcome.final_status == SourceStatus.AVAILABLE

    row = atlas_db.get_registry_row(SRC)
    assert row is not None and row.final_task_count == 3
    commit = atlas_db.get_valid_receipt(SRC, StageName.COMMIT_DB)
    pruned_rows = object_store.read_parquet_verified(
        commit.output_ref["final_tasks_uri"], expected_sha256=commit.output_ref["final_tasks_sha256"]
    )
    assert sorted(r["task_id"] for r in pruned_rows) == ["t0", "t2", "t4"]

    # The prior frozen load is immutable: same count, same URI, still queryable.
    prior_after = next(r for r in atlas_db.list_load_sources(prior_load_id) if r.source_id == SRC)
    assert prior_after.final_task_count == 5
    assert prior_after.final_tasks_uri == prior.final_tasks_uri
    assert prior_after.final_tasks_sha256 == prior.final_tasks_sha256

    # A new release cut snapshots the pruned state.
    snap2 = run_snapshot_db(
        db=atlas_db, specs=[src], run_id=uuid4(), iris_job_id=None, stage_commit_sha=sha, main_commit_sha=sha
    )
    new_load = str(snap2.output_ref["load_id"])
    assert new_load != prior_load_id
    new_rec = next(r for r in atlas_db.list_load_sources(new_load) if r.source_id == SRC)
    assert new_rec.final_task_count == 3


def test_qc_drop_cli_prunes_and_queues_re_run(tmp_path: Path) -> None:
    """The qc-drop CLI prunes and reports the selective revocation; due stages stay queued."""
    db_file = tmp_path / "atlas_qc_drop.db"
    store_root = tmp_path / "store"
    db = LocalAtlasDb(db_file)
    store = LocalObjectStore(store_root)
    _src, _deps = _seed_available_source(db, store, tmp_path / "seed", defective_task_ids=["t1", "t3"])
    db.close()

    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "qc-drop",
            "--dsn",
            str(db_file),
            "--source",
            SRC,
            "--storage-root",
            str(store_root),
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["dropped_count"] == 2
    assert payload["retained_tasks"] == 3
    assert payload["parent_tasks"] == 5
    assert payload["revoked_stages"] == [
        "build_env",
        "commit_db",
        "decontaminate",
        "dedup",
        "qc_review",
        "runtime_check",
    ]
    assert "final_status" not in payload  # no --apply-improve: due stages stay queued

    db2 = LocalAtlasDb(db_file)
    try:
        assert db2.get_registry_row(SRC) is not None and db2.get_registry_row(SRC).status == SourceStatus.PENDING
    finally:
        db2.close()


def test_qc_drop_refuses_zero_drop_and_requires_available(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    """qc_drop refuses clean panels (nothing to drop) and unknown sources."""
    _seed_available_source(atlas_db, object_store, tmp_path, defective_task_ids=[])
    with pytest.raises(ValueError, match="flagged no tasks"):
        run_qc_drop(db=atlas_db, store=object_store, source_id=SRC, stage_commit_sha="2" * 40)
    with pytest.raises(PrerequisiteMissingError, match="Unknown source_id"):
        run_qc_drop(db=atlas_db, store=object_store, source_id="demo/missing", stage_commit_sha="2" * 40)


# ---------------------------------------------------------------------------
# Real-source e2e: Marin:thoughtcrime (the 93.5%-issue Atlas source) through
# its real CurationRecipe converter and control executor, in an isolated
# local SQLite DB + LocalObjectStore. Real stored QC panels live in
# s3://marin-us-east-02a (not bulk-readable from a Mac), so the panel is
# synthesized here with the real QcPanelJudge row shape (lowercase verdicts).
# ---------------------------------------------------------------------------

THOUGHTCRIME_SOURCE_ID = "Marin:thoughtcrime"
_THOUGHTCRIME_REPO = "open-athena/Marin-Thoughtcrime"


def _thoughtcrime_row(idx: int) -> dict[str, object]:
    """One raw row with the real Marin-Thoughtcrime Parquet schema."""
    bash_tool = {
        "name": "bash",
        "description": "Execute a bash command.",
        "parameters": {"type": "object", "required": ["command"], "properties": {"command": {"type": "string"}}},
    }
    messages = [
        {"role": "system", "content": "You are an agent.\n\n<tools>\n- bash\n</tools>"},
        {"role": "user", "content": f"List the workspace {idx}."},
        {
            "role": "assistant",
            "content": "<|start_think|>Look first.<|end_think|>",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": "ls"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "a.txt\n"},
    ]
    reply_content = (
        "<|start_think|>Read it.<|end_think|>Reading."
        if idx % 10 in (1, 3, 5, 7, 9)
        else "<|start_think|>Read it.<|end_think|>"
    )
    return {
        "digest": f"{idx:064d}",
        "messages": json.dumps(messages),
        "tools": json.dumps([bash_tool]),
        "recorded_violation": "stray_end",
        "prompt_tokens": 1300 + idx,
        "benchmark": "bixbench-cli-marin-corrections",
        "task": f"bix-1-q{idx}",
        "model": "Grug-67B-A2B-Datakit-SFT-262K-2026.09.21",
        "run": "20261017-022041-bixbench-pi",
        "trial": f"bix-1-q{idx}__abc",
        "position": 4,
        "reply": json.dumps({"role": "assistant", "content": reply_content}),
    }


@dataclass
class _VerdictQcJudge:
    """QC judge whose rows carry the real QcPanelJudge verdict shape (lowercase)."""

    verdicts_by_task_id: dict[str, str]
    model_id: str = "glm-4.7-qc"

    def review_panel(self, tasks: list[TaskSpec]) -> QcPanelJudgment:
        rows: list[dict[str, object]] = []
        defective: list[str] = []
        for task in tasks:
            verdict = self.verdicts_by_task_id[task.task_id]
            is_issue = verdict in ("bad", "some_issues")
            if is_issue:
                defective.append(task.task_id)
            rows.append(
                {
                    "task_id": task.task_id,
                    "verdict": verdict,
                    "defective": is_issue,
                    "explanation": "recorded_violation stray_end" if is_issue else "well-formed reply",
                    "evidence_ids": [f"ev-{task.task_id}"],
                }
            )
        return QcPanelJudgment(
            verdict="Bad" if len(defective) > len(tasks) / 2 else "Some issues",
            defective_task_ids=sorted(defective),
            defect_counts={"bad": len(defective)},
            rows=rows,
        )


def test_qc_drop_real_source_marin_thoughtcrime(tmp_path: Path) -> None:
    """End-to-end qc_drop + atlas-improve against the real Marin:thoughtcrime source in an isolated DB.

    Uses the real CurationRecipe converter (prefix_row_task), the real TaskCompendiumControlExecutor
    (reasoning_markup grader + golden reply), and the real QcPanelJudge row shape with verdicts.
    The recorded issue rate is 45% (>= 20%). No live production Atlas Postgres or live
    atlas_v2_current load is touched.
    """
    raw = all_sources()[THOUGHTCRIME_SOURCE_ID]
    spec = convert_rl_data_source(raw, spec_commit_sha="a" * 40)
    assert spec.upstream.repo == _THOUGHTCRIME_REPO
    assert spec.converter.source_format == SourceFormat.PARQUET

    db = LocalAtlasDb(tmp_path / "thoughtcrime.db")
    store = LocalObjectStore(tmp_path / "store")

    fixture = tmp_path / "thoughtcrime_fixture"
    fixture.mkdir()
    LocalObjectStore(fixture).write_parquet_immutable("rows.parquet", [_thoughtcrime_row(idx) for idx in range(20)])

    # 45% issue rate: 9 of 20 rows are defective (5 bad + 4 some_issues).
    verdicts = {str(idx): "good" for idx in range(20)}
    for idx in (1, 3, 5, 7, 9):
        verdicts[str(idx)] = "bad"
    for idx in (11, 13, 15, 17):
        verdicts[str(idx)] = "some_issues"
    qc_judge = _VerdictQcJudge(verdicts_by_task_id=verdicts)

    deps = PerSourceDeps(
        store=store,
        license_fetcher=StaticLicenseFetcher({_THOUGHTCRIME_REPO: ("apache-2.0",)}),
        upstream_fetcher=LocalDirectoryUpstreamFetcher({_THOUGHTCRIME_REPO: fixture}),
        env_builder=FakeEnvBuilder(),
        runtime_runner=TaskCompendiumControlExecutor(controls_by_source={THOUGHTCRIME_SOURCE_ID: raw.config.controls}),
        triage_judge=FakeTriageJudge(),
        qc_judge=qc_judge,
        benchmark_corpus=BenchmarkCorpusPin(name="empty", benchmarks={}),
        git_ancestor_fn=lambda a, b: True,
        row_converter=MainRecipeRowConverter({THOUGHTCRIME_SOURCE_ID: raw}),
    )

    sha = "1" * 40
    batch = run_batch_pipeline(db=db, deps=deps, specs=[spec], stage_commit_sha=sha, main_commit_sha=sha)
    assert batch.outcomes[0].final_status == SourceStatus.AVAILABLE
    assert db.get_registry_row(THOUGHTCRIME_SOURCE_ID) is not None
    assert db.get_registry_row(THOUGHTCRIME_SOURCE_ID).final_task_count == 20

    # Freeze the prior Available load.
    prior_snap = run_snapshot_db(
        db=db, specs=[spec], run_id=uuid4(), iris_job_id=None, stage_commit_sha=sha, main_commit_sha=sha
    )
    prior_load_id = str(prior_snap.output_ref["load_id"])
    prior = next(r for r in db.list_load_sources(prior_load_id) if r.source_id == THOUGHTCRIME_SOURCE_ID)
    assert prior.final_task_count == 20

    result = run_qc_drop(db=db, store=store, source_id=THOUGHTCRIME_SOURCE_ID, stage_commit_sha="2" * 40)

    assert result.parent_tasks == 20
    assert result.retained_tasks == 11
    dropped_ids = {str(idx) for idx in (1, 3, 5, 7, 9, 11, 13, 15, 17)}
    assert result.dropped_task_keys == sorted(
        format_task_key(THOUGHTCRIME_SOURCE_ID, task_id) for task_id in dropped_ids
    )

    new_dedup = db.get_valid_receipt(THOUGHTCRIME_SOURCE_ID, StageName.DEDUP)
    assert new_dedup.input_pin["qc_drop"] is True
    assert new_dedup.input_pin["dropped_count"] == 9

    # Selective revocation preserved stages 1-3; the source is Pending awaiting 5..9.
    valid = db.get_valid_receipts(THOUGHTCRIME_SOURCE_ID)
    assert sorted(s.value for s in valid) == ["archive", "convert", "dedup", "license_check"]
    # Prior frozen load untouched.
    prior_after = next(r for r in db.list_load_sources(prior_load_id) if r.source_id == THOUGHTCRIME_SOURCE_ID)
    assert prior_after.final_task_count == 20
    assert prior_after.final_tasks_uri == prior.final_tasks_uri

    # Retained rows are byte-identical parent rows: same task_key membership in parent.
    pruned_rows = store.read_parquet_verified(
        new_dedup.output_ref["tasks_uri"], expected_sha256=new_dedup.output_ref["tasks_sha256"]
    )
    assert sorted(r["task_id"] for r in pruned_rows) == sorted(str(i) for i in range(20) if str(i) not in dropped_ids)

    # atlas-improve handoff: re-run the due stages 5..9 with the real adapters.
    outcome = run_source_pipeline(
        db=db,
        deps=deps,
        source=spec,
        verb=RunVerb.IMPROVE,
        stage_commit_sha="2" * 40,
        main_commit_sha=sha,
        on_main=True,
    )
    assert [s.value for s in outcome.executed_stages] == [
        "build_env",
        "runtime_check",
        "qc_review",
        "decontaminate",
        "commit_db",
    ]
    assert outcome.final_status == SourceStatus.AVAILABLE
    assert db.get_registry_row(THOUGHTCRIME_SOURCE_ID).final_task_count == 11

    # A new release cut snapshots the pruned count.
    new_snap = run_snapshot_db(
        db=db, specs=[spec], run_id=uuid4(), iris_job_id=None, stage_commit_sha=sha, main_commit_sha=sha
    )
    new_load = next(
        r for r in db.list_load_sources(str(new_snap.output_ref["load_id"])) if r.source_id == THOUGHTCRIME_SOURCE_ID
    )
    assert new_load.final_task_count == 11
    assert new_load.final_tasks_uri != prior.final_tasks_uri

    db.close()


def test_qc_drop_cli_apply_improve_real_source(tmp_path: Path) -> None:
    """The qc-drop --apply-improve CLI prunes and re-runs through commit_db against a real source.

    Seeds Marin:thoughtcrime to Available in an isolated SQLite DB (45% issue rate), then runs the
    real CLI command; the local improve path re-runs Stages 5..9 through the real adapters and the
    pruned task set is what gets re-committed, not the un-pruned parent set.
    """
    raw = all_sources()[THOUGHTCRIME_SOURCE_ID]
    spec = convert_rl_data_source(raw, spec_commit_sha="a" * 40)
    db_file = tmp_path / "thoughtcrime_cli.db"
    store_root = tmp_path / "store"
    db = LocalAtlasDb(db_file)
    store = LocalObjectStore(store_root)

    fixture = tmp_path / "thoughtcrime_fixture"
    fixture.mkdir()
    LocalObjectStore(fixture).write_parquet_immutable("rows.parquet", [_thoughtcrime_row(idx) for idx in range(20)])
    verdicts = {str(idx): "good" for idx in range(20)}
    for idx in (1, 3, 5, 7, 9):
        verdicts[str(idx)] = "bad"
    for idx in (11, 13, 15, 17):
        verdicts[str(idx)] = "some_issues"

    deps = PerSourceDeps(
        store=store,
        license_fetcher=StaticLicenseFetcher({_THOUGHTCRIME_REPO: ("apache-2.0",)}),
        upstream_fetcher=LocalDirectoryUpstreamFetcher({_THOUGHTCRIME_REPO: fixture}),
        env_builder=FakeEnvBuilder(),
        runtime_runner=TaskCompendiumControlExecutor(controls_by_source={THOUGHTCRIME_SOURCE_ID: raw.config.controls}),
        triage_judge=FakeTriageJudge(),
        qc_judge=_VerdictQcJudge(verdicts_by_task_id=verdicts),
        benchmark_corpus=BenchmarkCorpusPin(name="empty", benchmarks={}),
        git_ancestor_fn=lambda a, b: True,
        row_converter=MainRecipeRowConverter({THOUGHTCRIME_SOURCE_ID: raw}),
        storage_root=str(store_root),
    )
    sha = "a" * 40
    batch = run_batch_pipeline(db=db, deps=deps, specs=[spec], stage_commit_sha=sha, main_commit_sha=sha)
    assert batch.outcomes[0].final_status == SourceStatus.AVAILABLE
    db.close()

    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "qc-drop",
            "--dsn",
            str(db_file),
            "--source",
            THOUGHTCRIME_SOURCE_ID,
            "--storage-root",
            str(store_root),
            "--fixture-dir",
            str(fixture),
            "--apply-improve",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["dropped_count"] == 9
    assert payload["retained_tasks"] == 11
    assert payload["parent_tasks"] == 20
    assert payload["final_status"] == "Available"
    assert payload["executed_stages"] == ["build_env", "runtime_check", "qc_review", "decontaminate", "commit_db"]
    assert payload["dropped_task_keys"] == sorted(
        format_task_key(THOUGHTCRIME_SOURCE_ID, str(idx)) for idx in (1, 3, 5, 7, 9, 11, 13, 15, 17)
    )

    db2 = LocalAtlasDb(db_file)
    try:
        row = db2.get_registry_row(THOUGHTCRIME_SOURCE_ID)
        assert row is not None
        assert row.status == SourceStatus.AVAILABLE
        assert row.final_task_count == 11
    finally:
        db2.close()


def test_open_cli_store_uses_coreweave_for_s3(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = object()
    called = False

    def _fake_for_coreweave() -> object:
        nonlocal called
        called = True
        return sentinel

    monkeypatch.setattr(S3ObjectStore, "for_coreweave", classmethod(lambda cls: _fake_for_coreweave()))
    assert _open_cli_store("s3://marin-us-east-02a/marin/atlas-v2") is sentinel
    assert called is True


def test_qc_drop_commit_sha_avoids_git_and_marina_dsn_is_remote_queued(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "iris_no_git.db"
    store_root = tmp_path / "store"
    db = LocalAtlasDb(db_file)
    store = LocalObjectStore(store_root)
    source = make_source(source_id="demo/iris-qc-drop", repo="demo/iris-qc-drop")
    fixture = write_jsonl_fixture(
        tmp_path / "fx",
        [
            {"task_id": "t1", "prompt": "Good task", "answer": "1"},
            {"task_id": "t2", "prompt": "Bad task", "answer": "2"},
        ],
    )
    deps = replace(
        make_per_source_deps(
            store=store,
            fixtures_by_repo={"demo/iris-qc-drop": fixture},
            licenses_by_repo={"demo/iris-qc-drop": ("MIT",)},
            qc_judge=_VerdictQcJudge(verdicts_by_task_id={"t1": "good", "t2": "bad"}),
        ),
        storage_root=str(store_root),
    )
    sha = "b" * 40
    batch = run_batch_pipeline(db=db, deps=deps, specs=[source], stage_commit_sha=sha, main_commit_sha=sha)
    assert batch.outcomes[0].final_status == SourceStatus.AVAILABLE

    # Verify ensure_schema() recreates atlas_v2_source_audit_events even when registry already exists.
    with db._engine.begin() as conn:
        conn.execute(text("DROP TABLE atlas_v2_source_audit_events"))
    db.ensure_schema()
    assert db.list_source_audit_events("demo/iris-qc-drop") == []
    db.close()

    # Simulate an Iris container with no .git directory: current_git_sha() raises.
    monkeypatch.setattr(
        cli_module,
        "current_git_sha",
        lambda: (_ for _ in ()).throw(RuntimeError("not a git repository")),
    )
    explicit_sha = "c" * 40
    res = CliRunner().invoke(
        cli,
        [
            "qc-drop",
            "--dsn",
            str(db_file),
            "--source",
            "demo/iris-qc-drop",
            "--storage-root",
            str(store_root),
            "--commit-sha",
            explicit_sha,
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["dropped_count"] == 1
    assert payload["retained_tasks"] == 1

    # marina:// DSN must be treated as remote-queued (never falls through to local SQLite runner).
    db2 = LocalAtlasDb(db_file)
    try:
        dedup = db2.get_valid_receipt("demo/iris-qc-drop", StageName.DEDUP)
        assert dedup is not None and dedup.stage_commit_sha == explicit_sha
        remote = _improve_local_or_report(
            db=db2,
            dsn="marina://rl_data_catalog",
            source_id="demo/iris-qc-drop",
            fixture_dir=None,
            storage_root=str(store_root),
        )
        assert remote["executed_stages"] == []
        assert "build_env" in remote["due_stages"]
        assert "commit_db" in remote["due_stages"]
    finally:
        db2.close()
