# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Atlas v2 async enrichment (env_condense, grader_normalize, cross_source_overlap) & projection."""

import json
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from click.testing import CliRunner
from taskcompendium.source_fingerprints import DuplicateLabel

from experiments.post_training.atlas_v2.clean_room import (
    LiveSourceSnapshot,
    recreate_catalog_clean_room,
)
from experiments.post_training.atlas_v2.cli import cli
from experiments.post_training.atlas_v2.db import LocalAtlasDb, revoke_source
from experiments.post_training.atlas_v2.enrichment.cross_source_overlap import (
    compute_cross_source_overlap,
)
from experiments.post_training.atlas_v2.enrichment.env_condense import (
    run_env_condense,
)
from experiments.post_training.atlas_v2.enrichment.grader_normalize import (
    propose_grader_consolidations,
)
from experiments.post_training.atlas_v2.models import (
    GraderSpec,
    GraderType,
    IntegrityError,
    SourceStatus,
    StageName,
    TaskSpec,
)
from experiments.post_training.atlas_v2.projection import (
    project_api_load_meta,
    project_api_sources,
    project_api_status,
)
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.runner import run_batch_pipeline
from experiments.post_training.atlas_v2.stages.dedup import dedup_fingerprint_and_tag, write_dedup_outputs
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import (
    FakeEnvBuilder,
    FakeRuntimeRunner,
    FakeTriageJudge,
    make_per_source_deps,
    make_source,
    recorded_available_source,
    write_jsonl_fixture,
)


def test_env_condense_subset_integrity_and_derived_fork_workflow(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(
        tmp_path / "parent_swe",
        [
            {
                "task_id": "t1",
                "prompt": "Fix bug alpha",
                "answer": "patch_a",
                "dockerfile": "FROM python:3.12-slim\nRUN echo task1",
                "declared_startup_timeout": 30.0,
            },
            {
                "task_id": "t2",
                "prompt": "Fix bug beta",
                "answer": "patch_b",
                "dockerfile": "FROM python:3.12-slim\nRUN echo task2",
                "declared_startup_timeout": 30.0,
            },
        ],
    )
    parent = make_source(source_id="demo/swe-parent", repo="demo/swe-parent")
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/swe-parent": fixture_dir},
        licenses_by_repo={"demo/swe-parent": ("Apache-2.0",)},
    )
    run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[parent],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )

    child = make_source(source_id="demo/swe-parent-condensed", repo="demo/swe-parent")
    shared_dockerfile = "FROM python:3.12-slim\nRUN echo shared_base"

    # Guard: editing a prompt or adding a brand-new task MUST raise IntegrityError.
    tampered_task = TaskSpec(
        task_id="t1",
        prompt="fix Bug alpha",
        grader_type=GraderType.RULE_BASED,
        grader_config={"answer": "patch_a"},
        dockerfile=shared_dockerfile,
        declared_startup_timeout=30.0,
        intended_use="train",
    )
    with pytest.raises(IntegrityError):
        run_env_condense(
            storage_root=".",
            db=atlas_db,
            store=object_store,
            env_builder=FakeEnvBuilder(),
            runtime_runner=FakeRuntimeRunner(),
            triage_judge=FakeTriageJudge(),
            parent_source_id=parent.source_id,
            child_source=child,
            condensed_tasks=[tampered_task],
            main_commit_sha="1" * 40,
            stage_commit_sha="1" * 40,
            git_ancestor_fn=lambda a, b: True,
        )

    # The second Dockerfile fails to build after static admission.
    valid_child_task = TaskSpec(
        task_id="t1",
        prompt="Fix bug alpha",
        grader_type=GraderType.RULE_BASED,
        grader_config={"answer": "patch_a"},
        dockerfile=shared_dockerfile,
        declared_startup_timeout=30.0,
        intended_use="train",
    )
    failed_child_task = TaskSpec(
        task_id="t2",
        prompt="Fix bug beta",
        grader_type=GraderType.RULE_BASED,
        grader_config={"answer": "patch_b"},
        dockerfile="FROM python:3.12-slim\nRUN false",
        declared_startup_timeout=30.0,
        intended_use="train",
    )
    assert failed_child_task.env_digest is not None
    result = run_env_condense(
        storage_root=".",
        db=atlas_db,
        store=object_store,
        env_builder=FakeEnvBuilder(fail_digests={failed_child_task.env_digest}),
        runtime_runner=FakeRuntimeRunner(),
        triage_judge=FakeTriageJudge(),
        parent_source_id=parent.source_id,
        child_source=child,
        condensed_tasks=[valid_child_task, failed_child_task],
        main_commit_sha="1" * 40,
        stage_commit_sha="1" * 40,
        git_ancestor_fn=lambda a, b: True,
    )
    assert result.final_status == SourceStatus.AVAILABLE
    assert result.retained_tasks == 1
    assert result.dropped_from_parent == 1

    # Child inherited Stages 1/2/7/8 from parent and ran fresh 5/6/9.
    child_receipts = atlas_db.get_valid_receipts(child.source_id)
    for stage in (StageName.LICENSE_CHECK, StageName.ARCHIVE, StageName.QC_REVIEW, StageName.DECONTAMINATE):
        assert child_receipts[stage].input_pin["inherited_from_parent"] == parent.source_id
    assert StageName.BUILD_ENV in child_receipts
    assert StageName.RUNTIME_CHECK in child_receipts
    assert StageName.COMMIT_DB in child_receipts

    # Duplicate group links child under parent for the UI pulldown triangle.
    groups = atlas_db.list_duplicate_groups()
    assert any(m.source_id == child.source_id and m.parent_source_id == parent.source_id for m in groups)
    _, overlap_groups = compute_cross_source_overlap(db=atlas_db, store=object_store)
    assert any(member.source_id == child.source_id for member in overlap_groups)
    snapshot = run_snapshot_db(
        db=atlas_db, specs=[], run_id=uuid4(), iris_job_id=None, stage_commit_sha="1" * 40, main_commit_sha="1" * 40
    )
    rows = {row.source_id: row for row in atlas_db.list_load_sources(snapshot.load_id)}
    assert rows[child.source_id].duplicate_group_id == rows[parent.source_id].duplicate_group_id == result.group_id
    assert rows[child.source_id].relation == "env_condense_fork"
    child_row = rows[child.source_id]
    assert child_row.grading_environment is not None
    assert child_row.grading_environment["assessed_tasks"] == 1
    output = object_store.read_parquet_verified(child_row.final_tasks_uri, child_row.final_tasks_sha256)
    assert [task["task_id"] for task in output] == ["t1"]

    # Revoking the parent's license cascades automatically to the derived child and drifts it!
    revoke_source(atlas_db, source_id=parent.source_id, stage=StageName.LICENSE_CHECK, reason="parent license banned")
    child_row_after = atlas_db.get_registry_row(child.source_id)
    assert child_row_after is not None and child_row_after.status == SourceStatus.DRIFTED
    assert StageName.LICENSE_CHECK not in atlas_db.get_valid_receipts(child.source_id)
    assert StageName.COMMIT_DB not in atlas_db.get_valid_receipts(child.source_id)


def test_grader_normalize_clusters_duplicates_and_revokes_to_stage_3(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    f1 = write_jsonl_fixture(tmp_path / "m1", [{"task_id": "t1", "prompt": "1+1?", "answer": "2"}])
    f2 = write_jsonl_fixture(tmp_path / "m2", [{"task_id": "t2", "prompt": "2+2?", "answer": "4"}])
    f3 = write_jsonl_fixture(tmp_path / "m3", [{"task_id": "t3", "prompt": "3+3?", "answer": "6"}])

    s1 = replace(
        make_source(source_id="demo/math-1", repo="demo/math-1"),
        grader=GraderSpec(
            name="math_verify", grader_type=GraderType.RULE_BASED, version="v1", config={"family": "math"}
        ),
    )
    s2 = replace(
        make_source(source_id="demo/math-2", repo="demo/math-2"),
        grader=GraderSpec(
            name="math_verify", grader_type=GraderType.RULE_BASED, version="v1", config={"family": "math"}
        ),
    )
    s3 = replace(
        make_source(source_id="demo/math-3", repo="demo/math-3"),
        grader=GraderSpec(
            name="custom_math_regex", grader_type=GraderType.RULE_BASED, version="v1", config={"family": "math"}
        ),
    )
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/math-1": f1, "demo/math-2": f2, "demo/math-3": f3},
        licenses_by_repo={"demo/math-1": ("MIT",), "demo/math-2": ("MIT",), "demo/math-3": ("MIT",)},
    )
    run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[s1, s2, s3],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )

    proposals = propose_grader_consolidations(db=atlas_db, specs=[s1, s2, s3])
    assert len(proposals) == 1
    prop = proposals[0]
    assert prop.canonical_grader == "math_verify@v1"
    assert prop.duplicate_graders == ["custom_math_regex@v1"]
    assert len(prop.migrations) == 1
    assert prop.migrations[0].source_id == "demo/math-3"
    assert prop.migrations[0].revoke_stage == StageName.CONVERT
    # Proposal is strictly read-only: Available sources remain untouched until declarations change.
    row_s3 = atlas_db.get_registry_row("demo/math-3")
    assert row_s3 is not None and row_s3.status == SourceStatus.AVAILABLE


def test_cross_source_overlap_and_projection_roundtrip(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    f_big = write_jsonl_fixture(
        tmp_path / "big",
        [
            {"task_id": "b1", "prompt": "What is the capital of France?", "answer": "Paris"},
            {"task_id": "b2", "prompt": "What is the capital of Germany?", "answer": "Berlin"},
            {"task_id": "b3", "prompt": "What is the capital of Italy?", "answer": "Rome"},
        ],
    )
    f_sub = write_jsonl_fixture(
        tmp_path / "sub",
        [
            {"task_id": "s1", "prompt": "what is the capital of france?", "answer": "Paris"},
            {"task_id": "s2", "prompt": "What is the capital of Germany?", "answer": "Berlin"},
        ],
    )
    s_big = make_source(source_id="demo/geo-full", repo="demo/geo-full")
    s_sub = make_source(source_id="demo/geo-subset", repo="demo/geo-subset")
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/geo-full": f_big, "demo/geo-subset": f_sub},
        licenses_by_repo={"demo/geo-full": ("MIT",), "demo/geo-subset": ("MIT",)},
    )
    run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[s_big, s_sub],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    original = run_snapshot_db(
        db=atlas_db,
        specs=[s_big, s_sub],
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )

    overlaps, members = compute_cross_source_overlap(
        db=atlas_db,
        store=object_store,
        exact_threshold=0.8,
        jaccard_threshold=0.8,
    )
    assert len(overlaps) == 1
    assert overlaps[0].exact_containment == 1.0
    assert len(members) == 2

    # Cut a snapshot and verify rl_data_catalog read-model projection nests child under parent!
    snap = run_snapshot_db(
        db=atlas_db,
        specs=[s_big, s_sub],
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    load_id = str(snap.output_ref["load_id"])
    assert load_id != original.load_id
    assert all(
        source["duplicate_group"] is None for source in project_api_sources(atlas_db, original.load_id)["sources"]
    )

    meta = project_api_load_meta(atlas_db, load_id)
    assert meta["available_sources"] == 2
    assert meta["total_tasks"] == 5

    sources_api = project_api_sources(atlas_db, load_id)
    by_id = {s["id"]: s for s in sources_api["sources"]}
    assert by_id["demo/geo-subset"]["parent_source_id"] == "demo/geo-full"
    assert len(by_id["demo/geo-full"]["folded_children"]) == 1
    assert by_id["demo/geo-full"]["folded_children"][0]["source_id"] == "demo/geo-subset"


def test_projection_roundtrips_multi_status_clean_room_snapshot_and_cli(tmp_path: Path) -> None:
    db_file = tmp_path / "atlas_proj.sqlite"
    db = LocalAtlasDb(db_file)
    snapshots = [
        recorded_available_source(source_id="src/avail", task_count=100),
        LiveSourceSnapshot(
            source_id="src/excl",
            status=SourceStatus.EXCLUDED,
            primary_exclusion_reason="license-ban",
            intended_use="train",
            declared_tags=("rlvr",),
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/pend",
            status=SourceStatus.PENDING,
            stage_label="Measurements pending",
            pending_reasons=("examples-unmeasured",),
            task_count=50,
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/depr",
            status=SourceStatus.DEPRECATED,
            replacement_source_id="src/avail",
            task_count=80,
        ),
    ]
    summary = recreate_catalog_clean_room(db=db, snapshots=snapshots)
    status_api = project_api_status(db, summary.load_id)
    assert status_api["status_counts"] == {"Available": 1, "Deprecated": 1, "Drifted": 0, "Excluded": 1, "Pending": 1}
    assert status_api["excluded_by_reason"] == {"license-ban": 1}
    assert len(status_api["open_action_list"]) == 1
    db.close()

    runner = CliRunner()
    res = runner.invoke(cli, ["project-load", "--dsn", str(db_file), "--load-id", summary.load_id])
    assert res.exit_code == 0
    payload = json.loads(res.output)
    assert payload["load_meta"]["load_id"] == summary.load_id
    by_id = {s["id"]: s for s in payload["sources"]["sources"]}
    assert by_id["src/depr"]["replacement_source_id"] == "src/avail"


def test_cross_source_overlap_reads_prompts_for_old_fingerprints(
    atlas_db: LocalAtlasDb, object_store: LocalObjectStore
) -> None:
    legacy_task = TaskSpec(task_id="old", prompt="  Solve for X. ", grader_type=GraderType.RULE_BASED)
    legacy_tasks = object_store.write_parquet_immutable("old/tasks.parquet", [legacy_task.to_row()])
    legacy_fingerprints = object_store.write_parquet_immutable(
        "old/fingerprints.parquet", [{"task_id": "old", "prompt_sha256": "1" * 64}]
    )
    current_task = TaskSpec(task_id="new", prompt="solve for x.", grader_type=GraderType.UNIT_TEST)
    new_artifacts = write_dedup_outputs(
        object_store, out_prefix="new", dedup_out=dedup_fingerprint_and_tag([current_task])
    )
    with atlas_db.transaction() as tx:
        for source_id, (tasks, tasks_digest), (fingerprints, fp_digest) in (
            ("old", legacy_tasks, legacy_fingerprints),
            (
                "new",
                (new_artifacts.tasks_uri, new_artifacts.tasks_sha256),
                (new_artifacts.fingerprints_uri, new_artifacts.fingerprints_sha256),
            ),
        ):
            tx.upsert_registry_status(source_id=source_id, status=SourceStatus.AVAILABLE)
            tx.insert_stage_receipt(
                source_id=source_id,
                stage=StageName.DEDUP,
                stage_commit_sha="a" * 40,
                input_pin={},
                output_ref={
                    "tasks_uri": tasks,
                    "tasks_sha256": tasks_digest,
                    "fingerprints_uri": fingerprints,
                    "fingerprints_sha256": fp_digest,
                },
            )

    overlaps, _ = compute_cross_source_overlap(db=atlas_db, store=object_store)
    (pair,) = overlaps
    assert pair.exact_containment == 1.0
    assert pair.shared_exact_prompts == 1


def test_near_duplicate_sources_keep_partial_overlap(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    shared = [{"task_id": str(i), "prompt": f"Calculate {i} squared", "answer": str(i * i)} for i in range(24)]
    source_a = make_source(source_id="demo/a", repo="demo/a")
    source_b = make_source(source_id="demo/b", repo="demo/b")
    fixture_a = write_jsonl_fixture(
        tmp_path / "a", [*shared, {"task_id": "unique", "prompt": "Name a color", "answer": "Blue"}]
    )
    fixture_b = write_jsonl_fixture(
        tmp_path / "b", [*shared, {"task_id": "unique", "prompt": "Name a planet", "answer": "Mars"}]
    )
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/a": fixture_a, "demo/b": fixture_b},
        licenses_by_repo={"demo/a": ("MIT",), "demo/b": ("MIT",)},
    )
    run_batch_pipeline(
        db=atlas_db, deps=deps, specs=[source_a, source_b], stage_commit_sha="1" * 40, main_commit_sha="1" * 40
    )

    overlaps, _ = compute_cross_source_overlap(db=atlas_db, store=object_store)

    (pair,) = overlaps
    assert pair.exact_containment == pytest.approx(0.96)
    assert pair.verdict.label == DuplicateLabel.PARTIAL_OVERLAP
