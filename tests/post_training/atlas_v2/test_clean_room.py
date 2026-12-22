# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Atlas v2 clean-room catalog recreation and parity verification."""

import json
from pathlib import Path

from click.testing import CliRunner

from experiments.post_training.atlas_v2.clean_room import (
    LiveSourceSnapshot,
    recreate_catalog_clean_room,
    verify_clean_room_parity,
)
from experiments.post_training.atlas_v2.cli import cli
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    PER_SOURCE_STAGES,
    SourceStatus,
    StageName,
)
from tests.post_training.atlas_v2.support import recorded_available_source


def _synthetic_catalog() -> list[LiveSourceSnapshot]:
    return [
        recorded_available_source(
            source_id="src/avail-math",
            task_count=1250,
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/excl-license-ban",
            status=SourceStatus.EXCLUDED,
            primary_exclusion_reason="license-ban",
            all_exclusion_reasons=("license-ban",),
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/excl-license-missing",
            status=SourceStatus.EXCLUDED,
            primary_exclusion_reason="license-missing",
            all_exclusion_reasons=("license-missing",),
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/excl-creds",
            status=SourceStatus.EXCLUDED,
            primary_exclusion_reason="third-party-credentials-required",
            all_exclusion_reasons=("third-party-credentials-required",),
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/excl-delivery",
            status=SourceStatus.EXCLUDED,
            primary_exclusion_reason="delivery-contract-missing",
            all_exclusion_reasons=("delivery-contract-missing",),
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/excl-grader-missing",
            status=SourceStatus.EXCLUDED,
            primary_exclusion_reason="grader-missing",
            all_exclusion_reasons=("grader-missing",),
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/excl-static-zero",
            status=SourceStatus.EXCLUDED,
            primary_exclusion_reason="static-retention-zero",
            all_exclusion_reasons=("static-retention-zero",),
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/excl-no-backend",
            status=SourceStatus.EXCLUDED,
            primary_exclusion_reason="no-supported-backend",
            all_exclusion_reasons=("no-supported-backend",),
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/excl-grader-defect",
            status=SourceStatus.EXCLUDED,
            primary_exclusion_reason="grader-defect",
            all_exclusion_reasons=("grader-defect",),
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/excl-contam",
            status=SourceStatus.EXCLUDED,
            primary_exclusion_reason="contamination-risk",
            all_exclusion_reasons=("contamination-risk",),
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/pend-intake",
            status=SourceStatus.PENDING,
            stage_label="Intake queued",
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/pend-build-route",
            status=SourceStatus.PENDING,
            stage_label="Measurements pending",
            pending_reasons=("build-route-unrecorded",),
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/pend-measurements",
            status=SourceStatus.PENDING,
            stage_label="Measurements pending",
            pending_reasons=("examples-unmeasured", "filtration-incomplete"),
            task_count=400,
        ),
        LiveSourceSnapshot(
            intended_use="train",
            declared_tags=("rlvr",),
            source_id="src/deprecated-old",
            status=SourceStatus.DEPRECATED,
            replacement_source_id="src/avail-math",
            task_count=500,
        ),
    ]


def test_clean_room_recreate_and_verify_parity_across_all_statuses_and_stages(
    atlas_db: LocalAtlasDb,
) -> None:
    reference = _synthetic_catalog()
    summary = recreate_catalog_clean_room(db=atlas_db, snapshots=reference)

    assert summary.total_sources == len(reference)
    assert summary.status_counts == {
        "Available": 1,
        "Deprecated": 1,
        "Excluded": 9,
        "Pending": 3,
    }
    assert summary.pending_by_hold_stage == {
        "build_env": 1,
        "intake_queued": 1,
        "runtime_check": 1,
    }
    assert len(summary.action_list) == 1
    assert summary.action_list[0].signature == "examples-unmeasured"
    assert summary.action_list[0].affected_sources == ["src/pend-measurements"]

    report = verify_clean_room_parity(db=atlas_db, reference=reference, load_id=summary.load_id)
    assert report.ok is True
    assert report.mismatches == []
    assert report.invariant_errors == []

    # Spot-check stage receipt boundaries per status
    assert set(atlas_db.get_valid_receipts("src/avail-math")) == set(PER_SOURCE_STAGES)
    assert atlas_db.get_valid_receipts("src/pend-intake") == {}
    assert set(atlas_db.get_valid_receipts("src/pend-build-route")) == {
        StageName.LICENSE_CHECK,
        StageName.ARCHIVE,
        StageName.CONVERT,
        StageName.DEDUP,
    }
    assert set(atlas_db.get_valid_receipts("src/pend-measurements")) == {
        StageName.LICENSE_CHECK,
        StageName.ARCHIVE,
        StageName.CONVERT,
        StageName.DEDUP,
        StageName.BUILD_ENV,
    }
    assert set(atlas_db.get_valid_receipts("src/excl-no-backend")) == {
        StageName.LICENSE_CHECK,
        StageName.ARCHIVE,
        StageName.CONVERT,
        StageName.DEDUP,
        StageName.BUILD_ENV,
    }
    assert StageName.RUNTIME_CHECK not in atlas_db.get_valid_receipts("src/excl-no-backend")


def test_verify_parity_detects_status_and_reason_drift(atlas_db: LocalAtlasDb) -> None:
    reference = _synthetic_catalog()
    summary = recreate_catalog_clean_room(db=atlas_db, snapshots=reference)

    # Introduce a deliberate status drift in the clean-room DB and verify audit catches it.
    with atlas_db.transaction() as tx:
        tx.set_source_status("src/excl-grader-defect", SourceStatus.EXCLUDED, exclusion_reason="license-ban")

    report = verify_clean_room_parity(db=atlas_db, reference=reference, load_id=summary.load_id)
    assert report.ok is False
    assert any("src/excl-grader-defect" in m and "exclusion_reason" in m for m in report.mismatches)


def test_cli_clean_room_recreate_and_verify_parity_from_reference_json(tmp_path: Path) -> None:
    reference = _synthetic_catalog()
    ref_file = tmp_path / "reference.json"
    ref_file.write_text(json.dumps([s.to_dict() for s in reference]), encoding="utf-8")

    runner = CliRunner()
    rec_res = runner.invoke(cli, ["clean-room-recreate", "--reference-json", str(ref_file)])
    assert rec_res.exit_code == 0
    rec_payload = json.loads(rec_res.output)
    assert rec_payload["total_sources"] == len(reference)
    assert rec_payload["status_counts"]["Excluded"] == 9

    par_res = runner.invoke(cli, ["verify-parity", "--reference-json", str(ref_file)])
    assert par_res.exit_code == 0
    par_payload = json.loads(par_res.output)
    assert par_payload["ok"] is True
    assert par_payload["mismatches"] == []
    assert par_payload["invariant_errors"] == []


def test_clean_room_cli_rejects_postgres_dsn(tmp_path: Path) -> None:
    ref_file = tmp_path / "reference.json"
    ref_file.write_text(json.dumps([s.to_dict() for s in _synthetic_catalog()]), encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["clean-room-recreate", "--dsn", "postgresql://user:pass@localhost/atlas", "--reference-json", str(ref_file)],
    )
    assert res.exit_code != 0
    assert "restricted to local SQLite" in res.output
