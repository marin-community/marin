# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the report-only spec_sync drift comparison and its CLI entrypoint."""

import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from click import BadParameter
from click.testing import CliRunner

from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.cli import cli
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    DuplicateGroupMember,
    EnvSpec,
    ExecutionMode,
    QcTier,
    RegistryDigests,
    RLSource,
    SourceStatus,
    StageModes,
    StageName,
)
from experiments.post_training.atlas_v2.stages.spec_sync import (
    DigestDriftKind,
    SpecDriftReport,
    detect_spec_drift,
)
from experiments.post_training.task_curation.sources import all_sources
from tests.post_training.atlas_v2.support import make_source

COMMIT_SHA = "1" * 40
DETECTED_AT = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
THOUGHTCRIME_SOURCE_ID = "Marin:thoughtcrime"


def _register(
    db: LocalAtlasDb,
    source: RLSource,
    *,
    digests: RegistryDigests | None = None,
    stamped: bool = True,
    status: SourceStatus = SourceStatus.PENDING,
    parent_source_id: str | None = None,
) -> None:
    """Write one registry row the way spec_sync or a clean-room replay would."""
    with db.transaction() as tx:
        tx.upsert_registry_status(
            source_id=source.source_id,
            status=status,
            parent_source_id=parent_source_id,
            digests=digests if digests is not None else (source.component_digests() if stamped else None),
            upstream=source.upstream,
            spec_commit_sha=source.spec_commit_sha,
            on_main=True,
        )


def _detect(db: LocalAtlasDb, specs: Sequence[RLSource]) -> SpecDriftReport:
    return detect_spec_drift(db, specs, git_commit_sha=COMMIT_SHA, detected_at=DETECTED_AT)


def _db_state(db: LocalAtlasDb, source_ids: Sequence[str]) -> dict[str, Any]:
    """Snapshot everything drift detection must leave untouched."""
    return {
        "registry": db.list_registry_rows(),
        "receipts": {source_id: db.get_valid_receipts(source_id) for source_id in source_ids},
        "audit_events": db.list_source_audit_events(),
    }


def _seed_receipt(db: LocalAtlasDb, source_id: str) -> None:
    with db.transaction() as tx:
        tx.insert_stage_receipt(
            source_id=source_id,
            stage=StageName.LICENSE_CHECK,
            stage_commit_sha=COMMIT_SHA,
            input_pin={},
            output_ref={"disposition": "permit"},
        )


def test_unchanged_digests_report_no_drift_and_write_nothing(atlas_db: LocalAtlasDb) -> None:
    source = make_source(source_id="demo/steady")
    _register(atlas_db, source)
    _seed_receipt(atlas_db, source.source_id)
    before = _db_state(atlas_db, [source.source_id])

    report = _detect(atlas_db, [source])

    assert report.git_commit_sha == COMMIT_SHA
    assert report.sources_checked == 1
    assert report.has_drift is False
    assert report.source_drifts == ()
    assert report.new_sources == ()
    assert report.undeclared_sources == ()
    assert report.uninitialized_sources == ()
    assert _db_state(atlas_db, [source.source_id]) == before


@pytest.mark.parametrize(
    ("stored", "declared", "component", "affected_stages"),
    [
        pytest.param(
            {"revision": "a" * 40},
            {"revision": "b" * 40},
            "upstream_digest",
            (StageName.LICENSE_CHECK,),
            id="upstream-pin",
        ),
        pytest.param(
            {"converter_version": "v1"},
            {"converter_version": "v2"},
            "converter_digest",
            (StageName.CONVERT,),
            id="converter",
        ),
        pytest.param(
            {"env_spec": EnvSpec(name="sandbox", version="v1")},
            {"env_spec": EnvSpec(name="sandbox", version="v2")},
            "env_digest",
            (StageName.BUILD_ENV,),
            id="env-spec",
        ),
        pytest.param(
            {"grader_version": "v1"},
            {"grader_version": "v2"},
            "grader_digest",
            (StageName.RUNTIME_CHECK,),
            id="grader",
        ),
        pytest.param(
            {"modes": StageModes()},
            {"modes": StageModes(qc_tier=QcTier.FULL)},
            "modes_digest",
            (StageName.QC_REVIEW,),
            id="modes-qc-tier",
        ),
        pytest.param(
            {"modes": StageModes()},
            {"modes": StageModes(build_mode=ExecutionMode.STRICT, decontam_mode=ExecutionMode.STRICT)},
            "modes_digest",
            (StageName.BUILD_ENV, StageName.DECONTAMINATE),
            id="modes-build-and-decontam",
        ),
    ],
)
def test_changed_component_reports_old_new_digest_and_affected_stages(
    atlas_db: LocalAtlasDb,
    stored: dict[str, Any],
    declared: dict[str, Any],
    component: str,
    affected_stages: tuple[StageName, ...],
) -> None:
    source_id = "demo/drift"
    stored_source = make_source(source_id=source_id, **stored)
    declared_source = make_source(source_id=source_id, **declared)
    stored_digests = stored_source.component_digests()
    _register(atlas_db, stored_source, digests=stored_digests)
    _seed_receipt(atlas_db, source_id)
    before = _db_state(atlas_db, [source_id])

    report = _detect(atlas_db, [declared_source])

    assert report.has_drift is True
    assert report.new_sources == ()
    assert report.undeclared_sources == ()
    assert len(report.source_drifts) == 1
    drift = report.source_drifts[0]
    assert (drift.source_id, drift.status, drift.uninitialized) == (source_id, SourceStatus.PENDING, False)
    assert [change.component for change in drift.changed_components] == [component]
    change = drift.changed_components[0]
    assert change.kind == DigestDriftKind.CHANGED
    assert change.old_digest == getattr(stored_digests, component)
    assert change.new_digest == getattr(declared_source.component_digests(), component)
    assert change.affected_stages == affected_stages
    assert _db_state(atlas_db, [source_id]) == before


def test_unstamped_registry_row_reports_uninitialized_digests_not_drift(atlas_db: LocalAtlasDb) -> None:
    source = make_source(source_id="demo/unstamped")
    _register(atlas_db, source, stamped=False)
    _seed_receipt(atlas_db, source.source_id)
    before = _db_state(atlas_db, [source.source_id])

    report = _detect(atlas_db, [source])

    assert report.has_drift is False
    assert report.uninitialized_sources == (source.source_id,)
    drift = report.source_drifts[0]
    assert drift.uninitialized is True
    # env_digest stays unreported: a NULL stored env digest is the declared value when no env_spec exists.
    assert {change.component for change in drift.changed_components} == {
        "upstream_digest",
        "converter_digest",
        "grader_digest",
        "modes_digest",
    }
    assert {change.kind for change in drift.changed_components} == {DigestDriftKind.UNINITIALIZED}
    assert all(change.old_digest is None for change in drift.changed_components)
    assert _db_state(atlas_db, [source.source_id]) == before


def test_added_and_undeclared_sources_exclude_derived_and_removed_rows(atlas_db: LocalAtlasDb) -> None:
    kept = make_source(source_id="demo/kept")
    added = make_source(source_id="demo/added")
    dropped = make_source(source_id="demo/dropped")
    derived = make_source(source_id="demo/derived")
    retired = make_source(source_id="demo/retired")
    _register(atlas_db, kept)
    _register(atlas_db, dropped)
    _register(atlas_db, derived, parent_source_id=kept.source_id)
    _register(atlas_db, retired, status=SourceStatus.REMOVED)

    report = _detect(atlas_db, [kept, added])

    assert report.new_sources == ("demo/added",)
    assert report.undeclared_sources == ("demo/dropped",)
    assert report.source_drifts == ()
    assert report.has_drift is True


def test_a_duplicate_group_member_is_reported_as_collapsed_not_undeclared(atlas_db: LocalAtlasDb) -> None:
    kept = make_source(source_id="demo/kept")
    parent = make_source(source_id="demo/near-subset-parent")
    subset = make_source(source_id="demo/near-subset")
    _register(atlas_db, kept)
    _register(atlas_db, parent)
    _register(atlas_db, subset)
    with atlas_db.transaction() as tx:
        tx.upsert_duplicate_group_members(
            [
                DuplicateGroupMember(
                    group_id="overlap:demo-near-subset-parent",
                    source_id=parent.source_id,
                    parent_source_id=None,
                    overlap_fraction=1.0,
                    relation="canonical_parent",
                ),
                DuplicateGroupMember(
                    group_id="overlap:demo-near-subset-parent",
                    source_id=subset.source_id,
                    parent_source_id=parent.source_id,
                    overlap_fraction=0.96,
                    relation="cross_source_overlap",
                ),
            ]
        )

    report = _detect(atlas_db, [kept])

    assert report.undeclared_sources == ("demo/near-subset-parent",)
    assert report.collapsed_sources == ("demo/near-subset",)
    assert report.to_dict()["collapsed_sources"] == ["demo/near-subset"]


def test_undeclared_rows_in_excluded_or_deprecated_status_do_not_report_drift(atlas_db: LocalAtlasDb) -> None:
    kept = make_source(source_id="demo/kept")
    available = make_source(source_id="demo/available")
    excluded = make_source(source_id="demo/excluded")
    deprecated = make_source(source_id="demo/deprecated")
    _register(atlas_db, kept)
    _register(atlas_db, available)
    _register(atlas_db, excluded, status=SourceStatus.EXCLUDED)
    _register(atlas_db, deprecated, status=SourceStatus.DEPRECATED)

    # A catalog row that is still in service but declared nowhere is a declaration gap.
    report = _detect(atlas_db, [kept])
    assert report.undeclared_sources == (available.source_id,)
    assert report.has_drift is True

    # Once main declares that row, only out-of-service rows are left, and they report nothing.
    report = _detect(atlas_db, [kept, available])
    assert report.undeclared_sources == ()
    assert report.new_sources == ()
    assert report.source_drifts == ()
    assert report.has_drift is False


def test_drift_report_cli_prints_json_without_mutating_the_database(tmp_path: Path) -> None:
    db_path = tmp_path / "atlas.db"
    db = LocalAtlasDb(db_path)
    try:
        source = convert_rl_data_source(all_sources()[THOUGHTCRIME_SOURCE_ID], spec_commit_sha=COMMIT_SHA)
        _register(db, source)
        _seed_receipt(db, source.source_id)
        before = _db_state(db, [source.source_id])
    finally:
        db.close()

    result = CliRunner().invoke(
        cli,
        [
            "drift-report",
            "--dsn",
            str(db_path),
            "--commit-sha",
            COMMIT_SHA,
            "--source",
            THOUGHTCRIME_SOURCE_ID,
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.output[result.output.index("{") :])
    assert report["git_commit_sha"] == COMMIT_SHA
    assert datetime.fromisoformat(report["detected_at"]).tzinfo is not None
    assert report["drift"] is False
    assert report["source_drifts"] == []
    assert report["undeclared_sources"] == []

    reopened = LocalAtlasDb(db_path)
    try:
        assert _db_state(reopened, [source.source_id]) == before
    finally:
        reopened.close()


def test_drift_report_cli_names_the_source_and_stage_in_the_default_output(tmp_path: Path) -> None:
    db_path = tmp_path / "atlas.db"
    db = LocalAtlasDb(db_path)
    try:
        source = convert_rl_data_source(all_sources()[THOUGHTCRIME_SOURCE_ID], spec_commit_sha=COMMIT_SHA)
        # A stored grader digest from an older main keeps spec_digest stamped but makes the grader drift.
        _register(db, source, digests=replace(source.component_digests(), grader_digest="d" * 64))
    finally:
        db.close()

    result = CliRunner().invoke(
        cli,
        ["drift-report", "--dsn", str(db_path), "--commit-sha", COMMIT_SHA, "--source", THOUGHTCRIME_SOURCE_ID],
    )

    assert result.exit_code == 0, result.output
    assert THOUGHTCRIME_SOURCE_ID in result.output
    assert "grader_digest" in result.output
    assert StageName.RUNTIME_CHECK.value in result.output


def test_drift_report_cli_reads_the_dsn_from_the_atlas_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "atlas.db"
    db = LocalAtlasDb(db_path)
    try:
        source = convert_rl_data_source(all_sources()[THOUGHTCRIME_SOURCE_ID], spec_commit_sha=COMMIT_SHA)
        _register(db, source)
    finally:
        db.close()
    monkeypatch.setenv("ATLAS_DSN", str(db_path))

    result = CliRunner().invoke(
        cli,
        ["drift-report", "--commit-sha", COMMIT_SHA, "--source", THOUGHTCRIME_SOURCE_ID],
    )

    assert result.exit_code == 0, result.output
    assert COMMIT_SHA[:10] in result.output
    assert THOUGHTCRIME_SOURCE_ID not in result.output


def test_drift_report_cli_requires_a_dsn_or_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ATLAS_DSN", raising=False)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path / "secrets"))

    result = CliRunner().invoke(cli, ["drift-report", "--commit-sha", COMMIT_SHA])

    assert result.exit_code == 2
    assert "ATLAS_DSN" in result.output


def test_drift_report_cli_refuses_a_missing_sqlite_catalog(tmp_path: Path) -> None:
    missing = tmp_path / "absent.db"

    result = CliRunner().invoke(
        cli,
        ["drift-report", "--dsn", str(missing), "--commit-sha", COMMIT_SHA],
        standalone_mode=False,
    )

    assert isinstance(result.exception, BadParameter)
    assert result.exception.param_hint == "--dsn"
    assert not missing.exists()


def test_drift_report_cli_refuses_a_local_output_uri(tmp_path: Path) -> None:
    db_path = tmp_path / "atlas.db"
    db = LocalAtlasDb(db_path)
    db.close()

    result = CliRunner().invoke(
        cli,
        ["drift-report", "--dsn", str(db_path), "--commit-sha", COMMIT_SHA, "--output-uri", str(tmp_path / "out.json")],
        standalone_mode=False,
    )

    assert isinstance(result.exception, BadParameter)
    assert result.exception.param_hint == "--output-uri"
