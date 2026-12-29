# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the report-only spec_sync drift comparison and its CLI entrypoint."""

import json
import sqlite3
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
    PER_SOURCE_STAGES,
    ConverterSpec,
    EnvSpec,
    ExecutionMode,
    QcTier,
    RegistryDigests,
    RLSource,
    SourceFormat,
    SourceStatus,
    StageModes,
    StageName,
)
from experiments.post_training.atlas_v2.stages.spec_sync import (
    DigestDriftKind,
    SpecDriftReport,
    detect_spec_drift,
    run_spec_sync,
)
from experiments.post_training.task_curation.sources import all_sources
from tests.post_training.atlas_v2.support import make_source

COMMIT_SHA = "1" * 40
DETECTED_AT = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
THOUGHTCRIME_SOURCE_ID = "Marin:thoughtcrime"

# One variant per field of `ConverterSpec`, all differing from the digest `make_source` declares.
CONVERTER_CHANGES = [
    pytest.param(ConverterSpec(name="jsonl_renamed", source_format=SourceFormat.JSONL, version="v1"), id="name"),
    pytest.param(ConverterSpec(name="jsonl_default", source_format=SourceFormat.JSONL, version="v2"), id="version"),
    pytest.param(ConverterSpec(name="jsonl_default", source_format=SourceFormat.PARQUET, version="v1"), id="format"),
    pytest.param(
        ConverterSpec(
            name="jsonl_default",
            source_format=SourceFormat.JSONL,
            version="v1",
            config={"callable": "pkg:convert"},
        ),
        id="config",
    ),
]

# One declared component change per drift component, with the stages `run_spec_sync` revokes for it:
# the directly gated stage plus its downstream cascade.
COMPONENT_CHANGES = [
    pytest.param(
        {"revision": "a" * 40},
        {"revision": "b" * 40},
        "upstream_digest",
        # An upstream-pin revision inherits the source_id's ingest-time license_check and
        # re-enters at archive (user ruling 2026-11-27).
        tuple(stage for stage in PER_SOURCE_STAGES if stage is not StageName.LICENSE_CHECK),
        id="upstream-pin",
    ),
    pytest.param(
        {"env_spec": EnvSpec(name="sandbox", version="v1")},
        {"env_spec": EnvSpec(name="sandbox", version="v2")},
        "env_digest",
        (
            StageName.BUILD_ENV,
            StageName.RUNTIME_CHECK,
            StageName.QC_REVIEW,
            StageName.DECONTAMINATE,
            StageName.COMMIT_DB,
        ),
        id="env-spec",
    ),
    pytest.param(
        {"grader_version": "v1"},
        {"grader_version": "v2"},
        "grader_digest",
        (StageName.RUNTIME_CHECK, StageName.QC_REVIEW, StageName.DECONTAMINATE, StageName.COMMIT_DB),
        id="grader",
    ),
    pytest.param(
        {"modes": StageModes()},
        {"modes": StageModes(qc_tier=QcTier.FULL)},
        "modes_digest",
        (StageName.QC_REVIEW, StageName.DECONTAMINATE, StageName.COMMIT_DB),
        id="modes-qc-tier",
    ),
    pytest.param(
        {"modes": StageModes()},
        {"modes": StageModes(build_mode=ExecutionMode.STRICT, decontam_mode=ExecutionMode.STRICT)},
        "modes_digest",
        (
            StageName.BUILD_ENV,
            StageName.RUNTIME_CHECK,
            StageName.QC_REVIEW,
            StageName.DECONTAMINATE,
            StageName.COMMIT_DB,
        ),
        id="modes-build-and-decontam",
    ),
]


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


def _detect(
    db: LocalAtlasDb,
    specs: Sequence[RLSource],
    *,
    source_ids: Sequence[str] | None = None,
) -> SpecDriftReport:
    return detect_spec_drift(db, specs, git_commit_sha=COMMIT_SHA, detected_at=DETECTED_AT, source_ids=source_ids)


def _db_state(db: LocalAtlasDb, source_ids: Sequence[str]) -> dict[str, Any]:
    """Snapshot everything drift detection must leave untouched."""
    return {
        "registry": db.list_registry_rows(),
        "receipts": {source_id: db.get_valid_receipts(source_id) for source_id in source_ids},
        "audit_events": db.list_source_audit_events(),
    }


def _seed_receipts(db: LocalAtlasDb, source_id: str, stages: Sequence[StageName] = PER_SOURCE_STAGES) -> None:
    with db.transaction() as tx:
        for stage in stages:
            tx.insert_stage_receipt(
                source_id=source_id,
                stage=stage,
                stage_commit_sha=COMMIT_SHA,
                input_pin={},
                output_ref={"disposition": "pass"},
            )


def test_unchanged_digests_report_no_drift_and_write_nothing(atlas_db: LocalAtlasDb) -> None:
    source = make_source(source_id="demo/steady")
    _register(atlas_db, source)
    _seed_receipts(atlas_db, source.source_id)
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


@pytest.mark.parametrize(("stored", "declared", "component", "affected_stages"), COMPONENT_CHANGES)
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
    _seed_receipts(atlas_db, source_id)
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


@pytest.mark.parametrize("converter", CONVERTER_CHANGES)
def test_converter_change_reports_no_drift_and_leaves_the_catalog_untouched(
    atlas_db: LocalAtlasDb,
    converter: ConverterSpec,
) -> None:
    source_id = "demo/converter-moved"
    stored_source = make_source(source_id=source_id)
    declared_source = replace(stored_source, converter=converter)
    assert stored_source.converter.digest() != declared_source.converter.digest()
    _register(atlas_db, stored_source)
    _seed_receipts(atlas_db, source_id)
    before = _db_state(atlas_db, [source_id])

    report = _detect(atlas_db, [declared_source])

    assert report.has_drift is False
    assert report.source_drifts == ()
    assert report.new_sources == ()
    assert report.undeclared_sources == ()
    assert _db_state(atlas_db, [source_id]) == before


@pytest.mark.parametrize("converter", CONVERTER_CHANGES)
def test_converter_change_revokes_no_stage_and_writes_nothing(
    atlas_db: LocalAtlasDb,
    converter: ConverterSpec,
) -> None:
    source_id = "demo/converter-moved"
    stored_source = make_source(source_id=source_id)
    declared_source = replace(stored_source, converter=converter)
    assert stored_source.converter.digest() != declared_source.converter.digest()
    _register(atlas_db, stored_source)
    _seed_receipts(atlas_db, source_id)
    before = _db_state(atlas_db, [source_id])

    events = run_spec_sync(atlas_db, [declared_source], git_commit_sha="2" * 40, on_main=True)

    assert events == []
    assert set(atlas_db.get_valid_receipts(source_id)) == set(PER_SOURCE_STAGES)
    assert _db_state(atlas_db, [source_id]) == before


@pytest.mark.parametrize(("stored", "declared", "_component", "revoked_stages"), COMPONENT_CHANGES)
def test_remaining_components_still_revoke_their_stages(
    atlas_db: LocalAtlasDb,
    stored: dict[str, Any],
    declared: dict[str, Any],
    _component: str,
    revoked_stages: tuple[StageName, ...],
) -> None:
    source_id = "demo/still-drifts"
    stored_source = make_source(source_id=source_id, **stored)
    declared_source = make_source(source_id=source_id, **declared)
    _register(atlas_db, stored_source)
    _seed_receipts(atlas_db, source_id)

    events = run_spec_sync(atlas_db, [declared_source], git_commit_sha="2" * 40, on_main=True)

    assert len(events) == 1
    assert set(events[0].revoked_stages) == set(revoked_stages)
    assert set(atlas_db.get_valid_receipts(source_id)) == set(PER_SOURCE_STAGES) - set(revoked_stages)


def test_unstamped_registry_row_reports_uninitialized_digests_not_drift(atlas_db: LocalAtlasDb) -> None:
    source = make_source(source_id="demo/unstamped")
    _register(atlas_db, source, stamped=False)
    _seed_receipts(atlas_db, source.source_id)
    before = _db_state(atlas_db, [source.source_id])

    report = _detect(atlas_db, [source])

    assert report.has_drift is False
    assert report.uninitialized_sources == (source.source_id,)
    drift = report.source_drifts[0]
    assert drift.uninitialized is True
    # env_digest stays unreported: a NULL stored env digest is the declared value when no env_spec exists.
    # converter_digest stays unreported: a converter is not part of the drift baseline.
    assert {change.component for change in drift.changed_components} == {
        "upstream_digest",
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


def test_filtered_run_judges_only_the_registry_rows_it_asked_about(atlas_db: LocalAtlasDb) -> None:
    asked = make_source(source_id="demo/asked")
    other = make_source(source_id="demo/other")
    retired = make_source(source_id="demo/retired")
    _register(atlas_db, asked)
    _register(atlas_db, other)
    _register(atlas_db, retired, status=SourceStatus.REMOVED)

    report = _detect(atlas_db, [asked], source_ids=[asked.source_id])

    assert report.sources_checked == 1
    assert report.undeclared_sources == ()
    assert report.new_sources == ()
    assert report.has_drift is False


def test_filtered_run_still_names_a_requested_source_the_catalog_holds_but_main_dropped(
    atlas_db: LocalAtlasDb,
) -> None:
    declared = make_source(source_id="demo/declared")
    dropped = make_source(source_id="demo/dropped")
    _register(atlas_db, declared)
    _register(atlas_db, dropped)

    report = _detect(atlas_db, [declared], source_ids=[declared.source_id, dropped.source_id])

    assert report.undeclared_sources == (dropped.source_id,)
    assert report.has_drift is True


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
        _seed_receipts(db, source.source_id)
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


def test_drift_report_cli_refuses_a_sqlite_file_that_is_not_an_atlas_catalog(tmp_path: Path) -> None:
    other = tmp_path / "other.db"
    connection = sqlite3.connect(other)
    connection.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
    connection.commit()
    connection.close()

    result = CliRunner().invoke(
        cli,
        ["drift-report", "--dsn", str(other), "--commit-sha", COMMIT_SHA],
        standalone_mode=False,
    )

    assert isinstance(result.exception, BadParameter)
    assert result.exception.param_hint == "--dsn"
    # Opening the file must not create the Atlas tables in it.
    connection = sqlite3.connect(other)
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    connection.close()
    assert tables == {"unrelated"}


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
