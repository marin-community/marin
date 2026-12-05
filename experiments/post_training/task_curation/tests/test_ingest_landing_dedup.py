# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The landing registers the repair execution's own dedup receipt, version-keyed for the strict bind."""

import json
from dataclasses import replace

import pytest

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_registration import IngestAdmission
from experiments.post_training.task_curation.ingest_stages import landing as landing_module
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestMode
from experiments.post_training.task_curation.ingest_stages.landing import registered_dedup_rows
from experiments.post_training.task_curation.remediation_binding import RetainedReleaseReceipt
from experiments.post_training.task_curation.tests.test_remediation_publish import (  # noqa: F401
    frozen_population,
    retained_receipt,
)


@pytest.fixture(autouse=True)
def configured_sources(monkeypatch):
    monkeypatch.setattr("experiments.post_training.task_curation.sources.configured_sources", lambda: ())


def execution_with_starting(
    tmp_path,
    source_id: str,
    pipeline_version: str | None,
    *,
    mode: IngestMode = IngestMode.REPAIR,
    declared: bool = True,
) -> IngestExecution:
    policy = IngestConfig(
        source_id=source_id,
        upstream={"repository": "open-athena/fixture-landing-v1", "revision": "b" * 40, "path": "tasks.parquet"},
        intended_use=("train",),
        converter_module="experiments.post_training.task_curation.ingest_stages.converters.litmus",
        cluster="cw-us-east-02a",
        mode=mode,
    )
    entry = None if pipeline_version is None else {"pipeline": {"version": pipeline_version}}
    starting_document = {source_id: entry} if declared else {}
    starting = seal_manifest(starting_document, str(tmp_path / "starting-declarations.json"))
    return IngestExecution(
        policy=policy,
        source_revision="a" * 40,
        artifact_version="test",
        artifact_root=str(tmp_path / "artifacts"),
        worker_argv=("python", "-m", "worker"),
        initial_artifacts={"starting-declarations": starting},
    )


def admission_from(retained: RetainedReleaseReceipt, *, mode: IngestMode = IngestMode.REPAIR) -> IngestAdmission:
    return IngestAdmission(
        source_id=retained.source_id,
        policy=IngestConfig(
            source_id=retained.source_id,
            upstream={
                "repository": retained.publication.plan.source_dataset_id,
                "revision": retained.publication.plan.source_revision,
                "path": "tasks.parquet",
            },
            intended_use=("train",),
            converter_module="experiments.post_training.task_curation.ingest_stages.converters.litmus",
            cluster="cw-us-east-02a",
            mode=mode,
        ),
        retained=retained,
    )


def test_registered_dedup_rows_rekeys_to_the_starting_pipeline_version(tmp_path, request):
    """The execution's census receipt seals against the converter revision that measured
    it (the execution's own code identity); the registry row must serve the configured
    source's strict bind, which compares the starting declaration's recipe version."""
    _, receipt = request.getfixturevalue("retained_receipt")
    admission = admission_from(receipt)
    execution = execution_with_starting(tmp_path, admission.source_id, "fixture-recipe-10")

    rows = registered_dedup_rows(execution, admission)

    assert rows is not None
    [(key, row)] = rows.items()
    assert key == admission.source_id
    assert row["converter_version"] == "fixture-recipe-10"
    # The measurement provenance stays pinned to the execution, not re-keyed.
    assert row["converter_revision"] == receipt.original_info.within_source_dedup.converter_revision
    assert row["raw_count"] == receipt.original_info.within_source_dedup.raw_count
    assert row["unique_count"] == receipt.original_info.within_source_dedup.unique_count


def test_registered_dedup_rows_without_a_receipt_keeps_the_pointer_unchanged(tmp_path, request):
    """An execution that sealed no dedup census (the pre-repair flows) lands without a
    dedup row: publish_update keeps the expected dedup pointer unchanged."""
    _, receipt = request.getfixturevalue("retained_receipt")
    admission = admission_from(receipt)
    execution = execution_with_starting(tmp_path, admission.source_id, "fixture-recipe-10")
    admission = admission.model_copy(
        update={
            "retained": admission.retained.model_copy(
                update={"original_info": replace(admission.retained.original_info, within_source_dedup=None)}
            )
        }
    )

    assert registered_dedup_rows(execution, admission) is None


def test_registered_dedup_rows_skips_a_source_with_an_admitted_release_receipt(tmp_path, request, monkeypatch):
    """An oracle-filtered repair cohort's configured dataset rebinds to the admitted release
    at assembly time, and that rebind carries the fresh dedup evidence (the receipt's
    output_dedup). The shared dedup document keys the pre-filtration lineage population,
    whose dataset is the original pin, so the landing registers no row for it — a registered
    row contradicts the strict pre-filter binding (the nl2bash@repaired-20261118 overlap-gate
    refusals, 2026-12-01): the admission's upstream pin has left the configured pin."""
    _, receipt = request.getfixturevalue("retained_receipt")
    admission = admission_from(receipt)
    execution = execution_with_starting(tmp_path, admission.source_id, "fixture-recipe-10")
    _with_configured(monkeypatch, admission.source_id, "e" * 40, "configured-version-9")

    assert registered_dedup_rows(execution, admission) is None


def test_registered_dedup_rows_refuses_a_missing_starting_declaration(tmp_path, request):
    """The version re-key has no fallback: an execution whose starting declarations carry
    no pipeline for the source fails closed instead of guessing a version."""
    _, receipt = request.getfixturevalue("retained_receipt")
    admission = admission_from(receipt)
    execution = execution_with_starting(tmp_path, admission.source_id, None)

    try:
        registered_dedup_rows(execution, admission)
    except ValueError as error:
        assert "no pipeline" in str(error)
    else:
        raise AssertionError("the missing starting pipeline must fail closed")


def test_registered_dedup_rows_registers_a_fresh_ingest_at_its_sealed_version(tmp_path, request):
    """A fresh ingest enters the execution unknown (``require_starting_state`` accepts
    an unknown source for ingest mode), so its starting declarations carry no entry:
    the row registers at the admission's sealed pipeline version unchanged — the
    post-landing served source binds through that exact pipeline
    (``qualified_source`` builds it at ``original_pipeline.version``), so no re-key
    exists to perform (the RenaissanceLabsEU:math first fresh ingest, 2026-12-01)."""
    _, receipt = request.getfixturevalue("retained_receipt")
    admission = admission_from(receipt, mode=IngestMode.INGEST)
    execution = execution_with_starting(tmp_path, admission.source_id, None, mode=IngestMode.INGEST, declared=False)

    rows = registered_dedup_rows(execution, admission)

    assert rows is not None
    [(key, row)] = rows.items()
    assert key == admission.source_id
    sealed = admission.retained.original_pipeline.version
    assert row["converter_version"] == sealed
    assert row["converter_version"] == admission.retained.original_info.within_source_dedup.converter_version
    assert row["raw_count"] == receipt.original_info.within_source_dedup.raw_count
    assert row["unique_count"] == receipt.original_info.within_source_dedup.unique_count


def test_registered_dedup_rows_refuses_an_undeclared_repair_or_continuation(tmp_path, request):
    """Repair and continue enter through a declared starting row; an execution in
    those modes with no starting entry is a catalog gap and fails closed instead of
    registering a row at an unverified version."""
    _, receipt = request.getfixturevalue("retained_receipt")
    for mode in (IngestMode.REPAIR, IngestMode.CONTINUE):
        admission = admission_from(receipt, mode=mode)
        execution = execution_with_starting(tmp_path, admission.source_id, None, mode=mode, declared=False)

        try:
            registered_dedup_rows(execution, admission)
        except ValueError as error:
            assert mode.value in str(error)
        else:
            raise AssertionError(f"the undeclared {mode.value} execution must fail closed")


def test_the_registered_rows_round_trip_through_json(tmp_path, request):
    """The rows are JSON-serializable registry documents (the landing stages them into
    the registry archive)."""
    _, receipt = request.getfixturevalue("retained_receipt")
    admission = admission_from(receipt)
    execution = execution_with_starting(tmp_path, admission.source_id, "fixture-recipe-10")

    rows = registered_dedup_rows(execution, admission)

    assert rows is not None
    assert json.loads(json.dumps(rows)) == rows


def _with_configured(monkeypatch, source_id, revision, version):
    """Point the landing's configured-identity lookup at a fixture cohort."""
    monkeypatch.setattr(
        landing_module,
        "_configured_cohort_identity",
        lambda wanted: None if wanted != source_id else (revision, version),
    )


def test_registered_dedup_rows_rekeys_to_the_configured_version_at_the_same_pin(tmp_path, request, monkeypatch):
    """A repair whose upstream pin equals the configured declaration's pin re-keys its
    row to the configured recipe version, so the strict bind passes (safety_en's
    same-pin shape, baeae71d4b)."""
    _, receipt = request.getfixturevalue("retained_receipt")
    admission = admission_from(receipt)
    execution = execution_with_starting(tmp_path, admission.source_id, "fixture-recipe-10")
    _with_configured(monkeypatch, admission.source_id, admission.policy.upstream.revision, "configured-version-9")

    rows = registered_dedup_rows(execution, admission)

    assert rows is not None
    [(key, row)] = rows.items()
    assert key == admission.source_id
    assert row["converter_version"] == "fixture-recipe-10"
    assert row["source_revision"] == admission.policy.upstream.revision


def test_registered_dedup_rows_stages_no_row_when_the_pin_left_the_configured_identity(tmp_path, request, monkeypatch):
    """A re-qualification onto a retained release — the admission's upstream moved off
    the configured declaration's pin — stages no row: the strict binding runs before
    the admission applies, so a row keyed at the repair's own pin would mismatch the
    still-configured identity and fail the landing's own fingerprint CI (the stack-php
    and openswe_oss re-qualifications, 2026-12-01). The configured row keeps matching
    the configured identity; the served source binds the admission's sealed evidence
    instead — the pin-moving SWE-Lego shape (74e4630c52)."""
    _, receipt = request.getfixturevalue("retained_receipt")
    admission = admission_from(receipt)
    execution = execution_with_starting(tmp_path, admission.source_id, "fixture-recipe-10")
    _with_configured(monkeypatch, admission.source_id, "e" * 40, "configured-version-9")

    assert registered_dedup_rows(execution, admission) is None


def test_registered_dedup_rows_rekeys_when_the_source_is_not_configured(tmp_path, request, monkeypatch):
    """A source the catalog serves through another module (a pending repair-release
    cohort) has no configured identity: the starting declaration's version remains the
    re-key authority (the pre-existing behavior)."""
    _, receipt = request.getfixturevalue("retained_receipt")
    admission = admission_from(receipt)
    execution = execution_with_starting(tmp_path, admission.source_id, "fixture-recipe-10")
    monkeypatch.setattr(landing_module, "_configured_cohort_identity", lambda source_id: None)

    rows = registered_dedup_rows(execution, admission)

    assert rows is not None
    [(key, row)] = rows.items()
    assert key == admission.source_id
    assert row["converter_version"] == "fixture-recipe-10"
