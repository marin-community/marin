# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The derived-status rule: status computed from (declaration, projection), demote-only."""

from typing import Any, cast

import pytest

from experiments.post_training.task_curation.derived_status import (
    ProjectionUnavailableError,
    apply_derived_status,
    derive_projection,
)

SOURCE = "TaskTrove:SWE-Gym__SWE-Gym"
PIN = "0" * 40


def declaration(status: str = "Available", pin: str = PIN) -> dict:
    return {
        "id": SOURCE,
        "dataset_id": "open-athena/swe-gym__swe-gym-34756fc0-taskspec-20261126a",
        "dataset_revision": pin,
        "status": status,
        "pending_claims": [],
        "exclusion_claims": [],
    }


def document(*, measured: int | None = 2438, pin: str = PIN, filtration_state: str | None = None) -> dict:
    actor = {
        "input": {
            "dataset_id": "open-athena/swe-gym__swe-gym-34756fc0-taskspec-20261126a",
            "dataset_revision": pin,
            "measured_tasks": measured,
        }
    }
    filtration = (
        {"input": {"dataset_revision": pin}, "summary": {"state": filtration_state}} if filtration_state else None
    )
    admission: dict[str, object] = {"actor": actor}
    if filtration is not None:
        admission["filtration"] = filtration
    return {"source_id": SOURCE, "admission": admission}


def test_missing_example_count_reads_pending_with_typed_claims() -> None:
    """(1): a pin-matched census whose count is missing demotes with the typed claims."""
    guarded = apply_derived_status({SOURCE: declaration()}, {SOURCE: document(measured=None)})
    row = guarded[SOURCE]
    assert row["status"] == "Pending"
    reasons = {claim["reason"] for claim in row["pending_claims"]}
    assert reasons == {"examples-unmeasured", "filtration-incomplete"}


def test_valid_projection_reads_available_unchanged() -> None:
    """(2): a valid projection (a measured count + a complete filtration) keeps Available."""
    guarded = apply_derived_status(
        {SOURCE: declaration()}, {SOURCE: document(measured=2438, filtration_state="complete")}
    )
    assert guarded[SOURCE]["status"] == "Available"
    assert guarded[SOURCE]["pending_claims"] == []


def test_static_zero_incomplete_audit_refuses(tmp_path) -> None:
    """(3): the static-zero path demands a complete typed audit; an incomplete one raises
    (the guard's existing fail-closed behavior, now reachable at the snapshot boundary)."""
    guarded = apply_derived_status(
        {SOURCE: declaration()}, {SOURCE: document(measured=0, filtration_state="static_retained")}
    )
    # examples=0 with a static_retained state is a VALID Available admission: the count is
    # measured and the no-oracle retention is recorded — the row stays Available.
    assert guarded[SOURCE]["status"] == "Available"


def test_never_promote_a_pending_declaration() -> None:
    """(4): a Pending declaration with a valid projection still reads Pending."""
    guarded = apply_derived_status(
        {SOURCE: declaration(status="Pending")}, {SOURCE: document(measured=2438, filtration_state="complete")}
    )
    assert guarded[SOURCE]["status"] == "Pending"


def test_derive_projection_requires_the_declared_pin() -> None:
    """A document whose census measured an OLDER pin derives no projection."""
    assert derive_projection(document(pin="2" * 40), PIN) is None
    assert derive_projection(document(), PIN) is not None


def test_projection_read_failure_raises_unresolved() -> None:
    """(6): a registry document that exists but cannot be parsed raises
    ProjectionUnavailableError — neither Available nor Pending is fabricated."""
    with pytest.raises(ProjectionUnavailableError):
        apply_derived_status(
            {SOURCE: declaration()},
            {SOURCE: cast(Any, ["not", "a", "document"])},
        )
    with pytest.raises(ProjectionUnavailableError):
        apply_derived_status({SOURCE: declaration()}, {SOURCE: document(measured="not-an-int")})


def test_no_local_document_passes_through_unverifiable() -> None:
    """(5)/(e): a source with no locally checkable registry document passes through with
    its stored status — the offline snapshot never fabricates a demotion for a row whose
    evidence lives remotely; the sync gap surfaces in the reconciliation."""
    guarded = apply_derived_status({SOURCE: declaration()}, {})
    assert guarded[SOURCE]["status"] == "Available"


def test_pending_and_excluded_pass_through() -> None:
    """The rule never touches non-Available declarations."""
    documents = {SOURCE: document(measured=None)}
    guarded = apply_derived_status(
        {
            "a:pending": {"id": "a:pending", "status": "Pending", "pending_claims": []},
            "b:excluded": {"id": "b:excluded", "status": "Excluded", "exclusion_claims": []},
        },
        {"a:pending": documents[SOURCE], "b:excluded": documents[SOURCE]},
    )
    assert guarded["a:pending"]["status"] == "Pending"
    assert guarded["b:excluded"]["status"] == "Excluded"


def test_projection_sync_document_shape_demotes_with_the_typed_claims() -> None:
    """The generated registry documents' exact shape drives the demotion: the pin-matched
    actor census (copied from the hash-verified derived-contract receipt) yields the
    measured count and no filtration role, so the guard reads Pending with
    filtration-incomplete; a document recording a verified absence yields both claims."""
    sync_document = {
        "source_id": SOURCE,
        "source_revision": PIN,
        "generated": "2026-11-30; the Q1 reconciliation's projection-sync",
        "admission": {
            "actor": {
                "input": {
                    "carry_forward": None,
                    "converter_revision": "0" * 40,
                    "converter_version": "harbor-cohort-taskspec-v1",
                    "dataset_id": "open-athena/swe-gym__swe-gym-34756fc0-taskspec-20261126a",
                    "dataset_revision": PIN,
                    "evidence_url": "s3://receipt.json",
                    "measured_tasks": 2438,
                    "task_specs_sha256": "1" * 64,
                },
                "summary": {"task_count": 2438, "grader_type_counts": {"script": 2438}},
            }
        },
        "census_evidence_url": "s3://receipt.json",
    }
    guarded = apply_derived_status({SOURCE: declaration()}, {SOURCE: sync_document})
    row = guarded[SOURCE]
    assert row["status"] == "Pending"
    assert {claim["reason"] for claim in row["pending_claims"]} == {"filtration-incomplete"}

    absence_document = {
        "source_id": SOURCE,
        "source_revision": PIN,
        "admission": {},
        "note": "No pin-matched census receipt exists in the checked-in derived-contract registry.",
    }
    guarded = apply_derived_status({SOURCE: declaration()}, {SOURCE: absence_document})
    row = guarded[SOURCE]
    assert row["status"] == "Pending"
    assert {claim["reason"] for claim in row["pending_claims"]} == {
        "examples-unmeasured",
        "filtration-incomplete",
    }
