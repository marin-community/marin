# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The receipt-binding admission's deterministic pieces (coordinator ruling
2026-11-29): the cohort entry's typed constants mirror the pymethods
selection-manifest structure, the receipts verify hash-fail-closed at load,
and the @sealed cohort's declaration derives its census, lexical and Daytona
fields from the verified bytes. The s3 fetches run at load by design (the
pending intake's first call reads its pinned artifacts)."""


import pytest

from experiments.post_training.task_curation.datasets import repair_releases
from experiments.post_training.task_curation.oracle_admitted_release import bind_oracle_admitted_release
from experiments.post_training.task_curation.sources import oracle_admitted_release_receipts


def test_binding_constants_cite_six_receipts_with_hashes():
    receipts = repair_releases.SWE_REBENCH_SEALED_RECEIPTS
    assert set(receipts) == {"census", "lexical", "grading", "sample_seal", "typed_exclusions", "wave_seal"}
    for name, binding in receipts.items():
        assert binding["uri"].startswith("s3://"), name
        assert len(binding["sha256"]) == 64, name


def test_manifest_mirrors_the_pymethods_selection_manifest_structure():
    manifest = repair_releases.SWE_REBENCH_SEALED_MANIFEST
    # the pymethods selection-manifest's field structure
    for field in (
        "source_id",
        "original_release",
        "originals",
        "admitted",
        "excluded",
        "conclusive_nonpassing_nop_controls",
        "oracle_campaign",
        "conversion_identity",
        "converter_revision",
        "content_QA",
        "registry_adoption",
    ):
        assert field in manifest, field
    assert manifest["originals"] == 7484
    assert manifest["admitted"] == 7207
    assert manifest["conclusive_nonpassing_nop_controls"] == 7484
    assert manifest["registry_adoption"] is False
    # the merged OracleFilterReceipt v4 is explicitly not required: the seal,
    # the typed exclusions and the grading census cover the chain
    assert "not required" in manifest["merged_oracle_filter_receipt_v4"]
    assert "cover the campaign chain" in manifest["merged_oracle_filter_receipt_v4"]


def test_verify_cohort_receipts_fails_closed_on_a_hash_mismatch():
    receipts = {
        "census": dict(repair_releases.SWE_REBENCH_SEALED_RECEIPTS["census"]),
        "lexical": {
            "uri": repair_releases.SWE_REBENCH_SEALED_RECEIPTS["lexical"]["uri"],
            "sha256": "0" * 64,
        },
    }
    with pytest.raises(ValueError, match="hash mismatch"):
        repair_releases.verify_cohort_receipts(receipts)


@pytest.mark.manual
def test_verify_cohort_receipts_passes_on_the_bound_hashes():
    """The gated live verification: the six s3 receipts fetch and hash-match.

    Run by hand on demand (never by CI): the landing-time check's own probe.
    """
    repair_releases.verify_cohort_receipts(repair_releases.SWE_REBENCH_SEALED_RECEIPTS)


def test_pinned_bindings_carry_the_verified_values():
    """The pinned structured fields (no network at load): the original population's
    dedup (the receipt's bind requires it) and the oversight evidence (the one
    receipt field the receipt's own bind does not carry)."""
    bindings = repair_releases.swe_rebench_sealed_bindings()
    dedup = bindings["within_source_dedup"]
    assert dedup.raw_count == 7484
    assert dedup.unique_count == 7484
    assert dedup.source_dataset_id == "open-athena/swe-rebench-v2-1-repaired-release-20261124-v1"
    assert dedup.source_revision == "937f71c7e245d8f80223c23f40b16a47423a656c"
    assert dedup.converter_version == "2026.11.20.2"
    assert (
        dedup.evidence_url
        == "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.24.1/release-v2-census/dedup/summary.json"
    )
    oversight = bindings["oversight"]
    assert oversight.level.value == "quick"
    assert oversight.reviewed == 7484
    assert oversight.admitted == 7207
    assert (
        oversight.receipt_uri == "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.20.1/wave-v11/seal.json"
    )
    # the six sealed receipts' constants stay bound for the landing-time verification
    assert set(repair_releases.SWE_REBENCH_SEALED_RECEIPTS) == {
        "census",
        "lexical",
        "grading",
        "sample_seal",
        "typed_exclusions",
        "wave_seal",
    }


def test_receipt_bind_serves_available_at_the_admitted_pin():
    """The receipt-binding admission's end state: the oracle-admitted release
    receipt's own bind drives the source's population to the admitted release,
    where it serves Available with zero claims."""
    source = next(
        s
        for s in repair_releases.bind_sealed_receipts(repair_releases.sources())
        if s.info.id == repair_releases.SWE_REBENCH_SEALED_MANIFEST["source_id"]
    )
    receipt = oracle_admitted_release_receipts()[source.info.id]
    bound = bind_oracle_admitted_release(source, receipt)
    declaration = bound.declaration.model_dump(mode="json")
    assert declaration["status"] == "Available"
    assert declaration["exclusion_claims"] == []
    assert declaration["dataset_id"] == "open-athena/swe-rebench-v2-1-repaired-release-20261126-v1"
    assert declaration["dataset_revision"] == "adaba5629b54ca31f8e6055ae2ae680d5555fd49"
    assert declaration["task_count"] == 7207
    assert declaration["oversight"] == "quick"
    # the census measured the release as TaskSpec rows
    assert declaration["task_format"] == "taskspec"
    # the lexical receipt: the clean private-release receipt the admission requires
    assert (declaration.get("lexical_contamination") or {}).get("receipt")


def test_bind_sealed_receipts_leaves_other_cohorts_untouched():
    cohorts = repair_releases.sources()
    bound = repair_releases.bind_sealed_receipts(cohorts)
    assert len(bound) == len(cohorts)
    for original, updated in zip(cohorts, bound, strict=True):
        if original.info.id == repair_releases.SWE_REBENCH_SEALED_MANIFEST["source_id"]:
            assert updated.info.within_source_dedup is not None
            assert updated.info.oversight is not None
            assert updated.info.oversight.level.value == "quick"
        else:
            assert updated.info == original.info
