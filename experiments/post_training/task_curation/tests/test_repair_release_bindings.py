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
    """The pinned structured fields (no network at load) carry the verified receipt values."""
    bindings = repair_releases.swe_rebench_sealed_bindings()
    census_input = bindings["actor_census_input"]
    assert census_input.dataset_id == "open-athena/swe-rebench-v2-1-repaired-release-20261126-v1"
    assert census_input.dataset_revision == "adaba5629b54ca31f8e6055ae2ae680d5555fd49"
    assert census_input.measured_tasks == 7207
    assert census_input.task_specs_sha256 == "1342a1445bfe5d67f5ad396ad7c8e2d57029e585169644d89d70cf6897c85267"
    assert census_input.evidence_url == repair_releases.SWE_REBENCH_SEALED_RECEIPTS["census"]["uri"]
    lexical = bindings["lexical_contamination"]
    assert lexical.contaminated_tasks == 0
    assert lexical.contaminated_fraction == 0.0
    assert lexical.max_overlap == 0.0
    assert lexical.measured_tasks == 7207
    # the clean private-release receipt: the training-use lexical admission requires it
    assert lexical.receipt is not None
    assert lexical.receipt.use.value == "train"
    assert lexical.receipt.status.value == "clean"
    assert lexical.receipt.release.private is True
    assert lexical.receipt.release.format == "taskcompendium"
    assert bindings["grading_environment"].status_counts == {"matched": 7207}
    assert bindings["oversight"].level.value == "quick"
    assert bindings["daytona_snapshot_count"] == 8
    assert bindings["daytona_machine_slots"] == 7207
    assert bindings["daytona_execution_failures"] == 0
    # the count basis cites the census receipt's uri and hash
    assert repair_releases.SWE_REBENCH_SEALED_RECEIPTS["census"]["uri"] in bindings["daytona_count_basis"]


def test_sealed_source_serves_available_at_the_retained_pin():
    """The receipt-binding admission's end state: the cohort source serves
    Available with zero claims at the census-measured retained pin."""
    source = next(
        s
        for s in repair_releases.bind_sealed_receipts(repair_releases.sources())
        if s.info.id == repair_releases.SWE_REBENCH_SEALED_MANIFEST["source_id"]
    )
    declaration = source.declaration.model_dump(mode="json")
    assert declaration["status"] == "Available"
    assert declaration["exclusion_claims"] == []
    assert declaration["dataset_id"] == "open-athena/swe-rebench-v2-1-repaired-release-20261126-v1"
    assert declaration["dataset_revision"] == "adaba5629b54ca31f8e6055ae2ae680d5555fd49"
    assert declaration["task_count"] == 7207
    assert declaration["oversight"] == "quick"
    # the census measured the release as TaskSpec rows
    assert declaration["task_format"] == "taskspec"


def test_bind_sealed_receipts_leaves_other_cohorts_untouched():
    cohorts = repair_releases.sources()
    bound = repair_releases.bind_sealed_receipts(cohorts)
    assert len(bound) == len(cohorts)
    for original, updated in zip(cohorts, bound, strict=True):
        if original.info.id == repair_releases.SWE_REBENCH_SEALED_MANIFEST["source_id"]:
            assert updated.info.actor_census_input is not None
            assert updated.info.lexical_contamination is not None
        else:
            assert updated.info == original.info
