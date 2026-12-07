# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The receipt-binding admission's deterministic pieces (coordinator ruling
2026-11-29): the reviewed carry-forward config binds the cohort's six sealed
receipts by uri + sha256 per stage, the receipts verify hash-fail-closed at
landing (and in the gated manual test), and the @sealed cohort's declaration
binding carries the original population's dedup and the oversight evidence —
the admission's served declaration comes from the oracle-admitted release
receipt's own bind. The s3 fetches run at landing time by design (never at
catalog load, so plain catalog loads and CI need no S3 access)."""


import pytest

from experiments.post_training.task_curation.datasets import repair_releases
from experiments.post_training.task_curation.oracle_admitted_release import bind_oracle_admitted_release
from experiments.post_training.task_curation.sources import oracle_admitted_release_receipts

SEALED_ID = "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124"


def test_binding_config_cites_six_receipts_with_hashes():
    """The reviewed carry-forward config binds the six sealed receipts by stage:
    the census and grading censuses (census), the lexical measurement (lexical),
    the wave seal and typed exclusions (backend-oracle), the sample seal
    (sample-qc)."""
    pins = repair_releases.sealed_receipt_pins()
    assert len(pins) == 6
    for name, pin in pins.items():
        assert pin["uri"].startswith("s3://"), name
        assert len(pin["sha256"]) == 64, name
    carry = repair_releases.sealed_receipt_config().carry_forward.receipts
    assert sorted(stage.value for stage in carry) == ["backend-oracle", "census", "lexical", "sample-qc"]


def test_binding_config_pins_the_sealed_cohort_identity():
    """The config carries the cohort's identity: the sealed source at its
    original release pin (the oracle-admitted release receipt's bind requires
    the original's dedup, so the config's upstream stays the 20261124 release)."""
    config = repair_releases.sealed_receipt_config()
    assert config.source_id == SEALED_ID
    assert config.upstream.repository == "open-athena/swe-rebench-v2-1-repaired-release-20261124-v1"
    assert config.upstream.revision == "937f71c7e245d8f80223c23f40b16a47423a656c"
    assert config.mode.value == "repair"


def test_binding_config_declares_the_sealed_license_lineage():
    """The reviewed config's typed license lineage: the cohort's license receipt is
    the tracked parent's reviewed receipt re-keyed to the sealed identity, consumed
    by the maintained license gate."""
    config = repair_releases.sealed_receipt_config()
    assert config.license_lineage is not None
    assert config.license_lineage.parent_source_id == "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@repaired-20261119"
    assert repair_releases.license_lineage() == (
        (SEALED_ID, "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@repaired-20261119"),
    )


def test_pymethods_binding_config_binds_the_pinned_release():
    """The pymethods cohort's reviewed config: the pinned release revision and the
    license lineage to the ORIGINAL parent (the cohort is the oracle-filtered
    sub-population; v2's byte-identical re-census stays notes-only)."""
    config = repair_releases.sealed_receipt_config(repair_releases.PYMETHODS_SEALED_BINDING_CONFIG)
    assert config.source_id == "TaskTrove:DCAgent__exp_rpt_pymethods2test-large-v2@repaired-20261118"
    # the config's upstream = the dedup receipt's recorded provenance (the
    # TaskTrove tree the original conversion drew from) — the binding requires
    # the configured dataset to match it exactly
    assert config.upstream.repository == "open-thoughts/TaskTrove"
    assert config.upstream.revision == "02923004846e4e73862c20962f823a6d05100e7a"
    assert config.license_lineage.parent_source_id == "TaskTrove:DCAgent__exp_rpt_pymethods2test-large-v2"
    pins = repair_releases.sealed_receipt_pins(repair_releases.PYMETHODS_SEALED_BINDING_CONFIG)
    assert sorted(pins) == ["backend-oracle:0", "census:0"]
    assert "pymethods-seal-census-v1" in pins["census:0"]["uri"]
    assert "oracle-filter-v1" in pins["backend-oracle:0"]["uri"]


def test_pymethods_verify_cohort_receipts_fails_closed_on_a_hash_mismatch():
    # the fetchable s3 census pin carries the fake sha: the HF-resolve merged
    # receipt is gated (a 401 without the hub credential), so the mismatch
    # probe uses the census pin the way the swe-rebench test does
    pins = repair_releases.sealed_receipt_pins(repair_releases.PYMETHODS_SEALED_BINDING_CONFIG)
    receipts = {"census:0": {"uri": pins["census:0"]["uri"], "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="hash mismatch"):
        repair_releases.verify_cohort_receipts(receipts)


@pytest.mark.manual
def test_pymethods_verify_cohort_receipts_passes_on_the_bound_hashes():
    """The gated live verification: the pymethods census and merged receipt fetch
    and hash-match. Run by hand on demand (never by CI)."""
    repair_releases.verify_cohort_receipts(
        repair_releases.sealed_receipt_pins(repair_releases.PYMETHODS_SEALED_BINDING_CONFIG)
    )


def test_verify_cohort_receipts_fails_closed_on_a_hash_mismatch():
    pins = repair_releases.sealed_receipt_pins()
    receipts = {
        "census:0": dict(pins["census:0"]),
        "lexical:0": {"uri": pins["lexical:0"]["uri"], "sha256": "0" * 64},
    }
    with pytest.raises(ValueError, match="hash mismatch"):
        repair_releases.verify_cohort_receipts(receipts)


@pytest.mark.manual
def test_verify_cohort_receipts_passes_on_the_bound_hashes():
    """The gated live verification: the config's six s3 receipts fetch and
    hash-match.

    Run by hand on demand (never by CI): the landing-time check's own probe.
    """
    repair_releases.verify_cohort_receipts()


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
    # the oversight's receipt is one of the config's bound receipts
    pins = repair_releases.sealed_receipt_pins()
    assert any(pin["uri"] == oversight.receipt_uri for pin in pins.values())


def test_receipt_bind_serves_available_at_the_admitted_pin():
    """The receipt-binding admission's end state: the oracle-admitted release
    receipt's own bind drives the source's population to the admitted release,
    where it serves Available with zero claims."""
    source = next(s for s in repair_releases.bind_sealed_receipts(repair_releases.sources()) if s.info.id == SEALED_ID)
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
        if original.info.id == SEALED_ID:
            assert updated.info.within_source_dedup is not None
            assert updated.info.oversight is not None
            assert updated.info.oversight.level.value == "quick"
        else:
            assert updated.info == original.info
