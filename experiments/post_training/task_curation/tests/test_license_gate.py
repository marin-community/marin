# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from click.testing import CliRunner
from finestore.rl.curation import OversightEvidence, OversightLevel, SourceUse
from finestore.rl.licenses import (
    LICENSE_RESOLVER_VERSION,
    LicenseCheckRule,
    LicenseCheckVerdict,
    LicenseClass,
    LicenseDecision,
    LicenseDecisionKind,
    LicenseEvidence,
    LicenseReceipt,
    LicenseSourcePin,
    check_license,
    require_license,
)
from finestore.rl.status_taxonomy import PendingStage, SourceStatus
from taskcompendium.pipeline.source_processing import SourceProcessingMode

from experiments.post_training.task_curation import driver
from experiments.post_training.task_curation.campaign import CampaignRuntime
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.license_binding import (
    BANNED_SOURCES_ISSUE,
    LICENSE_RECEIPT_INDEX,
    append_license_receipt,
    append_variant_license_receipt,
    bind_license_lineage,
    bind_license_receipt,
    read_license_receipts,
)
from experiments.post_training.task_curation.license_resolution import license_evidence
from experiments.post_training.task_curation.pipeline import process_rows
from experiments.post_training.task_curation.receipt_shards import receipts_from_documents
from experiments.post_training.task_curation.release_stages.lifecycle_inventory import lifecycle_row
from experiments.post_training.task_curation.source import SourceOrigin
from experiments.post_training.task_curation.source_owners import PENDING_ADMISSION_OWNER, SOURCE_OWNERS
from experiments.post_training.task_curation.tests.admission_fixtures import with_admission_census
from experiments.post_training.task_curation.tests.license_fixtures import fixture_license, with_license
from experiments.post_training.task_curation.tests.numbers_pipeline import NUMBERS_DATASET, number_source
from infra.marina.apps.rl_data_catalog.server import license_registry, licensing
from infra.marina.apps.rl_data_catalog.server.admission import (
    require_catalog_declaration,
    require_declaration_admission,
    require_lifecycle_declaration,
)
from infra.marina.apps.rl_data_catalog.server.content_access import lifecycle_content_is_withheld
from infra.marina.apps.rl_data_catalog.server.filtration import filtration
from infra.marina.apps.rl_data_catalog.server.source_identity import canonical_source_id
from infra.marina.apps.rl_data_catalog.tests.filtration_fixtures import count_evidence


@pytest.mark.parametrize(
    "license_id,classification,allowed",
    [
        ("MIT", LicenseClass.PERMISSIVE, True),
        ("Apache-2.0", LicenseClass.PERMISSIVE, True),
        ("CC-BY-SA-4.0", LicenseClass.PERMISSIVE, True),
        ("CC0-1.0", LicenseClass.PERMISSIVE, True),
        ("openmdw-1.1", LicenseClass.PERMISSIVE, True),
        ("CC-BY-NC-4.0", LicenseClass.RESTRICTED, False),
        ("CC-BY-ND-4.0", LicenseClass.RESTRICTED, False),
        ("unknown", LicenseClass.UNKNOWN, False),
        (None, LicenseClass.MISSING, False),
    ],
)
def test_license_evidence_controls_permission(license_id, classification, allowed):
    document = f"---\nlicense: {license_id}\n---\n".encode() if license_id else b"# Dataset without declared terms\n"
    receipt = fixture_license("Marin:fixture", "fixture/data", "a" * 40).model_copy(
        update={"evidence": [license_evidence("https://example.test/README.md", document, "dataset_card")]}
    )
    receipt = LicenseReceipt.model_validate_json(receipt.model_dump_json())
    assert receipt.classification is classification
    if allowed:
        require_license(receipt, "Marin:fixture", "train", ban=None)
        assert receipt.evidence[0].sha256
    else:
        with pytest.raises(ValueError, match="blocks ingest and admission"):
            require_license(receipt, "Marin:fixture", "train", ban=None)


def _kimina_prover_promptset_receipt() -> LicenseReceipt:
    """The real Kimina-Prover-Promptset receipt shape (revision 3009c548d90160d0): the
    dataset card declares no licence while the README body claims Apache-2.0."""
    card = "https://huggingface.co/datasets/project-numina/Kimina-Prover-Promptset/resolve/3009c548d90160d0f5e963d72238610c6732f812/README.md"
    return LicenseReceipt(
        resolver_version=LICENSE_RESOLVER_VERSION,
        source_id="ProjectNumina:Kimina-Prover-Promptset",
        dataset_id="project-numina/Kimina-Prover-Promptset",
        revision="3009c548d90160d0f5e963d72238610c6732f812",
        resolved_at=datetime(2026, 11, 28, tzinfo=UTC).isoformat(),
        evidence=[
            LicenseEvidence(
                url=card,
                kind="dataset_card",
                sha256="e" * 64,
                license_ids=["missing"],
                quoted_lines=["L1: ---", "L2: dataset_info:", "L3:   features:"],
            ),
            LicenseEvidence(
                url=card,
                kind="readme_license",
                sha256="e" * 64,
                license_ids=["Apache-2.0"],
                quoted_lines=["L54: The dataset is available under the Apache License, Version 2.0."],
            ),
            LicenseEvidence(
                url=card,
                kind="readme_notice",
                sha256="e" * 64,
                license_ids=[],
                quoted_lines=["(no license statement in this document)"],
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def test_missing_card_licence_fails_closed_against_permissive_readme_signal():
    """Regression (coordinator ruling, the real Kimina-Prover-Promptset receipt): a dataset
    card that declares no licence must FAIL even when the README body claims a permissive
    licence — the readme signal does not rescue a missing card declaration."""
    check = check_license(_kimina_prover_promptset_receipt())
    assert check.verdict is LicenseCheckVerdict.FAIL
    assert check.rule_id is LicenseCheckRule.MISSING
    assert check.quote == "L1: ---"
    with pytest.raises(ValueError, match="blocks ingest and admission"):
        require_license(_kimina_prover_promptset_receipt(), "ProjectNumina:Kimina-Prover-Promptset", "train", ban=None)


def test_unknown_card_licence_id_fails_closed():
    """An unknown licence id (the licence table does not recognize it) fails closed."""
    receipt = fixture_license("Marin:fixture", "fixture/data", "a" * 40).model_copy(
        update={
            "evidence": [
                LicenseEvidence(
                    url="https://example.test/README.md",
                    kind="dataset_card",
                    sha256="e" * 64,
                    license_ids=["some-unheard-of-license-1.0"],
                    quoted_lines=["L1: ---", "L2: license: some-unheard-of-license-1.0"],
                )
            ]
        }
    )
    check = check_license(receipt)
    assert check.verdict is LicenseCheckVerdict.FAIL
    assert check.rule_id is LicenseCheckRule.MISSING


def test_card_body_licence_declaration_is_extracted_when_front_matter_lacks_one():
    """Regression (the allenai/IFBench_test README at ed7c12452594b7028b15807b86d3938150b663ae):
    the card's YAML front matter declares no licence while the body's License section
    declares ODC-BY-1.0 — the card evidence must carry the body declaration, not
    'missing', so the fail-closed gate passes the actually-declared licence."""
    document = (
        b"---\n"
        b"dataset_info:\n"
        b"  features:\n"
        b"  - name: key\n"
        b"    dtype: string\n"
        b"---\n"
        b"# IFBench\n\n"
        b"## License\n\n"
        b"This dataset is licensed under ODC-BY-1.0. It is intended for research and educational use.\n"
    )
    receipt = fixture_license("Evalchemy:ifbench", "allenai/IFBench_test", "ed" * 20).model_copy(
        update={
            "evidence": [
                license_evidence(
                    "https://huggingface.co/datasets/allenai/IFBench_test/README.md", document, "dataset_card"
                )
            ]
        }
    )
    assert receipt.evidence[0].license_ids == ["odc-by"]
    assert any("ODC-BY-1.0" in line for line in receipt.evidence[0].quoted_lines)
    check = check_license(receipt)
    assert check.verdict is LicenseCheckVerdict.PASS
    assert check.rule_id is LicenseCheckRule.PERMISSIVE
    require_license(receipt, "Evalchemy:ifbench", "train", ban=None)


def test_card_with_neither_front_matter_nor_body_licence_still_fails_closed():
    """The body fallback does not loosen the gate: a card with no declaration anywhere
    still fails F2."""
    document = b"---\ndataset_info:\n  features:\n  - name: key\n    dtype: string\n---\n# A dataset\n"
    receipt = fixture_license("Marin:fixture", "fixture/data", "a" * 40).model_copy(
        update={"evidence": [license_evidence("https://example.test/README.md", document, "dataset_card")]}
    )
    assert receipt.evidence[0].license_ids == ["missing"]
    check = check_license(receipt)
    assert check.verdict is LicenseCheckVerdict.FAIL
    assert check.rule_id is LicenseCheckRule.MISSING


def test_restrictive_file_overrides_permissive_card_and_affirmative_terms_do_not_restrict():
    card = license_evidence("https://example.test/card", b"---\nlicense: mit\n---\n", "dataset_card")
    terms = license_evidence(
        "https://example.test/LICENSE", b"Research-only. Redistribution prohibited.", "license_file"
    )
    receipt = fixture_license("Marin:fixture", "fixture/data", "a" * 40).model_copy(update={"evidence": [card, terms]})
    assert receipt.classification is LicenseClass.RESTRICTED
    permitted = license_evidence(
        "https://example.test/card",
        b"---\nlicense: cc-by-4.0\n---\nThis dataset is ready for commercial or non-commercial uses.",
        "dataset_card",
    )
    assert receipt.model_copy(update={"evidence": [permitted]}).classification is LicenseClass.PERMISSIVE


def test_scoped_exception_is_preserved_and_cannot_override_a_ban():
    receipt = fixture_license("Marin:fixture", "fixture/data", "a" * 40).model_copy(
        update={"evidence": [license_evidence("https://example.test/card", b"# No license declared", "dataset_card")]}
    )
    approval = LicenseDecision(
        kind=LicenseDecisionKind.EXCEPTION,
        approved=True,
        who="coordinator",
        when=datetime.now(UTC).isoformat(),
        source_id=receipt.source_id,
        dataset_id=receipt.dataset_id,
        revision=receipt.revision,
        scope=["train"],
        rationale="Explicit permission from the rights holder at this pin",
        evidence_urls=["https://example.test/permission"],
        issue_url=BANNED_SOURCES_ISSUE,
    )
    receipt = LicenseReceipt.model_validate_json(receipt.model_copy(update={"decisions": [approval]}).model_dump_json())
    with pytest.raises(ValueError, match="blocks ingest"):
        require_license(receipt, receipt.source_id, "train", ban=None)
    assert receipt.decisions[0].issue_url == BANNED_SOURCES_ISSUE
    with pytest.raises(ValueError, match="blocks ingest"):
        require_license(receipt, receipt.source_id, "eval", ban=None)
    with pytest.raises(ValueError, match="belongs to another source"):
        require_license(receipt.model_copy(update={"source_id": "Other:source"}), receipt.source_id, "train", ban=None)
    # Informational provenance flags alone do not override a dataset-level grant or scoped user decision.
    for flag in ("bundled_third_party", "model_generated_outputs"):
        with pytest.raises(ValueError, match="blocks ingest"):
            require_license(receipt.model_copy(update={flag: True}), receipt.source_id, "train", ban=None)
    ban = approval.model_copy(update={"kind": LicenseDecisionKind.BAN, "approved": False})
    with pytest.raises(ValueError, match="bans this source"):
        require_license(receipt.model_copy(update={"decisions": [approval, ban]}), receipt.source_id, "train", ban=None)


def test_hardmath_exception_admits_exactly_this_source_and_scope(monkeypatch):
    """The pafitis:hardmath ban exception admits only the verified lineage pin at train use."""
    source_id = "pafitis:hardmath"
    dataset = "pafitis/HARDMath_processed_training"
    revision = "937e9f10356e31e854f6efb9a2507f1e200c8b25"
    monkeypatch.setattr(licensing, "LICENSE_BANS", license_registry.LICENSE_BANS)
    licensing.license_bans.cache_clear()
    try:
        registry = json.loads(license_registry.LICENSE_BANS)
        exceptions = [ban for ban in registry["bans"] if ban.get("exception")]
        # The 2026-11-26 option-(a) ruling adds the pafitis:hardmath@rhs variant row; this row
        # stays the base identity's exception. Ruling 48 (2026-11-27) adds the TaskTrove
        # OpenSWE keep-only exception; the openswe_other later wave (2026-11-29) adds the
        # sibling source file's exception, so the recorded census is four. The 2026-12-02
        # user ruling lifts AllenAI:rlvr_math through the combined-release exception: five.
        assert len(exceptions) == 5
        exception = next(ban["exception"] for ban in exceptions if ban["source_id"] == source_id)
        assert exception["upstream_revision"] == revision
        assert exception["use"] == "train"
        assert exception["receipt_sha256"] == ("fe67508421dd34ee42d5dbb92926320697d211a173981fa98c331c043565b2ef")
        receipt = fixture_license(source_id, dataset, revision)
        assert licensing.source_license_ban(source_id, dataset, receipt, "train") is None
        licensing.require_unbanned(source_id, dataset, receipt, "train")
        ban = licensing.source_license_ban(source_id, dataset, receipt, "eval")
        assert ban is not None
        with pytest.raises(ValueError, match="License banned: pafitis:hardmath"):
            licensing.require_unbanned(source_id, dataset, receipt, "eval")
        assert (
            licensing.source_license_ban(source_id, dataset, fixture_license(source_id, dataset, "b" * 40), "train")
            is not None
        )
        assert licensing.source_license_ban(source_id, dataset, None, "train") is not None
        other = "FWeindel:validated-tasks/tmax11-v1.1"
        assert licensing.source_license_ban(other, "TMaxxx/tmax-13k-v1.1", None, "train") is not None
        release = "open-athena/pafitis-hardmath-processed-training-repaired-20261126-v1"
        release_receipt = fixture_license(source_id, release, "c" * 40)
        lineage_pin = LicenseSourcePin(
            dataset_id=dataset,
            revision=revision,
            url=f"https://huggingface.co/datasets/{dataset}",
            declaration=release_receipt.evidence[0],
        )
        resolved = release_receipt.model_copy(update={"resolved_source": lineage_pin})
        assert licensing.source_license_ban(source_id, release, resolved, "train") is None
        wrong_pin = lineage_pin.model_copy(update={"revision": "b" * 40})
        assert (
            licensing.source_license_ban(
                source_id, release, resolved.model_copy(update={"resolved_source": wrong_pin}), "train"
            )
            is not None
        )
        wrapped = release_receipt.model_copy(update={"wrapper_chain": [lineage_pin]})
        assert licensing.source_license_ban(source_id, release, wrapped, "train") is None
    finally:
        licensing.license_bans.cache_clear()


def test_hardmath_rhs_variant_exception_admits_the_declared_pin_and_scopes_exactly(monkeypatch):
    """The pafitis:hardmath@rhs exception admits only the declared upstream pin at train use.

    The coordinator's 2026-11-26 option-(a) ruling: a registry exception row for the variant
    identity, same verified lineage and train scope as the base exception, with the validated
    republish release @ b87667c4 (content bytes identical to the declared pin) as evidence. The
    variant's receipt family binds the declared pin — the same pairing the within-source dedup
    census carries. An unrelated variant of the same source still fails closed through the base
    ban's upstream fallback.
    """
    variant_id = "pafitis:hardmath@rhs"
    unrelated_variant = "pafitis:hardmath@other"
    upstream = "pafitis/HARDMath_processed_training"
    upstream_revision = "937e9f10356e31e854f6efb9a2507f1e200c8b25"
    monkeypatch.setattr(licensing, "LICENSE_BANS", license_registry.LICENSE_BANS)
    licensing.license_bans.cache_clear()
    try:
        registry = json.loads(license_registry.LICENSE_BANS)
        exceptions = [ban for ban in registry["bans"] if ban.get("exception")]
        # Ruling 48 (2026-11-27) adds the TaskTrove OpenSWE keep-only exception; the
        # openswe_other later wave (2026-11-29) adds the sibling source file's
        # exception, so the recorded census is four.
        # The 2026-12-02 user ruling lifts AllenAI:rlvr_math's ban: five recorded exceptions.
        assert len(exceptions) == 5
        variant_row = next(ban for ban in exceptions if ban["source_id"] == variant_id)
        assert variant_row["upstream_id"] == upstream
        assert variant_row["exception"]["use"] == "train"
        assert variant_row["exception"]["upstream_revision"] == upstream_revision
        assert variant_row["exception"]["receipt_sha256"] == (
            "eb4f7527271cd23953b93e0b3c8466e91ebf4f1853f098135e1849e6e0942800"
        )
        receipt = fixture_license(variant_id, upstream, upstream_revision)
        assert licensing.source_license_ban(variant_id, upstream, receipt, "train") is None
        licensing.require_unbanned(variant_id, upstream, receipt, "train")
        assert licensing.source_license_ban(variant_id, upstream, receipt, "eval") is not None
        with pytest.raises(ValueError, match="License banned: pafitis:hardmath@rhs"):
            licensing.require_unbanned(variant_id, upstream, receipt, "eval")
        wrong_pin = fixture_license(variant_id, upstream, "b" * 40)
        assert licensing.source_license_ban(variant_id, upstream, wrong_pin, "train") is not None
        assert licensing.source_license_ban(variant_id, upstream, None, "train") is not None
        # An unrelated variant of the same source stays banned: the base row's upstream fallback
        # consults no exception, so only the exact variant identity admits.
        other = fixture_license(unrelated_variant, upstream, upstream_revision)
        assert licensing.source_license_ban(unrelated_variant, upstream, other, "train") is not None
    finally:
        licensing.license_bans.cache_clear()


def test_rlvr_math_lift_admits_the_declared_pin_and_scopes_exactly(monkeypatch):
    """The AllenAI:rlvr_math lift admits only the pinned data pin at train use.

    The 2026-12-02 user ruling (#11497): the missing-licence ban lifts through the
    registry exception scoped to the source's own data pin (allenai/RLVR-MATH @
    bd2a93551b) at train use, with the licence evidence bound from the upstream
    combined release allenai/RLVR-GSM-MATH-IF-Mixed-Constraints @ 7dbd180f54
    (ODC-BY-1.0 for the collection; every pinned RLVR-MATH row is contained in
    that release). Any other pin, use, or source still fails closed through the
    base ban.
    """
    source_id = "AllenAI:rlvr_math"
    dataset = "allenai/RLVR-MATH"
    revision = "bd2a93551b503a395fadd1a740d957559cfe6f3c"
    combined = "allenai/RLVR-GSM-MATH-IF-Mixed-Constraints"
    combined_revision = "7dbd180f5440c0b90f2944e6efea934b85437a95"
    monkeypatch.setattr(licensing, "LICENSE_BANS", license_registry.LICENSE_BANS)
    licensing.license_bans.cache_clear()
    try:
        registry = json.loads(license_registry.LICENSE_BANS)
        row = next(ban for ban in registry["bans"] if ban["source_id"] == source_id)
        exception = row["exception"]
        assert exception["upstream_revision"] == revision
        assert exception["use"] == "train"
        assert exception["receipt_sha256"] == ("b1ba6fe35273345a471ced66ac22abfc148e665ebb48599e160292ce53842710")
        receipt = fixture_license(source_id, dataset, revision)
        assert licensing.source_license_ban(source_id, dataset, receipt, "train") is None
        licensing.require_unbanned(source_id, dataset, receipt, "train")
        # Any other use stays banned: the lift is train-scoped like its ruling.
        ban = licensing.source_license_ban(source_id, dataset, receipt, "eval")
        assert ban is not None
        with pytest.raises(ValueError, match="License banned: AllenAI:rlvr_math"):
            licensing.require_unbanned(source_id, dataset, receipt, "eval")
        # A wrong data pin stays banned even at train use.
        wrong_pin = fixture_license(source_id, dataset, "b" * 40)
        assert licensing.source_license_ban(source_id, dataset, wrong_pin, "train") is not None
        assert licensing.source_license_ban(source_id, dataset, None, "train") is not None
        # Another source naming the same upstream stays banned: the exception is
        # source-scoped, not upstream-wide.
        other_id = "AllenAI:some-other-rlvr-variant"
        other = fixture_license(other_id, dataset, revision)
        assert licensing.source_license_ban(other_id, dataset, other, "train") is not None
        # The receipt the lift binds resolves its licence through the combined
        # release's pinned primary evidence; its own dataset pin is the data pin.
        lineage_pin = LicenseSourcePin(
            dataset_id=combined,
            revision=combined_revision,
            url=f"https://huggingface.co/datasets/{combined}/tree/{combined_revision}",
            declaration=receipt.evidence[0],
        )
        resolved = receipt.model_copy(update={"resolved_source": lineage_pin})
        assert licensing.source_license_ban(source_id, dataset, resolved, "train") is None
        # The exception is keyed on the data pin: a receipt pinned elsewhere that
        # only claims the combined lineage still fails closed.
        wrong_data_pin = fixture_license(source_id, dataset, "c" * 40)
        wanderer = wrong_data_pin.model_copy(update={"resolved_source": lineage_pin})
        assert licensing.source_license_ban(source_id, dataset, wanderer, "train") is not None
    finally:
        licensing.license_bans.cache_clear()


def test_source_rename_carries_its_license_receipt(tmp_path):
    """A rename rebinds the reviewed receipt to the canonical identity.

    The registry accepts only canonical receipt identities at its write boundary,
    the catalog layer binds by the canonical id, and the re-keyed receipt keeps
    the same evidence bytes: a rename never needs a new license judgment.
    """
    historical_id = "MarinSkyRL:nemotron_if"
    canonical_id = canonical_source_id(historical_id)
    assert canonical_id == "Nemotron:nemotron_if"

    receipt = fixture_license(historical_id, NUMBERS_DATASET.name, NUMBERS_DATASET.revision)
    # The registry write boundary refuses a receipt whose identity is not canonical,
    # so a registry row can never keep a pre-rename id.
    with pytest.raises(ValueError, match="License registry key differs from the receipt source identity"):
        append_license_receipt(LICENSE_RECEIPT_INDEX, receipt, message="test: refuse the pre-rename identity")

    # The maintained rebind re-points only the receipt identity; decisions follow it.
    renamed = LicenseReceipt.model_validate_json(
        receipt.model_copy(
            update={
                "source_id": canonical_id,
                "decisions": [
                    decision.model_copy(update={"source_id": canonical_source_id(decision.source_id)})
                    for decision in receipt.decisions
                ],
            }
        ).model_dump_json()
    )
    assert renamed.evidence == receipt.evidence

    input_path = tmp_path / "input.txt"
    input_path.write_text("1\n2\n")
    source = number_source(input_path)
    source = replace(
        source,
        info=replace(
            source.info,
            id=canonical_id,
            origin=SourceOrigin("Nemotron"),
            upstream_dataset="nemotron_if",
            upstream_name="nemotron_if",
            title=None,
        ),
    )
    # A registry row still keyed by the pre-rename id no longer binds the renamed
    # identity, and the gate fails closed on the missing evidence.
    stale_registry = {historical_id: receipt}
    assert bind_license_receipt(source, stale_registry.get(source.info.id)).info.license_receipt is None
    with pytest.raises(ValueError, match="License evidence is missing"):
        bind_license_receipt(source, stale_registry.get(source.info.id)).require_license()
    # The re-keyed canonical row binds the same evidence; the rename carries its license.
    bound = bind_license_receipt(source, {canonical_id: renamed}.get(source.info.id))
    assert bound.info.license_receipt is not None
    assert bound.info.license_receipt.evidence == receipt.evidence
    bound.require_license()


def test_license_lineage_rekeys_the_parent_receipt():
    """The typed license lineage: the parent's reviewed receipt re-keyed to the
    declared identity — every other field identical, the license unchanged."""
    parent = fixture_license("TaskTrove:parent@repaired-20261119", "parent/dataset", "abc123")
    sealed_id = "TaskTrove:parent@sealed-20261124"
    receipts = bind_license_lineage({"TaskTrove:parent@repaired-20261119": parent}, sealed_id, parent.source_id)
    own = receipts[sealed_id]
    assert own.source_id == sealed_id
    assert own.dataset_id == parent.dataset_id
    assert own.revision == parent.revision
    assert own.evidence == parent.evidence
    assert own.model_dump(mode="json", exclude={"source_id"}) == parent.model_dump(mode="json", exclude={"source_id"})


def test_license_lineage_fails_closed_on_a_missing_parent_or_a_shadowed_receipt():
    parent = fixture_license("TaskTrove:parent@repaired-20261119", "parent/dataset", "abc123")
    sealed_id = "TaskTrove:parent@sealed-20261124"
    with pytest.raises(ValueError, match="parent receipt is missing"):
        bind_license_lineage({}, sealed_id, "TaskTrove:missing@x")
    with pytest.raises(ValueError, match="shadows a reviewed receipt"):
        bind_license_lineage(
            {"TaskTrove:parent@repaired-20261119": parent, sealed_id: parent}, sealed_id, parent.source_id
        )


def test_license_gate_precedes_recipe_validation_and_ingestion(tmp_path, monkeypatch):
    input_path = tmp_path / "input.txt"
    input_path.write_text("1\n2\n")
    source = number_source(input_path)
    source = replace(source, info=replace(source.info, license_receipt=None))
    # No recipe settings or CurationRecipe: stage 0 must fail before either is inspected.
    with pytest.raises(ValueError, match="License evidence is missing"):
        process_rows(source, PipelineOptions(SourceProcessingMode.FULL, CampaignRuntime()))
    monkeypatch.setattr(driver, "runnable_sources", lambda: {source.name: source})
    output = tmp_path / "output"
    result = CliRunner().invoke(
        driver.main, ["--source", source.name, "--mode", "quick", "--run", "--output-root", str(output)]
    )
    assert isinstance(result.exception, ValueError)
    assert "License evidence is missing" in str(result.exception)
    assert not output.exists()


def test_permissive_source_runs_real_ingestion_and_receipt_file_controls_access(tmp_path, monkeypatch):
    input_path = tmp_path / "input.txt"
    input_path.write_text("3\n5\n")
    source = with_license(number_source(input_path))
    reviewed = fixture_license(source.info.id, NUMBERS_DATASET.name, NUMBERS_DATASET.revision)
    registry = tmp_path / "license-receipts"
    (registry / "part-000.json").parent.mkdir(parents=True)
    (registry / "part-000.json").write_text(
        json.dumps({source.info.id: reviewed.model_dump(mode="json")}, sort_keys=True) + "\n"
    )
    source = replace(source, info=replace(source.info, license_receipt=None))
    monkeypatch.setattr(driver, "runnable_sources", lambda: {source.name: source})
    output = tmp_path / "output"
    arguments = [
        "--source",
        source.name,
        "--mode",
        "quick",
        "--run",
        "--output-root",
        str(output),
        "--license-receipts",
        str(registry),
    ]
    result = CliRunner().invoke(driver.main, arguments)
    assert result.exit_code == 0, result.output + str(result.exception)
    assert [json.loads(path.read_text()) for path in output.rglob("numbers.json")] == [[6, 10]]
    restricted = reviewed.model_copy(
        update={
            "evidence": [
                license_evidence("https://example.test/LICENSE", b"---\nlicense: cc-by-nc-4.0\n---\n", "dataset_card")
            ]
        }
    )
    (registry / "part-000.json").write_text(
        json.dumps({source.info.id: restricted.model_dump(mode="json")}, sort_keys=True) + "\n"
    )
    denied = CliRunner().invoke(driver.main, arguments)
    assert isinstance(denied.exception, ValueError)
    assert "restricted blocks ingest and admission" in str(denied.exception)


def test_new_admission_requires_permission_even_with_complete_population_evidence(tmp_path):
    source = with_admission_census(number_source(tmp_path / "input.txt"))
    declaration = source.declaration
    require_declaration_admission(declaration)
    with pytest.raises(ValueError, match="License evidence is missing"):
        require_declaration_admission(declaration.model_copy(update={"license_receipt": None}))
    assert declaration.license_receipt.revision == declaration.dataset_revision


@pytest.mark.parametrize("status", ["Excluded", "Deprecated"])
def test_catalog_retains_unavailable_metadata_without_admitting_population(tmp_path, status):
    declaration = with_admission_census(number_source(tmp_path / "input.txt")).declaration.model_copy(
        update={"status": status, "actor_census_input": None}
    )
    # Complete inventories retain unavailable metadata before population qualification exists.
    require_catalog_declaration(declaration)
    with pytest.raises(ValueError, match="Admission census belongs to another current population"):
        require_declaration_admission(declaration)
    with pytest.raises(ValueError, match="Admission census belongs to another current population"):
        require_catalog_declaration(declaration.model_copy(update={"status": "Available"}))
    with pytest.raises(ValueError, match="License evidence is missing"):
        require_catalog_declaration(declaration.model_copy(update={"license_receipt": None}))


@pytest.mark.parametrize("status", ["Excluded", "Deprecated", "Pending"])
@pytest.mark.parametrize("use", ["train", "eval"])
def test_unlicensed_lifecycle_metadata_never_becomes_payload_permission(tmp_path, monkeypatch, status, use):
    declaration = with_admission_census(number_source(tmp_path / "input.txt")).declaration.model_copy(
        update={
            "status": SourceStatus(status),
            "intended_use": SourceUse(use),
            "license_receipt": None,
            "stage": PendingStage.MEASUREMENTS_PENDING if status == "Pending" else None,
            "replacement_source_id": "Marin:replacement" if status == "Deprecated" else None,
        }
    )
    monkeypatch.setitem(SOURCE_OWNERS, declaration.id, PENDING_ADMISSION_OWNER)
    require_lifecycle_declaration(declaration)
    assert lifecycle_row(declaration.model_dump(mode="json")).content_withheld
    permitted = declaration.model_dump(mode="json")
    permitted["data_restriction"] = "open"
    permitted["license_receipt"] = fixture_license(declaration.id, "fixture/data", "a" * 40).model_dump(mode="json")
    assert not lifecycle_content_is_withheld(permitted)
    with pytest.raises(ValueError, match="License evidence is missing"):
        require_lifecycle_declaration(declaration.model_copy(update={"status": "Available"}))
    with pytest.raises(ValueError, match="License evidence is missing"):
        require_declaration_admission(declaration)

    unknown = fixture_license(declaration.id, "fixture/data", "a" * 40).model_copy(
        update={
            "evidence": [license_evidence("https://example.test/README.md", b"# No licence stated\n", "dataset_card")]
        }
    )
    declaration = declaration.model_copy(update={"license_receipt": unknown})
    require_lifecycle_declaration(declaration)
    assert lifecycle_row(declaration.model_dump(mode="json")).content_withheld
    with pytest.raises(ValueError, match="blocks ingest and admission"):
        require_lifecycle_declaration(declaration.model_copy(update={"status": "Available"}))
    foreign = unknown.model_copy(update={"source_id": "Marin:another-source"})
    with pytest.raises(ValueError, match="belongs to another source"):
        require_lifecycle_declaration(declaration.model_copy(update={"license_receipt": foreign}))


def test_user_ban_blocks_ingestion_and_counts_but_preserves_archived_evidence(tmp_path, monkeypatch):

    source = with_admission_census(number_source(tmp_path / "input.txt"))
    # the archived state is an ADMITTED source: QUICK oversight evidence clears
    # the oversight-missing claim, so the pre-ban population admits
    source = replace(
        source,
        info=replace(
            source.info,
            oversight=OversightEvidence(
                level=OversightLevel.QUICK, campaign="fixture", verification="Fixture conversion executed."
            ),
        ),
    )
    archived = source.declaration.model_dump(mode="json")
    before_bytes = json.dumps(archived, sort_keys=True)
    counts = count_evidence(source.declaration, 0, 0)
    assert filtration(archived, counts)["admitted_count"] == 1
    ban = {
        "source_id": source.info.id,
        "upstream_id": NUMBERS_DATASET.name,
        "upstream_revision": "a" * 40,
        "classification": "unknown",
        "license_ids": ["unknown"],
        "reason": "Upstream task-data permission has not been established.",
        "evidence_urls": ["https://example.test/terms"],
        "decided_at": "2026-11-15T17:00:00+00:00",
        "decision_by": "user via coordinator",
        "issue_url": BANNED_SOURCES_ISSUE,
    }
    monkeypatch.setattr(licensing, "LICENSE_BANS", json.dumps({"version": "fixture-2", "bans": [ban]}))
    licensing.license_bans.cache_clear()
    try:
        with pytest.raises(ValueError, match="License banned"):
            source.require_license()
        renamed = replace(
            source,
            info=replace(
                source.info,
                id="Marin:renamed",
                upstream_dataset="renamed",
                upstream_name="renamed",
                title=None,
                license_receipt=fixture_license("Marin:renamed", NUMBERS_DATASET.name, NUMBERS_DATASET.revision),
            ),
        )
        with pytest.raises(ValueError, match="License banned"):
            renamed.require_license()
        with pytest.raises(ValueError, match="License banned"):
            require_declaration_admission(source.declaration)
        excluded = source.declaration
        require_catalog_declaration(excluded)
        projected = licensing.license_projection(archived)
        assert projected["status"] == archived["status"]
        lifecycle = licensing.license_lifecycle(archived)
        assert lifecycle["status"] == excluded.status == "Excluded"
        assert any(claim["reason"] == "license-ban" for claim in lifecycle["exclusion_claims"])
        assert projected["license_ban"]["issue_url"] == BANNED_SOURCES_ISSUE
        assert filtration(archived, counts)["admitted_count"] == 0
        assert json.dumps(archived, sort_keys=True) == before_bytes
        assert archived["task_count"] == excluded.task_count == 1
    finally:
        licensing.license_bans.cache_clear()


def test_index_publish_refuses_duplicate_source_identities_across_shard_revisions():
    """Two referenced shard revisions carrying the same source identity refuse at publish.

    The 2026-11-29 crossed license-receipts index referenced two revisions of one
    shard path, each with an Evalchemy:ifbench receipt; the publish-time validation
    must refuse that state so a correcting update lands before any append.
    """
    license_receipt = LicenseReceipt(
        source_id="Evalchemy:ifbench",
        dataset_id="Evalchemy/ifbench",
        revision="a" * 40,
        resolved_at="2026-11-15T20:37:33+00:00",
        resolver_version="atlas-license-v2",
        evidence=[],
        bundled_third_party=False,
        model_generated_outputs=False,
    )
    refreshed = license_receipt.model_copy(update={"resolved_at": "2026-11-28T08:01:52+00:00"})
    documents = {
        "pending_cleanup_union_20261127_v1/part-000.json": {
            "Evalchemy:ifbench": license_receipt.model_dump(mode="json")
        },
        "licence_resolution_repair_20261128_v1/part-000.json": {"Evalchemy:ifbench": refreshed.model_dump(mode="json")},
    }
    with pytest.raises(ValueError, match="Duplicate or mismatched license receipt source identity"):
        receipts_from_documents(documents, LicenseReceipt, "license receipt")


def _receipt_index(tmp_path, receipts: dict) -> Path:
    index = {"repo": "open-athena/marin-license-receipts", "revision": "1" * 40, "references": []}
    documents = {}
    for name, document in receipts.items():
        payload = json.dumps(document, indent=2, sort_keys=True) + "\n"
        documents[name] = payload
        index["references"].append(
            {
                "repo": "open-athena/marin-license-receipts",
                "revision": "1" * 40,
                "path": name,
                "sha256": hashlib.sha256(payload.encode()).hexdigest(),
            }
        )
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for name, payload in documents.items():
        target = dataset / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload)
    index_path = tmp_path / "index.json"
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    return index_path


def _ifbench_receipt(resolved_at: str) -> LicenseReceipt:
    return LicenseReceipt(
        source_id="Evalchemy:ifbench",
        dataset_id="Evalchemy/ifbench",
        revision="a" * 40,
        resolved_at=resolved_at,
        resolver_version="atlas-license-v2",
        evidence=[],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def test_variant_repin_resolves_the_newest_receipt_and_keeps_the_shared_shard(tmp_path, monkeypatch):
    union = {"Evalchemy:ifbench": _ifbench_receipt("2026-11-15T20:37:33+00:00").model_dump(mode="json")}
    index_path = _receipt_index(tmp_path, {"pending_cleanup_union_20261127_v1/part-000.json": union})
    before = (index_path.parent / "dataset" / "pending_cleanup_union_20261127_v1" / "part-000.json").read_bytes()

    def fake_commit(index, documents, *, message):
        index = json.loads(Path(index).read_text())
        for name, payload in documents.items():
            target = index_path.parent / "dataset" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(payload.decode())
            index["references"].append(
                {
                    "repo": "open-athena/marin-license-receipts",
                    "revision": "1" * 40,
                    "path": name,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
        index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
        return "2" * 40

    monkeypatch.setattr(
        "experiments.post_training.task_curation.license_binding.commit_reference_documents", fake_commit
    )

    def local_documents(index_path_arg):
        index = json.loads(Path(index_path_arg).read_text())
        loaded = {}
        for ref in index["references"]:
            target = index_path.parent / "dataset" / ref["path"]
            loaded[ref["path"]] = json.loads(target.read_text())
        print("LOCAL DOCS:", {k: type(v).__name__ for k, v in loaded.items()})
        return loaded

    monkeypatch.setattr("experiments.post_training.task_curation.license_binding.load_referenced_json", local_documents)
    commit = append_variant_license_receipt(index_path, _ifbench_receipt("2026-11-29T00:00:00+00:00"), message="re-pin")
    assert commit == "2" * 40
    # the newest-reference reader resolves the re-pinned receipt
    receipts = read_license_receipts(index_path)
    assert receipts["Evalchemy:ifbench"].resolved_at == "2026-11-29T00:00:00+00:00"
    # the shared union shard keeps its exact bytes
    after = (index_path.parent / "dataset" / "pending_cleanup_union_20261127_v1" / "part-000.json").read_bytes()
    assert after == before
    # the variant reference sits last in the index order
    index = json.loads(index_path.read_text())
    assert index["references"][-1]["path"].startswith("rebind/")
    # an identical re-append is refused
    with pytest.raises(ValueError, match="already referenced"):
        append_variant_license_receipt(index_path, _ifbench_receipt("2026-11-29T00:00:00+00:00"), message="re-pin")


def test_ordinary_append_after_a_variant_repin_lands_a_new_source(tmp_path, monkeypatch):
    union = {
        "Evalchemy:ifbench": _ifbench_receipt("2026-11-15T20:37:33+00:00").model_dump(mode="json"),
        "Evalchemy:other": (
            _ifbench_receipt("2026-11-15T20:37:33+00:00")
            .model_copy(update={"source_id": "Evalchemy:other", "dataset_id": "Evalchemy/other"})
            .model_dump(mode="json")
        ),
    }
    index_path = _receipt_index(tmp_path, {"pending_cleanup_union_20261127_v1/part-000.json": union})
    shared_before = (index_path.parent / "dataset" / "pending_cleanup_union_20261127_v1" / "part-000.json").read_bytes()

    def fake_commit(index, documents, *, message):
        index_doc = json.loads(Path(index).read_text())
        for name, payload in documents.items():
            target = index_path.parent / "dataset" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(payload.decode())
            index_doc["references"].append(
                {
                    "repo": "open-athena/marin-license-receipts",
                    "revision": "1" * 40,
                    "path": name,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
        index_path.write_text(json.dumps(index_doc, indent=2, sort_keys=True) + "\n")
        return "2" * 40

    def local_documents(index_path_arg):
        index = json.loads(Path(index_path_arg).read_text())
        return {
            ref["path"]: json.loads((index_path.parent / "dataset" / ref["path"]).read_text())
            for ref in index["references"]
        }

    monkeypatch.setattr(
        "experiments.post_training.task_curation.license_binding.commit_reference_documents", fake_commit
    )
    monkeypatch.setattr("experiments.post_training.task_curation.license_binding.load_referenced_json", local_documents)

    # the variant re-pin of a source whose earlier receipt lives in the shared shard
    append_variant_license_receipt(index_path, _ifbench_receipt("2026-11-29T00:00:00+00:00"), message="re-pin")
    variant_before = next(
        Path(index_path.parent / "dataset" / ref["path"]).read_bytes()
        for ref in json.loads(index_path.read_text())["references"]
        if ref["path"].startswith("rebind/")
    )
    # an ordinary append of a NEW unrelated source must still succeed
    new_source = _ifbench_receipt("2026-11-29T01:00:00+00:00").model_copy(
        update={"source_id": "Evalchemy:newcomer", "dataset_id": "Evalchemy/newcomer"}
    )
    commit = append_license_receipt(index_path, new_source, message="new source")
    assert commit == "2" * 40
    receipts = read_license_receipts(index_path)
    assert receipts["Evalchemy:ifbench"].resolved_at == "2026-11-29T00:00:00+00:00"
    assert receipts["Evalchemy:newcomer"].resolved_at == "2026-11-29T01:00:00+00:00"
    # the old shared and variant bytes are preserved
    shared_after = (index_path.parent / "dataset" / "pending_cleanup_union_20261127_v1" / "part-000.json").read_bytes()
    variant_after = next(
        Path(index_path.parent / "dataset" / ref["path"]).read_bytes()
        for ref in json.loads(index_path.read_text())["references"]
        if ref["path"].startswith("rebind/")
    )
    assert shared_after == shared_before and variant_after == variant_before
    # the newcomer landed in the original part family
    index = json.loads(index_path.read_text())
    newcomer_ref = next(ref for ref in index["references"] if "part-001.json" in ref["path"])
    assert newcomer_ref["path"] == "pending_cleanup_union_20261127_v1/part-001.json"
