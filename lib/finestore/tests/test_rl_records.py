# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior contracts for the typed Atlas license, status and catalog records."""

import json

import pytest
from finestore.rl.curation import (
    INVENTORY,
    ITEMS,
    CurationCatalog,
    QualifiedSourceDeclaration,
    SnapshotSource,
    SourceDeclaration,
    register_catalog,
)
from finestore.rl.licenses import (
    LICENSE_RESOLVER_VERSION,
    UPSTREAM_LICENSE_FILE_KIND,
    LicenseBan,
    LicenseCheckVerdict,
    LicenseClass,
    LicenseDecision,
    LicenseDecisionKind,
    LicenseEvidence,
    LicenseReceipt,
    LicenseSourcePin,
    LicenseVerdict,
    check_license,
    license_verdict,
    require_license,
)
from finestore.store import DataStore

ISSUE_URL = "https://github.com/marin-community/marin/issues/11497"


def evidence(license_ids: tuple[str, ...], **overrides) -> LicenseEvidence:
    fields = {
        "url": "https://example.com/license",
        "kind": "dataset_card",
        "sha256": "a" * 64,
        "license_ids": list(license_ids),
        "quoted_lines": ["SPDX-License-Identifier: MIT"],
    }
    fields.update(overrides)
    return LicenseEvidence(**fields)


def upstream(license_ids: tuple[str, ...]) -> LicenseSourcePin:
    return LicenseSourcePin(
        dataset_id="sarahmart/HARDMath",
        revision="9ade062a80b7d475666b11ae13a2fb0d7b7f0341",
        url="https://github.com/sarahmart/HARDMath/tree/9ade062a80b7d475666b11ae13a2fb0d7b7f0341",
        declaration=evidence(
            license_ids,
            url="https://raw.githubusercontent.com/sarahmart/HARDMath/9ade062a80b7d475666b11ae13a2fb0d7b7f0341/LICENSE",
            kind=UPSTREAM_LICENSE_FILE_KIND,
        ),
    )


def receipt(
    evidence_items: list[LicenseEvidence],
    decisions: list[LicenseDecision] | None = None,
    lineage: LicenseSourcePin | None = None,
) -> LicenseReceipt:
    return LicenseReceipt(
        source_id="nemotron_sft_v3/math_v2/medium",
        dataset_id="math",
        revision="rev-1",
        resolved_at="2026-11-16T12:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=evidence_items,
        bundled_third_party=False,
        model_generated_outputs=False,
        decisions=decisions or [],
        lineage=lineage,
    )


def decision(kind: LicenseDecisionKind, approved: bool, *, revision: str = "rev-1") -> LicenseDecision:
    return LicenseDecision(
        kind=kind,
        approved=approved,
        who="coordinator",
        when="2026-11-16T12:00:00+00:00",
        source_id="nemotron_sft_v3/math_v2/medium",
        dataset_id="math",
        revision=revision,
        scope=["ingest"],
        rationale="recorded ruling",
        evidence_urls=["https://example.com/license"],
        issue_url=ISSUE_URL,
    )


def test_receipt_classification_derives_from_evidence():
    assert receipt([evidence(("mit",))]).classification.value == "permissive"
    restricted = receipt([evidence(("mit",), restrictive_terms=True)])
    assert restricted.classification.value == "restricted"
    assert receipt([evidence(("missing",))]).classification.value == "missing"
    unknown = receipt([evidence(("made-up-license",))])
    assert unknown.classification.value == "unknown"


def test_receipt_rejects_a_decision_for_another_revision():
    with pytest.raises(ValueError):
        receipt([evidence(("mit",))], [decision(LicenseDecisionKind.EXCEPTION, True, revision="rev-2")])


def test_check_license_applies_the_dataset_rules():
    allowed = check_license(receipt([evidence(("mit",))]))
    assert (allowed.verdict, allowed.rule_id.name) == (LicenseCheckVerdict.PASS, "PERMISSIVE")
    restricted = check_license(receipt([evidence(("mit",), restrictive_terms=True)]))
    assert (restricted.verdict, restricted.rule_id.name) == (LicenseCheckVerdict.FAIL, "RESTRICTED")
    third_party = check_license(
        receipt([evidence(("mit",)), evidence(("missing",), unidentified_third_party_terms=True)])
    )
    assert (third_party.verdict, third_party.rule_id.name) == (LicenseCheckVerdict.ESCALATE, "THIRD_PARTY")
    conflicting = check_license(receipt([evidence(("mit",)), evidence(("made-up-license",))]))
    assert (conflicting.verdict, conflicting.rule_id.name) == (LicenseCheckVerdict.ESCALATE, "CONFLICT")


def test_a_repackager_with_no_card_license_follows_a_permissive_upstream():
    repackager = receipt([evidence(("missing",), kind="readme_notice")], lineage=upstream(("mit",)))
    check = check_license(repackager)
    assert (check.verdict, check.rule_id.name) == (LicenseCheckVerdict.PASS, "LINEAGE")
    assert check.evidence_url == upstream(("mit",)).declaration.url
    assert repackager.classification is LicenseClass.PERMISSIVE
    assert repackager.lineage_receipt.upstream.revision == "9ade062a80b7d475666b11ae13a2fb0d7b7f0341"
    require_license(repackager, "nemotron_sft_v3/math_v2/medium", "math", "rev-1", "train", ban=None)


def test_a_repackager_with_no_card_license_is_banned_by_a_noncommercial_upstream():
    repackager = receipt(
        [evidence(("missing",)), evidence(("other",), kind="readme_license")], lineage=upstream(("cc-by-nc-4.0",))
    )
    check = check_license(repackager)
    assert (check.verdict, check.rule_id.name) == (LicenseCheckVerdict.FAIL, "LINEAGE_RESTRICTED")
    assert repackager.classification is LicenseClass.RESTRICTED
    with pytest.raises(ValueError, match="blocks ingest and admission"):
        require_license(repackager, "nemotron_sft_v3/math_v2/medium", "math", "rev-1", "train", ban=None)


def test_a_repackagers_own_noncommercial_license_overrides_a_permissive_upstream():
    repackager = receipt([evidence(("cc-by-nc-4.0",))], lineage=upstream(("mit",)))
    check = check_license(repackager)
    assert (check.verdict, check.rule_id.name) == (LicenseCheckVerdict.FAIL, "RESTRICTED")
    assert repackager.classification is LicenseClass.RESTRICTED


MULTI_SWE_CARD_ADDED_TERMS = (
    "The dataset is licensed under CC0, subject to any intellectual property rights in the dataset owned by Bytedance. "
    "The data is adapted from the listed open source projects; your use of that data must comply with their respective "
    "licenses."
)


def test_a_permissive_license_with_a_notice_keeps_its_permissions():
    """A card that names CC0 plus a notice obligation grants CC0."""
    notice = evidence(
        ("other",),
        named_license="cc0-with-attribution-notice",
        added_terms="CC0, with a notice to the original authors. Include the copyright notice with substantial copies.",
        quoted_lines=["L4: license: other", "L8: license_name: cc0-with-attribution-notice"],
    )
    check = check_license(receipt([notice]))
    assert (check.verdict, check.rule_id.name) == (LicenseCheckVerdict.PASS, "PERMISSIVE")
    assert receipt([notice]).classification is LicenseClass.PERMISSIVE


@pytest.mark.parametrize(
    "named_license, added_terms, quoted_lines",
    [
        (
            "cc0-with-bytedance-notice",
            MULTI_SWE_CARD_ADDED_TERMS,
            [
                "L4: license: other",
                "L8: license_name: cc0-with-bytedance-notice",
                "L48: License mirrors upstream: ByteDance licenses the dataset under CC0, subject to any "
                "intellectual property rights owned by ByteDance; the underlying repositories keep their own licenses.",
            ],
        ),
        (
            "cc0-with-noncommercial-terms",
            "CC0 for non-commercial use only.",
            ["L8: license_name: cc0-with-noncommercial-terms"],
        ),
    ],
)
def test_a_permissive_license_with_restrictive_added_terms_fails(named_license, added_terms, quoted_lines):
    """A card that names CC0 while reserving rights or a commercial use does not grant CC0."""
    pinned = evidence(("cc0-1.0",), named_license=named_license, added_terms=added_terms, quoted_lines=quoted_lines)
    check = check_license(receipt([pinned]))
    assert (check.verdict, check.rule_id.name) == (LicenseCheckVerdict.FAIL, "ADDED_TERMS")
    assert receipt([pinned]).classification is LicenseClass.RESTRICTED
    with pytest.raises(ValueError, match="blocks ingest and admission"):
        require_license(receipt([pinned]), "nemotron_sft_v3/math_v2/medium", "math", "rev-1", "train", ban=None)


def test_a_named_license_escalates_until_its_added_terms_are_quoted():
    """A name that adds terms over a listed license is not credited without those terms."""
    unnamed = evidence(
        ("other",),
        named_license="cc0-with-bytedance-notice",
        quoted_lines=["L8: license_name: cc0-with-bytedance-notice"],
    )
    check = check_license(receipt([unnamed]))
    assert (check.verdict, check.rule_id.name) == (LicenseCheckVerdict.ESCALATE, "CUSTOM")
    assert receipt([unnamed]).classification is LicenseClass.UNKNOWN


def test_a_named_permissive_variant_is_allowed_and_a_custom_license_escalates():
    """ "Modified MIT" grants MIT; an unnamed custom license never follows a permissive upstream."""
    modified_mit = evidence(
        ("custom",),
        kind="readme_license",
        named_license="Modified MIT",
        added_terms=(
            "We only ask that you use GPT-2 responsibly and clearly indicate your content was created using GPT-2."
        ),
        quoted_lines=["L145: License: [Modified MIT](https://github.com/openai/gpt-2/blob/master/LICENSE)"],
    )
    allowed = receipt([evidence(("mit",)), modified_mit], lineage=upstream(("mit",)))
    check = check_license(allowed)
    assert (check.verdict, check.rule_id.name) == (LicenseCheckVerdict.PASS, "PERMISSIVE")
    assert allowed.classification is LicenseClass.PERMISSIVE
    assert license_verdict(("modified-mit",)) is LicenseVerdict.ALLOWED

    custom = receipt([evidence(("custom",), kind="readme_license")], lineage=upstream(("mit",)))
    escalation = check_license(custom)
    assert (escalation.verdict, escalation.rule_id.name) == (LicenseCheckVerdict.ESCALATE, "CUSTOM")
    assert custom.classification is LicenseClass.UNKNOWN


def test_a_repackager_without_a_resolved_upstream_escalates_instead_of_banning():
    no_card_license = check_license(receipt([evidence(("missing",))]))
    unresolved = check_license(receipt([evidence(("missing",))], lineage=upstream(("other",))))
    assert (no_card_license.verdict, no_card_license.rule_id.name) == (LicenseCheckVerdict.ESCALATE, "MISSING")
    assert (unresolved.verdict, unresolved.rule_id.name) == (LicenseCheckVerdict.ESCALATE, "LINEAGE_UNRESOLVED")
    assert receipt([evidence(("missing",))]).classification is LicenseClass.MISSING


def test_check_license_reports_a_recorded_ban():
    ban = LicenseBan(
        source_id="nemotron_sft_v3/math_v2/medium",
        upstream_id="upstream",
        upstream_revision="rev-1",
        classification="restricted",
        license_ids=["cc-by-nc-4.0"],
        reason="recorded ban",
        evidence_urls=["https://example.com/license"],
        decided_at="2026-11-16T12:00:00+00:00",
        decision_by="coordinator",
        issue_url=ISSUE_URL,
    )
    check = check_license(receipt([evidence(("mit",))]), ban)
    assert (check.verdict, check.rule_id.name) == (LicenseCheckVerdict.FAIL, "BANNED")


def test_catalog_reads_legacy_and_typed_review_rows(archive_root):
    legacy = {
        "pipeline_key": "panel",
        "task_id": "old",
        "cohort": "admitted",
        "status": "reviewed",
        "verdict": "good",
        "explanation": "Recorded review",
        "evidence_ids": ["task"],
        "packet_uri": "receipt.json",
        "has_task": True,
        "omissions": [],
        "exclusion_reason": None,
    }
    typed = {
        **legacy,
        "task_id": "new",
        "verdict": "some_issues",
        "confidence": "high",
        "reference_status": "conflict",
        "defects": ["wrong_reference"],
        "repair_advisories": [{"signal": "review", "candidate_source_id": "candidate", "reason": "Check reference"}],
    }
    with DataStore.open(archive_root, writer_id="reviewer") as store:
        register_catalog(store)
        with store.transaction() as transaction:
            transaction.table(ITEMS).add(legacy)
            transaction.table(ITEMS).add(typed)
    rows = {row.task_id: row for row in CurationCatalog(archive_root).items("panel")}
    assert rows["old"].confidence is None
    assert rows["old"].defects == []
    assert rows["old"].repair_advisories == []
    assert rows["new"].confidence == "high"
    assert rows["new"].reference_status == "conflict"
    assert rows["new"].defects == ["wrong_reference"]
    assert rows["new"].repair_advisories[0].reason == "Check reference"


def legacy_source():
    return {
        "id": "math",
        "name": "math",
        "display_name": "Math",
        "origin": "native",
        "family": "math",
        "tags": [],
        "task_count": 3,
        "notes": "",
        "dataset_id": None,
        "dataset_revision": None,
        "url": None,
        "type": "RLVR",
        "turns": "Single-turn",
        "is_benchmark": False,
        "kind": "Dataset",
        "status": "Available",
        "pipeline": None,
    }


def test_legacy_source_writer_and_catalog_reader_keep_their_contract(archive_root):
    declaration = SourceDeclaration.model_validate(legacy_source())
    source = SnapshotSource(
        snapshot_id="legacy",
        id=declaration.id,
        declaration=declaration,
        assessment_key=None,
        latest_attempt_key=None,
        latest_attempt_status="skipped",
        reason=None,
    )
    with DataStore.open(archive_root, writer_id="legacy") as store:
        register_catalog(store)
        with store.transaction() as transaction:
            transaction.table(INVENTORY).add(source.model_dump(mode="json"))
    restored = CurationCatalog(archive_root).sources("legacy")
    assert [item.declaration.model_dump(mode="json") for item in restored] == [declaration.model_dump(mode="json")]
    assert declaration.daytona_safety == "unassessed"


def qualified_source():
    return {
        **legacy_source(),
        "id": "Marin:math",
        "origin": "Marin",
        "build_path": "Pipeline",
        "upstream_dataset": "math",
        "upstream_name": "Math",
        "dataset_id": "math",
        "dataset_revision": "revision-1",
        "daytona_safety": None,
        "pipeline": {"name": "math-v1", "source": "math", "revision": "revision-1", "version": "1", "files": []},
        "current_release": {"repo": "math", "revision": "revision-1", "url": "s3://bucket/math"},
        "within_source_dedup": {
            "raw_count": 4,
            "unique_count": 3,
            "within_source_duplicates": 1,
            "source_dataset_id": "math",
            "source_revision": "revision-1",
            "converter_revision": "converter-1",
            "converter_version": "1",
            "drop_manifest_uri": "s3://bucket/drops.json",
            "evidence_url": "s3://bucket/dedup.json",
        },
    }


def test_qualified_source_preserves_current_input_and_rejects_stale_evidence():
    row = qualified_source()
    declaration = QualifiedSourceDeclaration.model_validate_json(json.dumps(row))
    assert declaration.current_release.revision == "revision-1"
    assert declaration.within_source_dedup.unique_count == 3
    for change in ({"task_count": 4}, {"dataset_revision": "revision-2"}, {"display_name": "Unrelated"}):
        with pytest.raises(ValueError):
            QualifiedSourceDeclaration.model_validate({**row, **change})


def test_a_card_that_conditions_training_on_reciprocity_is_banned():
    """GPU Mode's reciprocity license is permissive except where Marin trains on it."""
    gpumode = receipt(
        [
            evidence(
                ("other",),
                kind="readme_license",
                quoted_lines=[
                    "This dataset is licensed under the [June 9 Researcher Reciprocity License](LICENSE).",
                    "This license adapts the Open RAIL-D structure and adds one specific use restriction: "
                    "training, fine-tuning, distillation, synthetic-data generation for training, embedding for "
                    "training, or otherwise using this dataset to improve an AI model or AI service requires "
                    "Researcher Reciprocity.",
                ],
            )
        ]
    )
    check = check_license(gpumode)
    assert (check.verdict, check.rule_id.name) == (LicenseCheckVerdict.FAIL, "RESTRICTED")
    assert gpumode.classification is LicenseClass.RESTRICTED
    with pytest.raises(ValueError, match="blocks ingest and admission"):
        require_license(gpumode, "nemotron_sft_v3/math_v2/medium", "math", "rev-1", "train", ban=None)


def test_a_reciprocity_condition_is_not_read_from_an_unrelated_training_mention():
    """A card that merely mentions training data keeps its named permissive license."""
    unrelated = receipt(
        [
            evidence(
                ("mit",),
                kind="readme_license",
                quoted_lines=["Synthetic training data generated by Marin for the SWE pivot tasks."],
            )
        ]
    )
    check = check_license(unrelated)
    assert (check.verdict, check.rule_id.name) == (LicenseCheckVerdict.PASS, "PERMISSIVE")
    assert unrelated.classification is LicenseClass.PERMISSIVE


def test_require_license_applies_a_registry_ban():
    source_id = "nemotron_sft_v3/math_v2/medium"
    ban = LicenseBan(
        source_id=source_id,
        upstream_id="upstream",
        upstream_revision="rev-1",
        classification="restricted",
        license_ids=["cc-by-nc-4.0"],
        reason="recorded registry ban",
        evidence_urls=["https://example.com/license"],
        decided_at="2026-11-16T12:00:00+00:00",
        decision_by="coordinator",
        issue_url=ISSUE_URL,
    )
    with pytest.raises(ValueError, match="blocks ingest and admission"):
        require_license(receipt([evidence(("mit",))]), source_id, "math", "rev-1", "ingest", ban=ban)


def test_require_license_fails_closed_on_each_missing_prerequisite():
    source_id = "nemotron_sft_v3/math_v2/medium"
    with pytest.raises(ValueError):
        require_license(None, source_id, "math", "rev-1", "ingest", ban=None)
    stale = receipt([evidence(("mit",))])
    stale = stale.model_copy(update={"resolver_version": "atlas-license-v1"})
    with pytest.raises(ValueError):
        require_license(stale, source_id, "math", "rev-1", "ingest", ban=None)
    with pytest.raises(ValueError):
        require_license(receipt([evidence(("mit",))]), source_id, "math", "rev-2", "ingest", ban=None)
    banned = receipt([evidence(("mit",))], [decision(LicenseDecisionKind.BAN, True)])
    with pytest.raises(ValueError):
        require_license(banned, source_id, "math", "rev-1", "ingest", ban=None)
    failing = receipt([evidence(("mit",), restrictive_terms=True)])
    with pytest.raises(ValueError):
        require_license(failing, source_id, "math", "rev-1", "ingest", ban=None)
    excepted = receipt(
        [evidence(("mit",), restrictive_terms=True)],
        [decision(LicenseDecisionKind.EXCEPTION, True)],
    )
    require_license(excepted, source_id, "math", "rev-1", "ingest", ban=None)
