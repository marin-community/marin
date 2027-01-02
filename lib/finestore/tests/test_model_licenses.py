# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior contracts for the per-model license registry and its one-time judgments."""

from types import MappingProxyType

import pytest
from finestore.rl import model_licenses
from finestore.rl.licenses import (
    LicenseCheckRule,
    LicenseCheckVerdict,
    LicenseDecision,
    LicenseDecisionKind,
    LicenseEvidence,
    LicenseReceipt,
    LicenseVerdict,
    check_license,
    is_openmdw_license,
    license_verdict,
    require_license,
)
from finestore.rl.model_licenses import (
    MODEL_LICENSE_RECORDS,
    MODEL_LICENSE_REGISTRY_ISSUE,
    ModelLicenseDecision,
    ModelLicenseRecord,
    ModelLicenseRule,
    ModelUse,
    check_model_license,
    check_model_license_record,
    check_receipt_licenses,
    find_model_license,
    is_model_permissive_license,
)

DATASET_EVIDENCE = LicenseEvidence(
    url="https://example.com/license",
    kind="dataset_card",
    sha256="a" * 64,
    license_ids=["mit"],
    quoted_lines=["SPDX-License-Identifier: MIT"],
)


def receipt(models: list[str]) -> LicenseReceipt:
    return LicenseReceipt(
        source_id="commontraces/deepseek-v4.1-flash",
        dataset_id="commontraces",
        revision="rev-1",
        resolved_at="2026-12-28T00:00:00+00:00",
        resolver_version="atlas-license-v2",
        evidence=[DATASET_EVIDENCE],
        bundled_third_party=False,
        model_generated_outputs=True,
        models=models,
    )


def with_decision(record: ModelLicenseRecord, **overrides) -> ModelLicenseRecord:
    fields = {
        "approved": True,
        "who": "coordinator",
        "when": "2026-12-28T00:00:00+00:00",
        "model_id": record.model_id,
        "scope": [ModelUse.SFT_TRACES],
        "rationale": "recorded ruling",
        "evidence_urls": ["https://example.com/terms"],
        "issue_url": MODEL_LICENSE_REGISTRY_ISSUE,
    }
    fields.update(overrides)
    return record.model_copy(update={"decision": ModelLicenseDecision(**fields)})


def test_openmdw_and_blue_oak_pass_while_share_alike_data_licenses_do_not():
    assert is_openmdw_license("openmdw-1.1")
    assert is_openmdw_license("OpenMDW")
    assert license_verdict(("openmdw-1.1",)) is LicenseVerdict.ALLOWED
    assert is_model_permissive_license("apache-2.0")
    assert is_model_permissive_license("openmdw-1.0")
    # CC-BY-SA allows commercial use but asks for a share-alike grant, so it is not on the model pass set.
    assert not is_model_permissive_license("cc-by-sa-4.0")
    assert not is_model_permissive_license("other")


def test_blue_oak_and_openmdw_weights_pass_without_a_decision():
    passes = {
        "deepseek-v4.1-flash-1214": "P1",
        "inkling-2-small": "P1",
        "nemotron-3.5-lightning": "P1",
        "qwen4-35b-a3b": "P1",
    }
    for model_id, rule in passes.items():
        check = check_model_license(model_id, ModelUse.RL_ROLLOUTS)
        assert (check.verdict, check.rule_id.value) == (LicenseCheckVerdict.PASS, rule)
        assert find_model_license(model_id).decision is None


def test_custom_and_closed_api_models_escalate_without_failing():
    for model_id in ("amazon-ergo-1.0", "kimi-k3.1-pro", "mistral-5-flash", "muse-spark-open"):
        check = check_model_license(model_id, ModelUse.SFT_TRACES)
        assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.ESCALATE, ModelLicenseRule.UNRESOLVED)
        assert check.evidence_url.startswith("https://")
    for model_id in ("anthropic-claude", "openai-gpt-codex", "google-gemini", "xai-grok"):
        check = check_model_license(model_id, ModelUse.DISTILLATION)
        assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.ESCALATE, ModelLicenseRule.UNRESOLVED)


def test_an_unregistered_model_escalates_rather_than_failing():
    check = check_model_license("a-model-nobody-pinned", ModelUse.SFT_TRACES)
    assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.ESCALATE, ModelLicenseRule.UNREGISTERED_MODEL)
    assert check.evidence_url == MODEL_LICENSE_REGISTRY_ISSUE


def test_a_recorded_approval_resolves_only_the_uses_it_names():
    record = with_decision(find_model_license("amazon-ergo-1.0"))
    approved = check_model_license_record(record, ModelUse.SFT_TRACES)
    assert (approved.verdict, approved.rule_id) == (LicenseCheckVerdict.PASS, ModelLicenseRule.RECORDED_APPROVAL)
    other_use = check_model_license_record(record, ModelUse.DISTILLATION)
    assert (other_use.verdict, other_use.rule_id) == (
        LicenseCheckVerdict.ESCALATE,
        ModelLicenseRule.USE_UNRECORDED,
    )


def test_a_recorded_denial_fails_the_model_and_a_decision_must_match_its_model():
    record = with_decision(find_model_license("mistral-5-flash"), approved=False)
    denied = check_model_license_record(record, ModelUse.SFT_TRACES)
    assert (denied.verdict, denied.rule_id) == (LicenseCheckVerdict.FAIL, ModelLicenseRule.RECORDED_DENIAL)
    with pytest.raises(ValueError, match="carries a decision for"):
        ModelLicenseRecord.model_validate({**record.model_dump(), "model_id": "another-model"})
    with pytest.raises(ValueError, match="model-license registry issue"):
        with_decision(find_model_license("mistral-5-flash"), issue_url="https://example.com/issue")


def test_a_receipt_resolves_through_the_model_records():
    passing = receipt(["deepseek-v4.1-flash-1214"])
    resolved = check_receipt_licenses(passing, ModelUse.SFT_TRACES)
    assert (resolved.verdict, resolved.rule_id) == (LicenseCheckVerdict.PASS, LicenseCheckRule.MODELS_RESOLVED)
    require_license(passing, passing.source_id, "commontraces", "rev-1", "ingest", ban=None, license_check=resolved)

    with pytest.raises(ValueError, match="generating models disagree"):
        require_license(
            passing,
            passing.source_id,
            "commontraces",
            "rev-1",
            "ingest",
            ban=None,
            license_check=check_license(passing),
        )

    escalated = check_receipt_licenses(receipt(["amazon-ergo-1.0"]), ModelUse.SFT_TRACES)
    assert (escalated.verdict, escalated.rule_id) == (
        LicenseCheckVerdict.ESCALATE,
        LicenseCheckRule.MODEL_UNRESOLVED,
    )
    mixed = check_receipt_licenses(receipt(["deepseek-v4.1-flash-1214", "kimi-k3.1-pro"]), ModelUse.SFT_TRACES)
    assert mixed.rule_id is LicenseCheckRule.MODEL_UNRESOLVED


def test_a_recorded_denial_fails_the_receipt_that_cites_the_model(monkeypatch):
    denied = with_decision(find_model_license("kimi-k3.1-pro"), approved=False)
    monkeypatch.setattr(model_licenses, "MODEL_LICENSE_RECORDS", MappingProxyType({"kimi-k3.1-pro": denied}))
    check = check_receipt_licenses(receipt(["kimi-k3.1-pro"]), ModelUse.SFT_TRACES)
    assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.FAIL, LicenseCheckRule.MODEL_DENIED)


def test_a_model_generated_receipt_that_names_no_model_escalates_and_blocks_admission():
    """A receipt that names no generating model has no model record to consult, so it cannot pass."""
    unnamed = receipt([])
    assert unnamed.model_generated_outputs
    check = check_receipt_licenses(unnamed, ModelUse.SFT_TRACES)
    assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.ESCALATE, LicenseCheckRule.MODEL_UNRESOLVED)
    with pytest.raises(ValueError, match="License check blocks ingest and admission"):
        require_license(
            unnamed,
            unnamed.source_id,
            "commontraces",
            "rev-1",
            "ingest",
            ban=None,
            license_check=check,
        )
    with pytest.raises(ValueError, match="License check is missing"):
        require_license(unnamed, unnamed.source_id, "commontraces", "rev-1", "ingest", ban=None)


def test_a_scoped_exception_does_not_resolve_an_unresolved_generating_model():
    """An exception is scoped to the dataset decision; it cannot substitute for a model record."""
    unresolved = receipt(["no-such-model/weights"])
    check = check_receipt_licenses(unresolved, ModelUse.SFT_TRACES)
    assert check.rule_id is LicenseCheckRule.MODEL_UNRESOLVED
    excepted = unresolved.model_copy(
        update={
            "decisions": [
                LicenseDecision(
                    kind=LicenseDecisionKind.EXCEPTION,
                    approved=True,
                    who="coordinator",
                    when="2026-12-29T00:00:00+00:00",
                    source_id=unresolved.source_id,
                    dataset_id=unresolved.dataset_id,
                    revision=unresolved.revision,
                    scope=["ingest"],
                    rationale="dataset exception",
                    evidence_urls=["https://example.com/license"],
                    issue_url="https://github.com/marin-community/marin/issues/11497",
                )
            ]
        }
    )
    excepted_check = check_receipt_licenses(excepted, ModelUse.SFT_TRACES)
    assert excepted_check.rule_id is LicenseCheckRule.MODEL_UNRESOLVED
    with pytest.raises(ValueError, match="License check blocks ingest and admission"):
        require_license(
            excepted,
            excepted.source_id,
            "commontraces",
            "rev-1",
            "ingest",
            ban=None,
            license_check=excepted_check,
        )


def test_no_model_fails_without_a_recorded_denial():
    for record in MODEL_LICENSE_RECORDS.values():
        for use in ModelUse:
            check = check_model_license_record(record, use)
            assert check.verdict is not LicenseCheckVerdict.FAIL, (record.model_id, use)


def test_every_record_pins_evidence_at_its_own_revision():
    for record in MODEL_LICENSE_RECORDS.values():
        if record.repository is None:
            continue
        prefix = f"https://huggingface.co/{record.repository}/raw/"
        evidence = record.weights_evidence + record.output_terms.evidence
        own = [item.url for item in evidence if item.url.startswith(prefix)]
        assert own, record.model_id
        assert all(url.startswith(f"{prefix}{record.revision}/") for url in own), record.model_id
