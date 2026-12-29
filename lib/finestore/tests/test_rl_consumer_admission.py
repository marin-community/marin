# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Consumer receipts and rulings stay bound to one source, runtime and population."""

from finestore.rl.curation import (
    ActorCensusInput,
    ConsumerDecision,
    ConsumerNeed,
    ConsumerReason,
    ConsumerReceipt,
    consumer_blockers,
    consumer_decision_status,
)

RUNTIME = "b" * 40
SPECS = "c" * 64


def binding(task_specs_sha256: str = SPECS) -> ActorCensusInput:
    return ActorCensusInput(
        dataset_id="Marin:math",
        dataset_revision="revision-1",
        converter_version="1",
        converter_revision="converter-1",
        measured_tasks=2,
        task_specs_sha256=task_specs_sha256,
        evidence_url="s3://bucket/census.json",
    )


def receipt(**changes) -> ConsumerReceipt:
    return ConsumerReceipt(
        source_id="Marin:math",
        dataset_id="Marin:math",
        dataset_revision="revision-1",
        task_specs_sha256=SPECS,
        runtime_commit=RUNTIME,
        checked_tasks=2,
        failed_tasks=1,
        failures={ConsumerReason.TOOL_UNREGISTERED: 1},
        evidence_url="s3://bucket/audit.json",
        requirements={ConsumerNeed.TOOL_PROVIDER: 2},
        **changes,
    )


def test_no_bespoke_requirement_records_no_finding():
    assert consumer_blockers(None, "Marin:math", binding(), 2, (), runtime_commit=RUNTIME) == ()


def test_a_missing_receipt_is_reported_for_a_required_bespoke_check():
    assert consumer_blockers(None, "Marin:math", binding(), 2, (ConsumerNeed.CUSTOM_JUDGE,), runtime_commit=RUNTIME) == (
        ConsumerReason.RECEIPT_MISSING,
    )


def test_a_stale_runtime_receipt_is_reported():
    findings = consumer_blockers(
        receipt(), "Marin:math", binding(), 2, (ConsumerNeed.TOOL_PROVIDER,), runtime_commit="d" * 40
    )
    assert findings == (ConsumerReason.RUNTIME_STALE,)


def test_a_current_receipt_population_reports_its_typed_failures():
    findings = consumer_blockers(
        receipt(), "Marin:math", binding(), 2, (ConsumerNeed.TOOL_PROVIDER,), runtime_commit=RUNTIME
    )
    assert findings == (ConsumerReason.TOOL_UNREGISTERED,)


def test_a_decision_applies_only_to_its_source_runtime_and_finding():
    decision = ConsumerDecision(
        source_id="Marin:math",
        runtime_commit=RUNTIME,
        task_specs_sha256=SPECS,
        reason=ConsumerReason.TOOL_UNREGISTERED,
        status="Excluded",
        user_ruling="Ruling",
    )
    findings = (ConsumerReason.TOOL_UNREGISTERED,)
    assert consumer_decision_status(decision, "Marin:math", binding(), findings, runtime_commit=RUNTIME) == "Excluded"
    assert consumer_decision_status(decision, "Marin:other", binding(), findings, runtime_commit=RUNTIME) is None
    assert consumer_decision_status(decision, "Marin:math", binding(), (), runtime_commit=RUNTIME) is None
    assert consumer_decision_status(decision, "Marin:math", binding("e" * 64), findings, runtime_commit=RUNTIME) is None
    assert consumer_decision_status(decision, "Marin:math", binding(), findings, runtime_commit="f" * 40) is None
