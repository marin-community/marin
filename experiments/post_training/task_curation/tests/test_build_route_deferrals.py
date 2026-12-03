# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ruled build-route deferrals demote the eight evidence-less docker-bearing sources."""

from dataclasses import replace

from finestore.rl.curation import OversightEvidence, OversightLevel
from finestore.rl.status_taxonomy import PendingReason, PendingStage, SourceStatus

from experiments.post_training.task_curation.release_stages.atlas_drift import apply_demotions
from experiments.post_training.task_curation.release_stages.build_route_deferrals import (
    BUILD_ROUTE_DEFERRAL_SOURCE_IDS,
    DEFERRAL_RULING,
    build_route_deferral_decisions,
)
from experiments.post_training.task_curation.source_owners import source_owner
from experiments.post_training.task_curation.tests.admission_fixtures import with_admission_census
from experiments.post_training.task_curation.tests.numbers_pipeline import number_source


def test_deferral_decisions_are_typed_pending_claims():
    decisions = build_route_deferral_decisions()
    assert set(decisions) == set(BUILD_ROUTE_DEFERRAL_SOURCE_IDS)
    for decision in decisions.values():
        assert decision.status is SourceStatus.PENDING
        assert decision.pending_claims and not decision.exclusion_claims
        (claim,) = decision.pending_claims
        assert claim.reason is PendingReason.BUILD_ROUTE_UNRECORDED
        assert claim.evidence.message == DEFERRAL_RULING
        # The claim names the artifact a v12 qualification writes, so it stays
        # checkable without a receipt: there is nothing to cite yet.
        assert claim.evidence.expected == "build-admission-receipt"


def test_deferral_demotes_an_admitted_source_to_measurements_pending(tmp_path):
    """The ruled decision moves an otherwise admitted source off the payload."""
    source = with_admission_census(number_source(tmp_path / "input"))
    source = replace(
        source,
        info=replace(
            source.info,
            oversight=OversightEvidence(level=OversightLevel.SAMPLE, verification="Executed controls"),
        ),
    )
    assert source.status is SourceStatus.AVAILABLE
    decision = build_route_deferral_decisions()["TaskTrove:laion__exp_rpt_stack-jest-v5"]
    (demoted,) = apply_demotions({source.info.id: source}, {source.info.id: decision}).values()
    assert demoted.status is SourceStatus.PENDING
    assert demoted.stage is PendingStage.MEASUREMENTS_PENDING
    served = demoted.declaration.model_dump(mode="json")
    assert served["status"] == "Pending"
    assert served["stage"] == "Measurements pending"
    assert served["pending_claims"][0]["reason"] == "build-route-unrecorded"
    assert served["exclusion_claims"] == []


def test_deferred_sources_carry_an_active_owner():
    for source_id in sorted(BUILD_ROUTE_DEFERRAL_SOURCE_IDS):
        entry = source_owner(source_id)
        assert entry is not None, f"{source_id} carries no owner"
        assert entry.active, f"{source_id}'s owner shows no activity"
