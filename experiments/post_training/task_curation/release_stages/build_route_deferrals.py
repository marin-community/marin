# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ruled build-route deferrals: Pending, not excluded, pending re-qualification.

The v11 strict census refuses a shipped Docker build whose admission records no
execution route (``static_task_blockers`` raises "Build route unrecorded").
Nine docker-bearing exp_rpt/exp_rle admissions predate the November-30
build-route strictness. One of them (nemotron-cpp) carries a surviving
definition qualification and is sealed through the executed-admission routes
manifest; the remaining eight have no surviving qualification evidence (no
drift trigger at CURRENT, no catalog entry, no qualification artifacts at any
drift-reverification root), so there is no receipt to bind a route from.

The user ruled (2026-12-03, relayed through the coordinator) that those eight
defer to v12 as Pending rather than wait for exclusion rulings: they keep their
admission history, leave the payload, and return to Available once a v12
qualification records their build route. This module is that ruling's data —
one typed PendingClaim per source, bound through the drift-decision channel so
every stage (declarations, census, lifecycle) applies it identically.
"""

from finestore.rl.status_taxonomy import (
    ExclusionEvidence,
    ExclusionEvidenceKind,
    PendingClaim,
    PendingReason,
    SourceStatus,
)

from experiments.post_training.task_curation.release_stages.atlas_drift import DriftDecision

BUILD_ROUTE_DEFERRAL_SOURCE_IDS: frozenset[str] = frozenset(
    {
        "TaskTrove:DCAgent__exp_rle_adversarial-v6",
        "TaskTrove:laion__exp_rpt_ghactions-v3",
        "TaskTrove:laion__exp_rpt_scaffold-v3",
        "TaskTrove:laion__exp_rpt_stack-cpp-v4",
        "TaskTrove:laion__exp_rpt_stack-dockerfile-gpt5mini-v7",
        "TaskTrove:laion__exp_rpt_stack-go-v5",
        "TaskTrove:laion__exp_rpt_stack-jest-v5",
        "TaskTrove:laion__exp_rpt_stack-pytest-large-v3",
    }
)
"""The eight sources deferred to v12 by the user's sign-off.

The ninth docker-bearing admission, nemotron-cpp, is NOT a member: its sealed
executed-admission route rides the routes manifest, so it stays Available."""

DEFERRAL_RULING = (
    "Coordinator user sign-off 2026-12-03: build route unrecorded under the strict census; "
    "no surviving qualification evidence; re-qualify for v12"
)


def build_route_deferral_decisions() -> dict[str, DriftDecision]:
    """The ruled deferrals, one Pending decision per deferred source."""
    return {
        source_id: DriftDecision(
            status=SourceStatus.PENDING,
            pending_claims=(
                PendingClaim(
                    reason=PendingReason.BUILD_ROUTE_UNRECORDED,
                    evidence=ExclusionEvidence(
                        kind=ExclusionEvidenceKind.MISSING_ARTIFACT,
                        message=DEFERRAL_RULING,
                        expected="build-admission-receipt",
                    ),
                ),
            ),
        )
        for source_id in sorted(BUILD_ROUTE_DEFERRAL_SOURCE_IDS)
    }
