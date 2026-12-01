# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare immutable published projections independently of post-cut declarations."""

from dataclasses import dataclass

from finestore.rl.curation import ActorCensusInput

from experiments.post_training.task_curation.ensure_current_projections import (
    DeclarationPin,
    ProjectionGap,
    contract_state,
)
from experiments.post_training.task_curation.release_stages.history_staging import Query
from experiments.post_training.task_curation.release_stages.manifest import read_ref
from experiments.post_training.task_curation.release_stages.published_release import (
    PublishedCut,
    published_lifecycle,
)
from infra.marina.apps.rl_data_catalog.server.load_seals import LoadKind


@dataclass(frozen=True)
class PublishedProjectionAudit:
    findings: tuple[str, ...]
    contract_gaps: tuple[ProjectionGap, ...]
    pending_next_build: tuple[str, ...]
    published_load_id: str
    active_load_id: str
    published_evidence_drift: tuple[str, ...] = ()

    @property
    def in_flight(self) -> bool:
        return self.active_load_id != self.published_load_id


def published_load_findings(cut: PublishedCut, query: Query) -> list[str]:
    """Report missing seals for the catalog and curriculum pinned by the publication."""
    sealed = query(
        "SELECT kind FROM atlas_load_seals WHERE sealed AND "
        "((kind=:catalog_kind AND load_id=:catalog) OR (kind=:curriculum_kind AND load_id=:curriculum))",
        {
            "catalog_kind": LoadKind.CATALOG,
            "curriculum_kind": LoadKind.CURRICULUM,
            "catalog": cut.release.catalog_load_id,
            "curriculum": cut.release.curriculum_load_id,
        },
    )["rows"]
    kinds = {row["kind"] for row in sealed}
    return [f"published {kind} load is unsealed" for kind in LoadKind if kind not in kinds]


def audit_published_projections(
    cut: PublishedCut,
    query: Query,
    current_declarations: dict[str, dict],
    contract_receipts: dict,
    active_load_id: str,
) -> PublishedProjectionAudit:
    """Published mismatches always block; qualified current declarations await the next cut.

    The caller retains the canonical declaration-family qualification gate. This
    comparison never grants an admission, applies a waiver, or advances a pointer.
    """
    published = read_ref(cut.release.canonical.declarations)
    findings = published_load_findings(cut, query)
    _, published_evidence_drift = published_lifecycle(cut.release)
    gaps = []
    for source_id, row in published.items():
        binding = row.get("actor_census_input")
        if binding is None:
            continue
        pin = DeclarationPin(
            source_id=source_id,
            dataset_id=row.get("dataset_id"),
            dataset_revision=row.get("dataset_revision"),
            pipeline=row.get("pipeline"),
            actor_binding=ActorCensusInput.model_validate(binding),
        )
        state, previous = contract_state(pin, contract_receipts)
        if state in {"missing", "stale-pin"}:
            gaps.append(ProjectionGap(source_id, "derived-contract", state, previous))
    pending = tuple(
        sorted(
            source_id
            for source_id, row in current_declarations.items()
            if source_id not in published or row != published[source_id]
        )
    )
    return PublishedProjectionAudit(
        findings=tuple(findings),
        contract_gaps=tuple(gaps),
        pending_next_build=pending,
        published_load_id=cut.release.catalog_load_id,
        active_load_id=active_load_id,
        published_evidence_drift=tuple(published_evidence_drift),
    )
