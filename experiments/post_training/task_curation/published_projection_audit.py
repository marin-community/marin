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
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.published_release import (
    PublishedCut,
    verify_lifecycle_inventory,
)
from infra.marina.apps.rl_data_catalog.load import batches, served_declaration_projection
from infra.marina.apps.rl_data_catalog.release_evidence import catalog_load_evidence
from infra.marina.apps.rl_data_catalog.server.source_identity import canonical_source_id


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


def published_catalog_findings(cut: PublishedCut, query: Query) -> list[str]:
    """Use the passing postpublish check's complete stored-row checksum contract."""
    wrapper = read_ref(cut.release.checks.postpublish)
    checker = read_ref(ArtifactRef.model_validate(wrapper["checker_receipt"]))
    if wrapper.get("passed") is not True or checker.get("passed") is not True:
        raise ValueError("The published projection baseline has no passing postpublish verification")
    snapshots = checker["evidence_after"]["archives"]
    expected = [row for row in snapshots if row["load_id"] == cut.release.catalog_load_id]
    if len(expected) != 1:
        raise ValueError("The published verification has no unique pinned catalog baseline")
    observed = catalog_load_evidence(query, cut.release.catalog_load_id)
    findings = [
        f"published catalog {field} differs from its sealed verification"
        for field in sorted(set(expected[0]) | set(observed))
        if expected[0].get(field) != observed.get(field)
    ]
    releases = checker["evidence_after"]["releases"]
    expected_release = [row for row in releases if row["load_id"] == cut.release.curriculum_load_id]
    if len(expected_release) != 1:
        raise ValueError("The published verification has no unique pinned curriculum import")
    observed_release = query(
        "SELECT load_id,release_id,release_uri,md5(manifest::text) AS manifest_checksum "
        "FROM curriculum_loads WHERE load_id=:load",
        {"load": cut.release.curriculum_load_id},
    )["rows"]
    if observed_release != expected_release:
        findings.append("published curriculum import differs from its sealed verification")
    return findings


def published_curriculum_findings(cut: PublishedCut, query: Query) -> list[str]:
    """Compare each pinned declaration and complete alignment with its composed artifact."""
    release = read_ref(cut.release.canonical.composed_release)
    aligned = {canonical_source_id(row["source_id"]): row for row in release["sources"]}
    expected = []
    for original in release["inventory"]:
        source_id = canonical_source_id(original["id"])
        declaration = {**original, "id": source_id}
        alignment = aligned.get(source_id)
        expected.append(
            {
                "source_id": source_id,
                "declaration": served_declaration_projection(declaration),
                "family": declaration.get("family") or declaration["origin"],
                "alignment": {**alignment, "source_id": source_id} if alignment is not None else None,
            }
        )
    if len({row["source_id"] for row in expected}) != len(expected):
        raise ValueError("The published inventory repeats a canonical source ID")
    observed = {
        row["source_id"]
        for row in query(
            "SELECT source_id FROM curriculum_sources WHERE load_id=:load", {"load": cut.release.curriculum_load_id}
        )["rows"]
    }
    expected_ids = {row["source_id"] for row in expected}
    findings = []
    for source_id in sorted(observed - expected_ids):
        findings.append(f"published curriculum has an unexpected source: {source_id}")
    for batch in batches(expected):
        rows = query(
            "WITH expected AS (SELECT * FROM jsonb_to_recordset(CAST(:expected AS JSONB)) "
            "AS e(source_id TEXT,declaration JSONB,family TEXT,alignment JSONB)) "
            "SELECT e.source_id, ARRAY_REMOVE(ARRAY["
            "CASE WHEN s.source_id IS NULL THEN 'missing' END,"
            "CASE WHEN s.declaration IS DISTINCT FROM e.declaration THEN 'declaration' END,"
            "CASE WHEN s.family IS DISTINCT FROM e.family THEN 'family' END,"
            "CASE WHEN s.alignment IS DISTINCT FROM e.alignment THEN 'alignment' END],NULL) AS fields "
            "FROM expected e LEFT JOIN curriculum_sources s ON s.load_id=:load AND s.source_id=e.source_id "
            "WHERE s.source_id IS NULL OR s.declaration IS DISTINCT FROM e.declaration "
            "OR s.family IS DISTINCT FROM e.family OR s.alignment IS DISTINCT FROM e.alignment",
            {"load": cut.release.curriculum_load_id, "expected": batch},
        )["rows"]
        findings.extend(f"published curriculum {row['source_id']} differs: {', '.join(row['fields'])}" for row in rows)
    return findings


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
    findings = [*published_catalog_findings(cut, query), *published_curriculum_findings(cut, query)]
    published_evidence_drift = tuple(verify_lifecycle_inventory(cut.release, query))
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
        published_evidence_drift=published_evidence_drift,
    )
