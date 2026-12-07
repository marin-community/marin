# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Continue a frozen publication with measured metadata and explicit Pending decisions."""

from dataclasses import dataclass
from typing import Literal

from finestore.rl.lifecycle import LifecycleRow
from finestore.rl.status_taxonomy import PendingReason, SourceStatus
from pydantic import BaseModel, ConfigDict
from taskcompendium.backend_requirements import BackendSurvey
from taskcompendium.identity import canonical_sha256
from taskcompendium.source_fingerprints import SourceIdentitySurvey

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref


class MetadataProjectionInputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    continuation: ArtifactRef
    node: Literal["identity_backend_compose", "identity_review_binding"]


class MetadataContinuation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-metadata-continuation-v1"] = "atlas-metadata-continuation-v1"
    base_plan: ArtifactRef
    correction: ArtifactRef
    qc_index: ArtifactRef
    pending: tuple[LifecycleRow, ...]
    ruling: str
    expected_current_curriculum_load_id: str


@dataclass(frozen=True)
class VerifiedContinuation:
    manifest: MetadataContinuation
    base: dict
    correction: dict


def verified(reference: ArtifactRef) -> VerifiedContinuation:
    manifest = MetadataContinuation.model_validate(read_ref(reference))
    base = read_ref(manifest.base_plan)
    from experiments.post_training.task_curation.release_stages.policy_recut import (  # noqa: PLC0415
        PolicyRecut,
        validate_document,
    )

    policy = (
        PolicyRecut.model_validate(read_ref(ArtifactRef.model_validate(base["policy_recut"])))
        if "policy_recut" in base
        else None
    )
    if policy is not None:
        if policy.continuation is not None:
            raise ValueError("Nested metadata continuations are not supported")
        validate_document(base)
    correction = read_ref(manifest.correction)
    inputs = read_ref(ArtifactRef.model_validate(correction["inputs"]))
    if (
        manifest.kind != "atlas-metadata-continuation-v1"
        or correction["kind"] != "atlas-census-route-correction-v1"
        or correction["plan"] != manifest.base_plan.model_dump(mode="json")
        or inputs["plan"] != correction["plan"]
        or inputs["source_revision"] != base["source_revision"]
        or correction["producer_revision"] != inputs["producer_revision"]
        or correction["producer_tree_sha"] != inputs["producer_tree_sha"]
        or correction["census"] != inputs["census"]
        or correction["backend"] != inputs["backend"]
        or not manifest.ruling.strip()
    ):
        raise ValueError("Metadata continuation differs from its frozen plan or measured correction")
    rows = {row["source_id"]: row for row in correction["results"]}
    scope = {row["source_id"]: row for row in inputs["sources"]}
    pending = {row.id: row for row in manifest.pending}
    if len(rows) != len(correction["results"]) or rows.keys() != scope.keys() or len(pending) != len(manifest.pending):
        raise ValueError("Metadata continuation has missing, foreign or repeated source IDs")
    if set(correction["unavailable"]) != pending.keys():
        raise ValueError("Every unavailable route requires an explicit Pending decision")
    for source, decision in pending.items():
        if (
            decision.status is not SourceStatus.PENDING
            or not decision.pending_claims
            or any(claim.reason is not PendingReason.BUILD_ROUTE_UNRECORDED for claim in decision.pending_claims)
            or rows[source]["state"] != "UNAVAILABLE"
            or source in base["targets"]
        ):
            raise ValueError("Continuation Pending decision does not bind an unavailable retained source")
        for claim in decision.pending_claims:
            if (claim.evidence.uri, claim.evidence.sha256) != (manifest.correction.uri, manifest.correction.sha256):
                raise ValueError("Pending decision lacks the exact correction receipt")
    for source, row in rows.items():
        if source in pending:
            continue
        original = scope[source]
        result = row["census_result"]
        sealed = read_ref(ArtifactRef.model_validate(result["result_ref"]))
        if (
            row["state"] != "MEASURED"
            or {key: value for key, value in result.items() if key != "result_ref"} != sealed
            or result["declaration"] != original["declaration"]
            or result["prior_result_ref"] != original["census_result"].get("result_ref")
            or row["superseded_backend"] != original["backend"]
            or row["backend"]["source_id"] != source
            or row["backend"]["task_count"] != original["declaration"]["task_count"]
        ):
            raise ValueError(f"Corrected metadata changed frozen population or lineage: {source}")
        audit = read_ref(ArtifactRef.model_validate(result["static_audit"]))
        if audit["route"] != row["route"] or audit["docker_build_execution"] != row["docker_build_execution"]:
            raise ValueError("Corrected metadata does not bind the measured source route")
    return VerifiedContinuation(manifest=manifest, base=base, correction=correction)


def pending_ids(reference: ArtifactRef) -> set[str]:
    return {row.id for row in verified(reference).manifest.pending}


def pending_projection(reference: ArtifactRef, catalog: dict) -> dict:
    manifest = verified(reference).manifest
    result = dict(catalog)
    for row in manifest.pending:
        result[row.id] = {
            **result[row.id],
            "status": row.status.value,
            "stage": row.stage.value,
            "pending_claims": [claim.model_dump(mode="json") for claim in row.pending_claims],
            "exclusion_claims": [],
        }
    return result


def continue_document(reference: ArtifactRef, document: dict) -> dict:
    """Derive counts and immutable IDs; never rewrite the base plan or its artifacts."""
    resolved = verified(reference)
    manifest, base, correction = resolved.manifest, resolved.base, resolved.correction
    from experiments.post_training.task_curation.release_stages.policy_recut import PolicyRecut  # noqa: PLC0415

    original = PolicyRecut.model_validate(read_ref(ArtifactRef.model_validate(base["policy_recut"])))
    selected = PolicyRecut.model_validate(read_ref(ArtifactRef.model_validate(document["policy_recut"])))
    if selected.model_copy(update={"continuation": None}) != original:
        # artifact_version is the one deliberate identity change besides the manifest.
        if selected.model_copy(update={"continuation": None, "artifact_version": original.artifact_version}) != original:
            raise ValueError("Continuation changed the original policy decision or data execution")
    pending = {row.id: row for row in manifest.pending}
    population = {row["source_id"]: row for row in read_ref(ArtifactRef.model_validate(correction["inputs"]))["sources"]}
    removed_tasks = sum(population[source]["declaration"]["task_count"] for source in pending)
    lifecycle = [
        pending.get(row["id"], LifecycleRow.model_validate(row)).model_dump(mode="json")
        for row in base["lifecycle_inventory"]
    ]
    if set(pending) - {row["id"] for row in base["lifecycle_inventory"]}:
        raise ValueError("Continuation Pending decision is outside the frozen lifecycle inventory")
    old_policy = read_ref(ArtifactRef.model_validate(base["policy_recut"]))
    carried = set(old_policy["prior_panel_source_ids"]) - set(base["panel_copy_exclusions"])
    result = {
        **document,
        "snapshot_id": f"{base['snapshot_id']}-{canonical_sha256(reference.model_dump(mode='json'))[:12]}",
        "prior_snapshot_id": base["snapshot_id"],
        "expected_source_count": base["expected_source_count"] - len(pending),
        "expected_population_tasks": base["expected_population_tasks"] - removed_tasks,
        "expected_panels": base["expected_panels"] - len(carried & pending.keys()),
        "expected_browse_source_count": base["expected_browse_source_count"] - len(carried & pending.keys()),
        "expected_selected_panels": (
            base["expected_selected_panels"]
            - sum(
                source in carried
                or (
                    source not in base["qc_exclusions"]
                    and bool((population[source]["declaration"].get("independent_qc") or {}).get("evidence_url"))
                )
                for source in pending
            )
        ),
        "removed_sources": sorted(set(base["removed_sources"]) | pending.keys()),
        "panel_copy_exclusions": sorted(set(base["panel_copy_exclusions"]) | pending.keys()),
        "qc_exclusions": sorted(set(base["qc_exclusions"]) | pending.keys()),
        "populations": {key: value for key, value in base["populations"].items() if key not in pending},
        "lifecycle_inventory": lifecycle,
        "drift_demotions": {
            **base["drift_demotions"],
            **{
                source: {
                    "status": "Pending",
                    "exclusion_claims": [],
                    "pending_claims": [claim.model_dump(mode="json") for claim in row.pending_claims],
                }
                for source, row in pending.items()
            },
        },
    }
    return result


def corrected_census(reference: ArtifactRef, rows: list[dict]) -> list[dict]:
    correction = verified(reference).correction
    replacements = {
        row["source_id"]: row["census_result"] for row in correction["results"] if row["state"] == "MEASURED"
    }
    return [replacements.get(row["source_id"], row) for row in rows]


@dataclass(frozen=True)
class IdentityProjection:
    backend: BackendSurvey
    identity: SourceIdentitySurvey
    previous: dict
    graph_ref: ArtifactRef
    pending: set[str]
    changed: dict


def identity_projection(reference: ArtifactRef, *, snapshot_id: str) -> "IdentityProjection":
    """Verify and project frozen backend measurements and input-scoped identity proofs."""
    from taskcompendium.backend_requirements import BackendSourceMap  # noqa: PLC0415

    from experiments.post_training.task_curation.catalog_identity import (  # noqa: PLC0415
        canonical_backend_survey,
        canonical_identity_survey,
    )
    from experiments.post_training.task_curation.release_stages.identity_backend_compose import (  # noqa: PLC0415
        TargetIdentities,
        compose_identity_survey,
    )
    from experiments.post_training.task_curation.release_stages.policy_recut import (  # noqa: PLC0415
        graph_proof,
        graph_reference,
    )

    resolved = verified(reference)
    manifest, base, correction = resolved.manifest, resolved.base, resolved.correction
    graph_ref = graph_reference(base, "identity_backend_compose")
    previous = graph_proof(graph_ref, "identity_backend_compose", base["release_id"])["proof"]
    documents = previous["documents"]
    backend = canonical_backend_survey(read_ref(ArtifactRef.model_validate(documents["backend_map"])))
    identity = canonical_identity_survey(read_ref(ArtifactRef.model_validate(documents["identity_survey"])))
    pending = {row.id for row in manifest.pending}
    changed = {row["source_id"]: row for row in correction["results"] if row["state"] == "MEASURED"}
    rows = []
    for row in backend.sources:
        if row.source_id in pending:
            continue
        replacement = changed.get(row.source_id)
        if replacement is not None and row.model_dump(mode="json") != replacement["superseded_backend"]:
            raise ValueError("Backend correction differs from the immutable composed backend")
        rows.append(BackendSourceMap.model_validate(replacement["backend"]) if replacement else row)
    backend = backend.model_copy(update={"snapshot_id": snapshot_id, "sources": rows})
    identity = compose_identity_survey(
        identity, (), tuple(sorted(pending)), TargetIdentities(fingerprints={}, reviews=()), snapshot_id
    )
    if set(identity.fingerprints) != {row.source_id for row in backend.sources}:
        raise ValueError("Continuation identity and backend populations disagree")
    return IdentityProjection(
        backend=backend, identity=identity, previous=previous, graph_ref=graph_ref, pending=pending, changed=changed
    )


def project_identity(reference: ArtifactRef, *, snapshot_id: str, output_root: str, write: bool = True) -> dict:
    """Validate the complete projection, then optionally seal new metadata documents."""
    projection = identity_projection(reference, snapshot_id=snapshot_id)
    from rigging.filesystem.storage_path import StoragePath  # noqa: PLC0415

    from experiments.post_training.task_curation.catalog_identity import canonical_identity_survey  # noqa: PLC0415
    from experiments.post_training.task_curation.release_stages.manifest import seal_json  # noqa: PLC0415

    if not write:
        return {
            "backend": {"source_count": len(projection.backend.sources)},
            "identity": {"fingerprint_count": len(projection.identity.fingerprints)},
            "sql_writes": 0,
            "model_requests": 0,
            "continuation": reference.model_dump(mode="json"),
        }
    backend_ref = seal_json(
        str(StoragePath(output_root) / "backend-map.json"), projection.backend.model_dump(mode="json")
    )
    identity_ref = seal_json(
        str(StoragePath(output_root) / "source-identities.json"), projection.identity.model_dump(mode="json")
    )
    lineage = {
        "continuation": reference.model_dump(mode="json"),
        "superseded": projection.graph_ref.model_dump(mode="json"),
        "archived_source_ids": sorted(projection.pending),
    }
    backend_receipt = seal_json(
        str(StoragePath(output_root) / "backend-composition-receipt.json"),
        {
            **lineage,
            "backend": backend_ref.model_dump(mode="json"),
            "source_count": len(projection.backend.sources),
            "measured_replacements": sorted(projection.changed),
        },
    )
    identity_receipt = seal_json(
        str(StoragePath(output_root) / "identity-composition-receipt.json"),
        {
            **lineage,
            "identity": identity_ref.model_dump(mode="json"),
            "fingerprint_count": len(projection.identity.fingerprints),
            "archived_pair_reviews": [
                row.model_dump(mode="json")
                for row in canonical_identity_survey(
                    read_ref(ArtifactRef.model_validate(projection.previous["documents"]["identity_survey"]))
                ).reviews
                if {row.similarity.left, row.similarity.right} & projection.pending
            ],
        },
    )
    return {
        **projection.previous,
        "snapshot_id": snapshot_id,
        **lineage,
        "backend": {"source_count": len(projection.backend.sources)},
        "identity": {"fingerprint_count": len(projection.identity.fingerprints)},
        "documents": {
            "backend_map": backend_ref.model_dump(mode="json"),
            "identity_survey": identity_ref.model_dump(mode="json"),
            "backend_receipt": backend_receipt.model_dump(mode="json"),
            "identity_receipt": identity_receipt.model_dump(mode="json"),
        },
    }
