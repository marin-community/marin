# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Derive a new publication cut while preserving an immutable data execution."""

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from finestore.rl.lifecycle import LifecycleRow
from finestore.rl.status_taxonomy import ExclusionClaim, ExclusionReason, SourceStatus
from pydantic import BaseModel, ConfigDict
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref, seal_json
from experiments.post_training.task_curation.release_stages.publication_census import compose_census


class DuplicateDecision(BaseModel):
    """A ruled source decision, with both frozen populations and the measured bound."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    source_id: str
    canonical_source_id: str
    source_pin: dict[str, str]
    canonical_pin: dict[str, str]
    claim: ExclusionClaim
    ruling: str


class PolicyRecut(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["atlas-policy-recut-v1"] = "atlas-policy-recut-v1"
    parent: ArtifactRef
    decision: DuplicateDecision
    artifact_version: str
    parent_declarations: ArtifactRef
    parent_census: ArtifactRef
    frozen_catalog: ArtifactRef
    registry_index: ArtifactRef
    data_graph: dict[str, ArtifactRef]
    prior_panel_source_ids: tuple[str, ...]
    continuation: ArtifactRef | None = None


def graph_reference(parent: dict, node: str) -> ArtifactRef:
    path = str(StoragePath(parent["release_root"]) / "graph" / f"{node}.json")
    raw = StoragePath(path).read_bytes()
    reference = ArtifactRef(uri=path, sha256=hashlib.sha256(raw).hexdigest())
    graph_proof(reference, node, parent["release_id"])
    return reference


def reference_at(uri: str) -> ArtifactRef:
    raw = StoragePath(uri).read_bytes()
    return ArtifactRef(uri=uri, sha256=hashlib.sha256(raw).hexdigest())


def stage_registry(parent: dict, output_root: str, repo_root: Path) -> ArtifactRef:
    """Archive the frozen index's exact bytes so regional readers never need host paths."""
    from experiments.post_training.task_curation.release_stages.fingerprint_index import (  # noqa: PLC0415
        LEGACY_REGISTRY_INDEX_RELPATH,
        REGISTRY_INDEX_RELPATH,
    )

    expected = ArtifactRef.model_validate(parent["pins"]["registry_index"])
    for relative in (REGISTRY_INDEX_RELPATH, LEGACY_REGISTRY_INDEX_RELPATH):
        result = subprocess.run(
            ["git", "show", f"{parent['source_revision']}:{relative.as_posix()}"], cwd=repo_root, capture_output=True
        )
        if result.returncode != 0 or hashlib.sha256(result.stdout).hexdigest() != expected.sha256:
            continue
        path = StoragePath(output_root) / "frozen-registry-index.json"
        if path.exists() and path.read_bytes() != result.stdout:
            raise ValueError("Archived registry index already carries different bytes")
        if not path.exists():
            path.write_bytes(result.stdout, auto_mkdir=True)
        reference = ArtifactRef(uri=str(path), sha256=expected.sha256)
        read_ref(reference)
        return reference
    raise ValueError("No canonical frozen registry file matches the parent's exact index digest")


def graph_proof(reference: ArtifactRef, node: str, release_id: str) -> dict:
    document = read_ref(reference)
    if document["node"] != node or document["release_id"] != release_id:
        raise ValueError("Reused graph evidence names another node or release")
    sealed = read_ref(ArtifactRef.model_validate(document["receipt"]))
    proof = document["proof"]
    if node == "identity_backend_compose":
        documents = proof["documents"]
        if document["receipt"] != documents["identity_receipt"] or sealed["identity"] != documents["identity_survey"]:
            raise ValueError("Reused identity graph differs from its sealed identity receipt")
        compared = {**proof, **proof["identity"], "identity": documents["identity_survey"]}
    else:
        compared = proof
    if any(compared[key] != value for key, value in sealed.items() if key in compared):
        raise ValueError("Reused graph proof contradicts its sealed stage receipt")
    return document


def pin(row: dict) -> dict[str, str]:
    return {key: row[key] for key in ("dataset_id", "dataset_revision")}


@dataclass(frozen=True)
class VerifiedCut:
    cut: PolicyRecut
    parent: dict
    declarations: dict


def verified(reference: ArtifactRef) -> VerifiedCut:
    """Verify the complete parent and decision; never infer authority from a path."""
    cut = PolicyRecut.model_validate(read_ref(reference))
    parent = read_ref(cut.parent)
    if parent.get("policy_recut") is not None:
        raise ValueError("Nested policy re-cuts require a separately designed lineage contract")
    declarations = read_ref(cut.parent_declarations)
    census = read_ref(cut.parent_census)
    if (
        cut.parent_declarations.uri != str(StoragePath(parent["release_root"]) / "declarations" / "declarations.json")
        or cut.parent_census.uri != str(StoragePath(parent["release_root"]) / "census" / "receipt.json")
        or cut.registry_index.sha256 != parent["pins"]["registry_index"]["sha256"]
    ):
        raise ValueError("Re-cut evidence is outside its exact parent publication and registry")
    decision = cut.decision
    source, canonical = decision.source_id, decision.canonical_source_id
    if (
        source == canonical
        or source not in declarations
        or canonical not in declarations
        or source in parent["targets"]
        or pin(declarations[source]) != decision.source_pin
        or pin(declarations[canonical]) != decision.canonical_pin
        or decision.claim.reason is not ExclusionReason.DUPLICATE_OF_SOURCE
        or not decision.ruling.strip()
        or not decision.claim.evidence.uri
        or not decision.claim.evidence.sha256
    ):
        raise ValueError("Duplicate decision does not bind the retained source and selected canonical pin")
    evidence = read_ref(ArtifactRef(uri=decision.claim.evidence.uri, sha256=decision.claim.evidence.sha256))
    evidence_inputs = read_ref(ArtifactRef.model_validate(evidence["inputs"]))
    if (
        evidence_inputs["plan"] != cut.parent.model_dump(mode="json")
        or evidence_inputs.get("source_revision") != parent["source_revision"]
    ):
        raise ValueError("Identity census was measured against another frozen plan")
    from experiments.post_training.task_curation.registry import read_registry_document  # noqa: PLC0415
    from experiments.post_training.task_curation.release_stages.fingerprint_index import (  # noqa: PLC0415
        registry_index_document,
    )
    from experiments.post_training.task_curation.release_stages.identity_backend_compose import (  # noqa: PLC0415
        read_target_records,
    )

    fingerprints = read_target_records(
        registry_index_document(read_ref(cut.registry_index)),
        (source, canonical),
        read_registry_document,
    ).fingerprints
    if evidence_inputs["fingerprints"] != {key: value.model_dump(mode="json") for key, value in fingerprints.items()}:
        raise ValueError("Identity census fingerprints differ from the exact frozen populations")
    measurement = evidence["measurement"]
    counts = dict(zip(evidence["sources"], (measurement["left_rows"], measurement["right_rows"]), strict=True))
    if (
        evidence["kind"] != "atlas-exact-mcqa-identity-receipt-v1"
        or set(counts) != {source, canonical}
        or counts[source] != declarations[source]["task_count"]
        or counts[canonical] != declarations[canonical]["task_count"]
        or measurement["known_shared_unique_lower_bound"] <= 0
    ):
        raise ValueError("Duplicate ruling lacks a measured bound on both complete frozen populations")
    census_rows = {row["source_id"]: row for row in census["results"]}
    if len(census_rows) != census["sources"] or set(census_rows) != set(declarations):
        raise ValueError("Parent census does not exactly cover the immutable payload")
    for key in (source, canonical):
        if census_rows[key]["declaration"] != declarations[key]:
            raise ValueError("Decision census row differs from the frozen declaration")
    catalog = read_ref(cut.frozen_catalog)
    for key, row in declarations.items():
        if key not in catalog or pin(catalog[key]) != pin(row):
            raise ValueError("Frozen catalog population differs from the parent payload")
    if cut.data_graph.keys() != {"backend_validation", "contract_census", "corpus_assembly"}:
        raise ValueError("Policy re-cut lacks the complete immutable data graph")
    for node, graph_ref in cut.data_graph.items():
        if graph_ref.uri != str(StoragePath(parent["release_root"]) / "graph" / f"{node}.json"):
            raise ValueError("Reused stage is outside the parent data execution")
        proof = graph_proof(graph_ref, node, parent["release_id"])
        if proof["proof"].get("source_revision") != parent["source_revision"]:
            raise ValueError("Reused stage executed another source definition")
    return VerifiedCut(cut=cut, parent=parent, declarations=declarations)


def catalog_projection(reference: ArtifactRef) -> dict:
    result = verified(reference)
    cut, parent, declarations = result.cut, result.parent, result.declarations
    catalog = read_ref(cut.frozen_catalog)
    catalog.update(declarations)
    lifecycle = {row["id"]: row for row in parent["lifecycle_inventory"]}
    for source, decision in parent["drift_demotions"].items():
        row = catalog[source]
        catalog[source] = {**row, **decision, "stage": lifecycle[source]["stage"]}
    source = cut.decision.source_id
    catalog[source] = {
        **catalog[source],
        "status": "Excluded",
        "exclusion_claims": [cut.decision.claim.model_dump(mode="json")],
    }
    if result.cut.continuation is not None:
        from experiments.post_training.task_curation.release_stages.metadata_continuation import (  # noqa: PLC0415
            pending_projection,
        )

        catalog = pending_projection(result.cut.continuation, catalog)
    return catalog


def require_frozen_catalog(cut: PolicyRecut, catalog: dict) -> None:
    """A decision never changes the raw declarations that admission must verify."""
    if catalog != read_ref(cut.frozen_catalog):
        raise ValueError("Policy re-cut catalog differs from its frozen execution")


def payload(reference: ArtifactRef) -> dict:
    result = verified(reference)
    selected = {key: row for key, row in result.declarations.items() if key != result.cut.decision.source_id}
    if result.cut.continuation is not None:
        from experiments.post_training.task_curation.release_stages.metadata_continuation import (  # noqa: PLC0415
            pending_ids,
        )

        omitted = pending_ids(result.cut.continuation)
        selected = {key: row for key, row in selected.items() if key not in omitted}
    return selected


def derive_document(reference: ArtifactRef) -> dict:
    """Recompute every changed count and identity from pinned parent evidence."""
    result = verified(reference)
    cut, parent, declarations = result.cut, result.parent, result.declarations
    source = cut.decision.source_id
    census = read_ref(cut.parent_census)
    selected = {key: row for key, row in declarations.items() if key != source}
    tasks = sum(
        (row.get("inventory") or {}).get("retained_tasks", 0)
        for row in census["results"]
        if row["source_id"] in selected
    )
    if tasks != sum(row["task_count"] for row in selected.values()):
        raise ValueError("Re-cut task conservation disagrees with sealed census")
    lifecycle = []
    for raw in parent["lifecycle_inventory"]:
        row = LifecycleRow.model_validate(raw)
        if row.id == source:
            row = row.model_copy(
                update={"status": SourceStatus.EXCLUDED, "owner": None, "exclusion_claims": (cut.decision.claim,)}
            )
        lifecycle.append(row.model_dump(mode="json"))
    carried = source in set(cut.prior_panel_source_ids) - set(parent["panel_copy_exclusions"])
    qc = declarations[source].get("independent_qc") or {}
    selected_panel = carried or (source not in parent["qc_exclusions"] and bool(qc.get("evidence_url")))
    identity = {"parent": cut.parent.model_dump(mode="json"), "policy": reference.model_dump(mode="json")}
    root = str(
        StoragePath(parent["region_prefix"]) / "preview-release" / f"{parent['release_id']}-{cut.artifact_version}"
    )
    if root == parent["release_root"]:
        raise ValueError("Policy re-cut must have a new immutable publication prefix")
    result = {
        **parent,
        "release_root": root,
        "artifact_version": cut.artifact_version,
        "expected_source_count": len(selected),
        "expected_population_tasks": tasks,
        "expected_panels": parent["expected_panels"] - int(carried),
        "expected_browse_source_count": parent["expected_browse_source_count"] - int(carried),
        "expected_selected_panels": parent["expected_selected_panels"] - int(selected_panel),
        "removed_sources": sorted(set(parent["removed_sources"]) | {source}),
        "panel_copy_exclusions": sorted(set(parent["panel_copy_exclusions"]) | {source}),
        "qc_exclusions": sorted(set(parent["qc_exclusions"]) | {source}),
        "populations": {key: value for key, value in parent["populations"].items() if key != source},
        "lifecycle_inventory": lifecycle,
        "drift_demotions": {
            **parent["drift_demotions"],
            source: {
                "status": "Excluded",
                "exclusion_claims": [cut.decision.claim.model_dump(mode="json")],
                "pending_claims": [],
            },
        },
        "policy_recut": reference.model_dump(mode="json"),
        "pins": {**parent["pins"], "registry_index": cut.registry_index.model_dump(mode="json")},
    }
    for kind in ("catalog", "curriculum"):
        result[f"{kind}_target_load_id"] = canonical_sha256({"kind": kind, **identity})[:32]
    from experiments.post_training.task_curation.release_stages.graph import (  # noqa: PLC0415
        ReleasePlan,
        _plan_document_data,
    )

    if result.keys() - ReleasePlan.model_fields.keys():
        raise ValueError("Policy re-cut does not understand every parent plan field")
    if cut.continuation is not None:
        from experiments.post_training.task_curation.release_stages.metadata_continuation import (  # noqa: PLC0415
            continue_document,
        )

        result = continue_document(cut.continuation, result)
    return _plan_document_data(ReleasePlan.model_validate(result))


def validate_document(document: dict) -> None:
    if document.get("policy_recut") is not None and document != derive_document(
        ArtifactRef.model_validate(document["policy_recut"])
    ):
        raise ValueError("Publication plan differs from its immutable derived policy re-cut")


def project_census(reference: ArtifactRef) -> dict:
    """Verify the full census projection in memory without executing or writing data."""
    result = verified(reference)
    declarations = payload(reference)
    old = read_ref(result.cut.parent_census)
    rows = [row for row in old["results"] if row["source_id"] in declarations]
    if result.cut.continuation is not None:
        from experiments.post_training.task_curation.release_stages.metadata_continuation import (  # noqa: PLC0415
            corrected_census,
        )

        rows = corrected_census(result.cut.continuation, rows)
    document = compose_census(
        declarations,
        {**old, "sources": len(rows), "results": rows},
        {"sources": 0, "results": []},
        len(declarations),
    )
    document.update(
        kind="atlas-policy-recut-census",
        release_id=result.parent["release_id"],
        source_revision=result.parent["source_revision"],
        policy=reference.model_dump(mode="json"),
    )
    return document


def seal_census(reference: ArtifactRef, *, output_root: str) -> dict:
    document = project_census(reference)
    target = seal_json(str(StoragePath(output_root) / "receipt.json"), document)
    return {**document, "receipt": target.model_dump(mode="json")}


def seal_declarations(reference: ArtifactRef, *, output_root: str) -> dict:
    parent = verified(reference).parent
    document = payload(reference)
    target = seal_json(str(StoragePath(output_root) / "declarations.json"), document)
    return {
        "kind": "atlas-policy-recut-declarations",
        "release_id": parent["release_id"],
        "source_revision": parent["source_revision"],
        "source_count": len(document),
        "targets": parent["targets"],
        "policy": reference.model_dump(mode="json"),
        "declarations": target.model_dump(mode="json"),
    }
