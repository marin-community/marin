# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A publication decision cannot move the frozen data execution or import late sources."""

import hashlib
import subprocess
from copy import deepcopy
from types import SimpleNamespace

import pytest
from finestore.rl.curation import QualifiedSourceDeclaration, SourceDeclaration
from finestore.rl.status_taxonomy import ExclusionClaim, ExclusionEvidence, ExclusionEvidenceKind, ExclusionReason

from experiments.post_training.task_curation.release_stages import graph, preflight_slices, snapshot_publication
from experiments.post_training.task_curation.release_stages import policy_recut as recut
from experiments.post_training.task_curation.release_stages.manifest import read_ref, seal_json
from experiments.post_training.task_curation.tests.license_fixtures import fixture_license
from experiments.post_training.task_curation.tests.release_graph_fixtures import fixture_plan
from experiments.post_training.task_curation.tests.test_release_identity_backend_compose import _fingerprint
from experiments.post_training.task_curation.tests.test_release_plan_derivation import _declaration
from infra.marina.apps.rl_data_catalog.tests.filtration_fixtures import count_evidence


@pytest.fixture
def policy(tmp_path):
    canonical, copy = "Marin:fixture", "Marin:copy"
    declarations = {sid: _declaration(sid, str(tmp_path / sid)).model_dump(mode="json") for sid in (canonical, copy)}
    for sid, row in declarations.items():
        row["license_receipt"] = fixture_license(sid, row["dataset_id"], row["dataset_revision"]).model_dump(mode="json")
    life = [{"id": sid, "display_name": row["display_name"], "status": "Available"} for sid, row in declarations.items()]
    parent = fixture_plan(
        release_root=str(tmp_path / "parent"),
        region_prefix=str(tmp_path) + "/",
        targets=(canonical,),
        expected_source_count=2,
        expected_population_tasks=4,
        expected_contract_tasks=2,
        populations={sid: str(tmp_path / sid) for sid in declarations},
        lifecycle_inventory=life,
    )
    fingerprints = {sid: _fingerprint(sid).model_copy(update={"task_count": 2}) for sid in declarations}
    registry = {}
    for sid, fp in fingerprints.items():
        registry[sid] = seal_json(
            str(tmp_path / f"{sid}-fingerprint.json"), {"fingerprints": {sid: fp.model_dump(mode="json")}}
        ).model_dump(mode="json")
    index = seal_json(str(tmp_path / "registry.json"), {"sources": registry})
    parent = parent.model_copy(update={"pins": parent.pins.model_copy(update={"registry_index": index})})
    parent_ref = seal_json(str(tmp_path / "parent-plan.json"), parent.model_dump(mode="json", exclude={"policy_recut"}))
    declarations_ref = seal_json(str(tmp_path / "parent" / "declarations" / "declarations.json"), declarations)
    rows = [
        {
            "source_id": sid,
            "declaration": row,
            "inventory": {"retained_tasks": 2, "oracle_tasks": 0, "task_specs_sha256": "f" * 64},
            "oracle_tasks": 0,
        }
        for sid, row in declarations.items()
    ]
    census = seal_json(str(tmp_path / "parent" / "census" / "receipt.json"), {"sources": 2, "tasks": 4, "results": rows})
    inputs = seal_json(
        str(tmp_path / "identity-inputs.json"),
        {
            "plan": parent_ref.model_dump(mode="json"),
            "source_revision": parent.source_revision,
            "fingerprints": {sid: fp.model_dump(mode="json") for sid, fp in fingerprints.items()},
        },
    )
    identity = seal_json(
        str(tmp_path / "identity.json"),
        {
            "kind": "atlas-exact-mcqa-identity-receipt-v1",
            "inputs": inputs.model_dump(mode="json"),
            "sources": [canonical, copy],
            "measurement": {"left_rows": 2, "right_rows": 2, "known_shared_unique_lower_bound": 2},
        },
    )
    decision = recut.DuplicateDecision(
        source_id=copy,
        canonical_source_id=canonical,
        source_pin=recut.pin(declarations[copy]),
        canonical_pin=recut.pin(declarations[canonical]),
        claim=ExclusionClaim(
            reason=ExclusionReason.DUPLICATE_OF_SOURCE,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message="Measured exact duplicate; original canonical",
                uri=identity.uri,
                sha256=identity.sha256,
            ),
        ),
        ruling="fixture-approved-ruling",
    )
    data = {}
    for node in ("backend_validation", "contract_census", "corpus_assembly"):
        document = seal_json(str(tmp_path / f"{node}-receipt.json"), {"source_revision": parent.source_revision})
        data[node] = seal_json(
            str(tmp_path / "parent" / "graph" / f"{node}.json"),
            {
                "node": node,
                "release_id": parent.release_id,
                "receipt": document.model_dump(mode="json"),
                "proof": {"source_revision": parent.source_revision},
            },
        )
    cut = recut.PolicyRecut(
        parent=parent_ref,
        decision=decision,
        artifact_version="2026.11.30.0010",
        parent_declarations=declarations_ref,
        parent_census=census,
        frozen_catalog=declarations_ref,
        registry_index=index,
        data_graph=data,
        prior_panel_source_ids=(copy,),
    )
    reference = seal_json(str(tmp_path / "policy.json"), cut.model_dump(mode="json"))
    return reference, cut, parent, declarations


def test_policy_recut_conserves_payload_and_preserves_all_data_inputs(policy):
    ref, cut, parent, declarations = policy
    before = read_ref(cut.parent)
    document = recut.derive_document(ref)
    recut.validate_document(document)
    assert graph._plan_document_data(graph.ReleasePlan.model_validate(document)) == document
    assert read_ref(cut.parent) == before
    assert document["source_revision"] == parent.source_revision
    assert document["targets"] == list(parent.targets)
    assert document["expected_population_tasks"] == 2
    assert document["expected_source_count"] == 1
    assert document["expected_contract_tasks"] == parent.expected_contract_tasks
    assert document["catalog_target_load_id"] != parent.catalog_target_load_id
    assert document["curriculum_target_load_id"] != parent.curriculum_target_load_id
    assert document["release_root"] != parent.release_root
    assert recut.payload(ref) == {"Marin:fixture": declarations["Marin:fixture"]}
    census = recut.project_census(ref)
    assert (census["sources"], census["tasks"]) == (1, 2)
    assert census["results"][0]["declaration"] == declarations["Marin:fixture"]
    projected = recut.catalog_projection(ref)
    assert projected["Marin:copy"]["status"] == "Excluded"
    assert projected["Marin:copy"]["actor_census_input"] == declarations["Marin:copy"]["actor_census_input"]
    document["expected_population_tasks"] += 1
    with pytest.raises(ValueError, match="differs from its immutable"):
        recut.validate_document(document)


@pytest.mark.parametrize(
    "corruption", ["foreign-pin", "canonical-is-copy", "target-removal", "foreign-measurement", "missing-graph"]
)
def test_recut_refuses_foreign_or_incomplete_lineage(policy, tmp_path, corruption):
    _ref, cut, _parent, _declarations = policy
    raw = cut.model_dump(mode="json")
    if corruption == "foreign-pin":
        raw["decision"]["source_pin"]["dataset_revision"] = "foreign"
    elif corruption == "canonical-is-copy":
        raw["decision"]["canonical_source_id"] = raw["decision"]["source_id"]
    elif corruption == "target-removal":
        raw["decision"]["source_id"] = "Marin:fixture"
    elif corruption == "missing-graph":
        raw["data_graph"]["backend_validation"]["sha256"] = "0" * 64
    else:
        other = seal_json(str(tmp_path / "foreign-parent.json"), {"foreign": True})
        inputs = seal_json(str(tmp_path / "foreign-inputs.json"), {"plan": other.model_dump(mode="json")})
        evidence = read_ref(cut.decision.claim.evidence)
        evidence["inputs"] = inputs.model_dump(mode="json")
        changed = seal_json(str(tmp_path / "foreign-evidence.json"), evidence)
        raw["decision"]["claim"]["evidence"].update(uri=changed.uri, sha256=changed.sha256)
    invalid = seal_json(str(tmp_path / "invalid-policy.json"), raw)
    with pytest.raises(ValueError):
        recut.derive_document(invalid)


def test_policy_projection_and_preflight_never_read_post_cut_declarations(policy, monkeypatch):
    ref, cut, parent, declarations = policy
    plan = graph.ReleasePlan.model_validate(recut.derive_document(ref))

    def late_sources():
        raise AssertionError("post-cut declarations must not be read")

    monkeypatch.setattr(preflight_slices, "_declarations_document", late_sources)
    monkeypatch.setattr(snapshot_publication, "all_sources", late_sources)
    inputs = type("Inputs", (), {"policy_recut": ref, "expected_source_count": 1})()
    assert set(snapshot_publication.verify_current_declarations(inputs)) == {"Marin:fixture"}
    proof = preflight_slices.slice_runner("census", plan, preflight_slices.SliceSelection())()
    assert proof["source_count"] == 1 and proof["source_commands"] == 0
    pipeline = graph.release_graph(plan)
    assert pipeline.plan.source_revision == parent.source_revision
    assert pipeline.stages["corpus_assembly"].deps == (pipeline.plan_handle,)
    changed = deepcopy(declarations)
    changed["Marin:late"] = declarations["Marin:fixture"]
    with pytest.raises(ValueError, match="differs from its frozen execution"):
        recut.require_frozen_catalog(cut, changed)


def test_snapshot_publication_preserves_frozen_pins_and_rejects_late_declarations(policy):
    ref, _cut, parent, declarations = policy

    class LiveSource:
        def __init__(self, source_id):
            self.info = SimpleNamespace(id=source_id)

        @property
        def declaration(self):
            raise AssertionError("live declarations cannot change this publication")

    live = {sid: LiveSource(sid) for sid in [*declarations, "Marin:late"]}
    inputs = SimpleNamespace(policy_recut=ref, source_revision=parent.source_revision)
    sources = snapshot_publication.frozen_publication_sources(inputs, live)
    projected = {source.info.id: source.declaration.model_dump(mode="json") for source in sources}
    assert set(projected) == set(declarations)
    assert projected["Marin:fixture"] == declarations["Marin:fixture"]
    assert projected["Marin:copy"]["status"] == "Excluded"
    assert projected["Marin:copy"]["dataset_revision"] == declarations["Marin:copy"]["dataset_revision"]
    assert projected["Marin:copy"]["exclusion_claims"][0]["reason"] == "duplicate-of-source"
    del live["Marin:copy"]
    with pytest.raises(ValueError, match="cannot resolve their identity"):
        snapshot_publication.frozen_publication_sources(inputs, live)


def test_frozen_publication_preserves_unqualified_metadata_without_weakening_admission(policy, monkeypatch):
    ref, _cut, parent, _declarations = policy
    projection = recut.catalog_projection(ref)
    metadata = {key: value for key, value in projection["Marin:copy"].items() if key in SourceDeclaration.model_fields}
    metadata.update(
        id="Marin:metadata",
        dataset_id=None,
        dataset_revision=None,
        data_restriction="private_always",
        intended_use="eval",
    )
    expected = SourceDeclaration.model_validate(metadata).model_dump(mode="json")
    frozen = {**projection, metadata["id"]: metadata}
    monkeypatch.setattr(recut, "catalog_projection", lambda _ref: frozen)
    live = {sid: SimpleNamespace(info=SimpleNamespace(id=sid)) for sid in frozen}
    inputs = SimpleNamespace(policy_recut=ref, source_revision=parent.source_revision)
    sources = snapshot_publication.frozen_publication_sources(inputs, live)
    projected = {source.info.id: source.declaration for source in sources}
    assert type(projected[metadata["id"]]) is SourceDeclaration
    assert projected[metadata["id"]].model_dump(mode="json") == expected
    assert "current_release" not in expected and "within_source_dedup" not in expected
    assert expected["dataset_id"] is None and expected["dataset_revision"] is None
    assert expected["exclusion_claims"] == metadata["exclusion_claims"]
    assert type(projected["Marin:fixture"]) is QualifiedSourceDeclaration
    assert type(projected["Marin:copy"]) is QualifiedSourceDeclaration
    assert projected["Marin:copy"].model_dump(mode="json") == projection["Marin:copy"]
    frozen[metadata["id"]] = {**metadata, "status": "Available", "exclusion_claims": []}
    with pytest.raises(ValueError, match="current_release"):
        snapshot_publication.frozen_publication_sources(inputs, live)
    frozen[metadata["id"]] = {**metadata, "current_release": projection["Marin:copy"]["current_release"]}
    with pytest.raises(ValueError, match="within_source_dedup"):
        snapshot_publication.frozen_publication_sources(inputs, live)


def test_registry_archive_preserves_exact_frozen_bytes_without_a_host_read_path(tmp_path):
    from experiments.post_training.task_curation.release_stages.fingerprint_index import (  # noqa: PLC0415
        REGISTRY_INDEX_RELPATH,
    )

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    file = repo / REGISTRY_INDEX_RELPATH
    file.parent.mkdir(parents=True)
    raw = b'{"sources":{}}  \n'
    file.write_bytes(raw)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm", "Frozen index"],
        cwd=repo,
        check=True,
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    parent = {
        "source_revision": revision,
        "pins": {
            "registry_index": {"uri": "/nonexistent-original-host/index.json", "sha256": hashlib.sha256(raw).hexdigest()}
        },
    }
    reference = recut.stage_registry(parent, str(tmp_path / "regional"), repo)
    assert reference.sha256 == hashlib.sha256(raw).hexdigest()
    from pathlib import Path  # noqa: PLC0415

    assert Path(reference.uri).read_bytes() == raw
    parent["pins"]["registry_index"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="exact index digest"):
        recut.stage_registry(parent, str(tmp_path / "foreign"), repo)


def test_duplicate_decision_keeps_original_checks_and_cannot_hide_unavailable_evidence(policy):
    from experiments.post_training.task_curation.release_stages.atlas_drift import (  # noqa: PLC0415
        DriftEvidence,
        measure_drift,
    )
    from experiments.post_training.task_curation.release_stages.frozen_build import scoped_report  # noqa: PLC0415

    ref, cut, parent, declarations = policy
    evidence = DriftEvidence(
        census={},
        recipes={},
        current_revision=parent.source_revision,
        census_uri="https://example.test/missing",
        census_sha256="f" * 64,
        counts={
            sid: count_evidence(QualifiedSourceDeclaration.model_validate(row), 0, 0)
            for sid, row in declarations.items()
        },
    )
    before = measure_drift(declarations, evidence)
    report = scoped_report(recut.derive_document(ref), declarations, evidence)
    assert report.checks[:-1] == before.checks
    assert report.admitted_source_ids == before.admitted_source_ids
    assert report.checks[-1].source_id == cut.decision.source_id
    assert report.checks[-1].reason is ExclusionReason.DUPLICATE_OF_SOURCE
    assert report.checks[-1].evidence == cut.decision.claim.evidence
    assert report.blocked and before.blocked
    with pytest.raises(ValueError, match="UNAVAILABLE blocks build"):
        report.demotions()
