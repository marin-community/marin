# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A measured metadata continuation preserves frozen populations and fails closed on gaps."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from experiments.post_training.task_curation.release_stages import metadata_continuation as continuation
from experiments.post_training.task_curation.release_stages import policy_recut, preflight_slices
from experiments.post_training.task_curation.release_stages.manifest import read_ref, seal_json
from experiments.post_training.task_curation.tests.release_graph_fixtures import fixture_plan


@pytest.mark.parametrize("node", ["identity_backend_compose", "identity_review_binding"])
def test_continuation_preflight_binds_actual_projection_without_fresh_backend(tmp_path, monkeypatch, node):
    reference = seal_json(str(tmp_path / "continuation.json"), {"sealed": "continuation"})
    plan = fixture_plan(policy_recut=reference)
    monkeypatch.setattr(
        policy_recut, "verified", lambda ref: SimpleNamespace(cut=SimpleNamespace(continuation=reference))
    )
    config = {"continuation": reference.model_dump(mode="json"), "node": node}
    monkeypatch.setattr(preflight_slices, "graph_stage_config", lambda plan, stage: config)

    def forbidden_backend(*args):
        raise AssertionError("The continuation must use its sealed base, not a nonexistent fresh backend stage")

    monkeypatch.setattr(preflight_slices, "_graph_receipt_receipt", forbidden_backend)
    inputs = preflight_slices.slice_inputs(node, plan, preflight_slices.SliceSelection())
    assert inputs["identity_inputs"] == config
    assert "fresh_backend_receipt" not in inputs
    assert preflight_slices.module_path(node, inputs=inputs).endswith("/metadata_continuation.py")
    config["node"] = "identity_review_binding" if node == "identity_backend_compose" else "identity_backend_compose"
    with pytest.raises(ValueError, match="differs from the frozen continuation"):
        preflight_slices.slice_inputs(node, plan, preflight_slices.SliceSelection())


def test_ordinary_identity_preflight_still_requires_fresh_backend(monkeypatch):
    monkeypatch.setattr(preflight_slices, "graph_stage_config", lambda plan, stage: {})

    def missing_backend(plan, node):
        assert node == "backend_validation"
        raise ValueError("backend has not run")

    monkeypatch.setattr(preflight_slices, "_graph_receipt_receipt", missing_backend)
    with pytest.raises(ValueError, match="backend has not run"):
        preflight_slices.slice_inputs("identity_backend_compose", fixture_plan(), preflight_slices.SliceSelection())


@pytest.fixture
def measured_cut(tmp_path):
    plan = seal_json(str(tmp_path / "plan.json"), {"source_revision": "a" * 40, "targets": ["fresh"]})
    original = {
        "source_id": "measured",
        "declaration": {"id": "measured", "task_count": 424},
        "result_ref": {"uri": "old", "sha256": "0" * 64},
    }
    backend = {"source_id": "measured", "task_count": 424}
    inputs = seal_json(
        str(tmp_path / "inputs.json"),
        {
            "plan": plan.model_dump(mode="json"),
            "source_revision": "a" * 40,
            "producer_revision": "b" * 40,
            "producer_tree_sha": "c" * 40,
            "census": {},
            "backend": {},
            "sources": [
                {
                    "source_id": "measured",
                    "declaration": original["declaration"],
                    "census_result": original,
                    "backend": backend,
                },
                {"source_id": "missing"},
            ],
        },
    )
    audit = seal_json(
        str(tmp_path / "audit.json"),
        {"route": {"uri": "route", "sha256": "1" * 64}, "docker_build_execution": "declarative"},
    )
    result = {
        **original,
        "prior_result_ref": original["result_ref"],
        "static_audit": audit.model_dump(mode="json"),
        "static_blocked_tasks": 0,
    }
    result.pop("result_ref")
    result_ref = seal_json(str(tmp_path / "result.json"), result)
    measured = {
        "source_id": "measured",
        "state": "MEASURED",
        "census_result": {**result, "result_ref": result_ref.model_dump(mode="json")},
        "backend": backend,
        "superseded_backend": backend,
        "route": {"uri": "route", "sha256": "1" * 64},
        "docker_build_execution": "declarative",
    }
    receipt = seal_json(
        str(tmp_path / "correction.json"),
        {
            "kind": "atlas-census-route-correction-v1",
            "inputs": inputs.model_dump(mode="json"),
            "plan": plan.model_dump(mode="json"),
            "producer_revision": "b" * 40,
            "producer_tree_sha": "c" * 40,
            "census": {},
            "backend": {},
            "results": [measured, {"source_id": "missing", "state": "UNAVAILABLE"}],
            "unavailable": {"missing": "build-route-unrecorded"},
        },
    )
    manifest = {
        "base_plan": plan.model_dump(mode="json"),
        "correction": receipt.model_dump(mode="json"),
        "qc_index": plan.model_dump(mode="json"),
        "pending": [
            {
                "id": "missing",
                "display_name": "Missing route",
                "status": "Pending",
                "stage": "Measurements pending",
                "owner": "pending-sweep",
                "pending_claims": [
                    {
                        "reason": "build-route-unrecorded",
                        "evidence": {
                            "kind": "receipt",
                            "message": "No sealed build route",
                            **receipt.model_dump(mode="json"),
                        },
                    }
                ],
            }
        ],
        "ruling": "explicit fixture ruling",
        "expected_current_curriculum_load_id": "d" * 32,
    }
    return original, manifest


def test_measured_route_replaces_zero_projection_and_preserves_old_evidence(measured_cut, tmp_path):
    original, manifest = measured_cut
    reference = seal_json(str(tmp_path / "manifest.json"), manifest)
    before = deepcopy(original)
    rows = continuation.corrected_census(reference, [original])
    assert rows[0]["static_blocked_tasks"] == 0
    assert rows[0]["declaration"]["task_count"] == 424
    assert rows[0]["prior_result_ref"] == original["result_ref"]
    assert original == before
    projected = continuation.pending_projection(reference, {"missing": {"status": "Available", "task_count": 9}})
    assert projected["missing"]["status"] == "Pending"
    assert projected["missing"]["task_count"] == 9
    assert continuation.pending_ids(reference) == {"missing"}


def test_unavailable_route_cannot_enter_payload_without_explicit_pending_decision(measured_cut, tmp_path):
    _, manifest = measured_cut
    manifest["pending"] = []
    reference = seal_json(str(tmp_path / "manifest.json"), manifest)
    with pytest.raises(ValueError, match="Every unavailable"):
        continuation.verified(reference)


def test_correction_cannot_replace_a_foreign_population(measured_cut, tmp_path):
    _, manifest = measured_cut
    receipt = read_ref(continuation.ArtifactRef.model_validate(manifest["correction"]))
    receipt["results"][0]["backend"]["task_count"] += 1
    changed = seal_json(str(tmp_path / "foreign-correction.json"), receipt)
    manifest["correction"] = changed.model_dump(mode="json")
    manifest["pending"][0]["pending_claims"][0]["evidence"].update(changed.model_dump(mode="json"))
    reference = seal_json(str(tmp_path / "manifest.json"), manifest)
    with pytest.raises(ValueError, match="changed frozen population"):
        continuation.verified(reference)


def test_payload_source_growth_does_not_repeat_remote_continuation_verification(monkeypatch):
    calls = []
    reference = continuation.ArtifactRef(uri="sealed-continuation", sha256="a" * 64)
    declarations = {str(index): {"id": str(index)} for index in range(100)}
    monkeypatch.setattr(
        policy_recut,
        "verified",
        lambda _: SimpleNamespace(
            declarations=declarations,
            cut=SimpleNamespace(decision=SimpleNamespace(source_id="99"), continuation=reference),
        ),
    )

    def remote_pending(ref):
        calls.append(ref)
        return {"98"}

    monkeypatch.setattr(continuation, "pending_ids", remote_pending)
    selected = policy_recut.payload(reference)
    assert set(selected) == set(declarations) - {"98", "99"}
    assert calls == [reference]
