# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The executed-admission route binds a source's sealed execution receipts."""

import hashlib
import json

import pytest

from experiments.post_training.task_curation.release_stages.census import static_build_route
from experiments.post_training.task_curation.release_stages.executed_admission_routes import (
    build_route_from_grading_receipt,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, seal_json

REVISION = "18f12fc4b399afa84d7a39a0fdb05eeb67e7d4ba"
TREE = "0cc84dcf1d0c0588fb2aa3fc956347c26ca89cd9"
SOURCE = "TaskTrove:laion__nemotron-gym-instruction-following-structured-v3"
DATASET = "open-athena/task-trove-laion-nemotron-gym-instruction-following-str-b2730ff5-retained-20261116-v1"
DATASET_REVISION = "d0d371fe41dc5205773179b6b48ece808dff1a1b"
REASON = "The typed grader reads the declared submitted answer or captured files in its own environment"


def grading_document(measured=9008, input_overrides=None, evidence_overrides=None, **overrides):
    input_block = {
        "dataset_id": DATASET,
        "dataset_revision": DATASET_REVISION,
        "measured_tasks": measured,
        "task_specs_sha256": "7" * 64,
    }
    if input_overrides:
        input_block.update(input_overrides)
    evidence = {
        "assessed_tasks": measured,
        "status_counts": {"matched": measured},
        "reason_counts": {REASON: measured},
        "declared_counts": {"separate": measured},
        "required_counts": {"separate": measured},
    }
    if evidence_overrides:
        evidence.update(evidence_overrides)
    document = {
        "source_id": SOURCE,
        "input": input_block,
        "evidence": evidence,
    }
    document.update(overrides)
    return document


def qualification_index(state="MATCHED", **overrides):
    entry = {
        "state": state,
        "definition": {"revision": REVISION, "tree_sha": TREE},
        "current_input": {
            "dataset_id": DATASET,
            "dataset_revision": DATASET_REVISION,
            "measured_tasks": 9008,
        },
    }
    entry.update(overrides)
    return {"kind": "atlas-definition-qualification-index-v1", "qualified": {SOURCE: entry}}


def comparison_document(state="MATCHED", **overrides):
    comparison = {
        "source_id": SOURCE,
        "state": state,
        "current_definition": {"revision": REVISION, "tree_sha": TREE},
    }
    comparison.update(overrides)
    return {"comparison": comparison}


def probe_document(tasks=32):
    return {
        "execution": "executed",
        "source_id": SOURCE,
        "tasks": [
            {"task_id": f"task-{index}", "state": "passed", "observations": {"blockers": []}} for index in range(tasks)
        ],
    }


def comparison_with_probe(tmp_path, comparison):
    probe = bound(tmp_path, "current-static.json", probe_document())
    document = dict(comparison)
    document["current_probe"] = probe.model_dump(mode="json")
    return bound(tmp_path, "comparison.json", document)


def declaration(measured=9008):
    return {
        "id": SOURCE,
        "actor_census_input": {
            "dataset_id": DATASET,
            "dataset_revision": DATASET_REVISION,
            "measured_tasks": measured,
        },
    }


def ArtifactRef_of(payload):
    raw = json.dumps(payload, sort_keys=True).encode()
    return ArtifactRef(uri="s3://bucket/evidence.json", sha256=hashlib.sha256(raw).hexdigest())


def bound(tmp_path, name, payload):
    path = tmp_path / name
    path.write_text(json.dumps(payload))
    raw = path.read_bytes()
    return ArtifactRef(uri=str(path), sha256=hashlib.sha256(raw).hexdigest())


def test_route_binds_the_sealed_execution_receipts(tmp_path):
    grading = bound(tmp_path, "grading.json", grading_document())
    index = bound(tmp_path, "index.json", qualification_index())
    comparison = comparison_with_probe(tmp_path, comparison_document())
    route = build_route_from_grading_receipt(
        source_id=SOURCE,
        grading_receipt=grading,
        qualification_index=index,
        comparison_receipt=comparison,
        declaration=declaration(),
    )
    assert route.producer_revision == REVISION
    assert route.producer_tree_sha == TREE
    assert route.tree_note is None
    assert route.docker_build_execution == "declarative"
    assert route.measured_tasks == 9008
    assert route.census_receipt.sha256 == grading.sha256
    assert route.acceptance_uri == comparison.uri
    assert "MATCHED" in route.acceptance_note
    assert route.classification == REASON


def test_route_refuses_a_grading_receipt_for_another_population(tmp_path):
    grading = bound(
        tmp_path, "grading.json", grading_document(input_overrides={"dataset_id": "open-athena/another-release"})
    )
    index = bound(tmp_path, "index.json", qualification_index())
    comparison = bound(tmp_path, "comparison.json", comparison_document())
    with pytest.raises(ValueError, match="population differs"):
        build_route_from_grading_receipt(
            source_id=SOURCE,
            grading_receipt=grading,
            qualification_index=index,
            comparison_receipt=comparison,
            declaration=declaration(),
        )


def test_route_refuses_a_partially_matched_execution(tmp_path):
    grading = bound(
        tmp_path,
        "grading.json",
        grading_document(
            evidence_overrides={
                "assessed_tasks": 9008,
                "status_counts": {"matched": 9000, "failed": 8},
                "reason_counts": {REASON: 9000},
            }
        ),
    )
    index = bound(tmp_path, "index.json", qualification_index())
    comparison = bound(tmp_path, "comparison.json", comparison_document())
    with pytest.raises(ValueError, match="fully matched"):
        build_route_from_grading_receipt(
            source_id=SOURCE,
            grading_receipt=grading,
            qualification_index=index,
            comparison_receipt=comparison,
            declaration=declaration(),
        )


def test_route_refuses_undeclared_required_artifacts(tmp_path):
    grading = bound(
        tmp_path,
        "grading.json",
        grading_document(
            evidence_overrides={
                "declared_counts": {"separate": 9000},
                "required_counts": {"separate": 9008},
            }
        ),
    )
    index = bound(tmp_path, "index.json", qualification_index())
    comparison = bound(tmp_path, "comparison.json", comparison_document())
    with pytest.raises(ValueError, match="required artifact"):
        build_route_from_grading_receipt(
            source_id=SOURCE,
            grading_receipt=grading,
            qualification_index=index,
            comparison_receipt=comparison,
            declaration=declaration(),
        )


def test_route_refuses_a_mixed_classification(tmp_path):
    grading = bound(
        tmp_path,
        "grading.json",
        grading_document(
            evidence_overrides={
                "reason_counts": {REASON: 9000, "another reason": 8},
            }
        ),
    )
    index = bound(tmp_path, "index.json", qualification_index())
    comparison = bound(tmp_path, "comparison.json", comparison_document())
    with pytest.raises(ValueError, match="one classification"):
        build_route_from_grading_receipt(
            source_id=SOURCE,
            grading_receipt=grading,
            qualification_index=index,
            comparison_receipt=comparison,
            declaration=declaration(),
        )


def test_route_refuses_a_source_the_qualification_index_does_not_carry(tmp_path):
    grading = bound(tmp_path, "grading.json", grading_document())
    index = bound(tmp_path, "index.json", {"kind": "atlas-definition-qualification-index-v1", "qualified": {}})
    comparison = bound(tmp_path, "comparison.json", comparison_document())
    with pytest.raises(ValueError, match="does not carry"):
        build_route_from_grading_receipt(
            source_id=SOURCE,
            grading_receipt=grading,
            qualification_index=index,
            comparison_receipt=comparison,
            declaration=declaration(),
        )


def test_route_refuses_an_unmatched_qualification_state(tmp_path):
    grading = bound(tmp_path, "grading.json", grading_document())
    index = bound(tmp_path, "index.json", qualification_index(state="DRIFTED"))
    comparison = bound(tmp_path, "comparison.json", comparison_document())
    with pytest.raises(ValueError, match="not MATCHED"):
        build_route_from_grading_receipt(
            source_id=SOURCE,
            grading_receipt=grading,
            qualification_index=index,
            comparison_receipt=comparison,
            declaration=declaration(),
        )


def test_route_refuses_a_comparison_from_another_definition(tmp_path):
    grading = bound(tmp_path, "grading.json", grading_document())
    index = bound(tmp_path, "index.json", qualification_index())
    comparison = bound(
        tmp_path,
        "comparison.json",
        comparison_document(current_definition={"revision": "f" * 40, "tree_sha": "e" * 40}),
    )
    with pytest.raises(ValueError, match="differs from the qualification index"):
        build_route_from_grading_receipt(
            source_id=SOURCE,
            grading_receipt=grading,
            qualification_index=index,
            comparison_receipt=comparison,
            declaration=declaration(),
        )


def test_route_verifies_against_the_declaration_through_static_build_route(tmp_path, monkeypatch):
    grading = bound(tmp_path, "grading.json", grading_document())
    index = bound(tmp_path, "index.json", qualification_index())
    comparison = comparison_with_probe(tmp_path, comparison_document())
    route = build_route_from_grading_receipt(
        source_id=SOURCE,
        grading_receipt=grading,
        qualification_index=index,
        comparison_receipt=comparison,
        declaration=declaration(),
    )
    reference = seal_json(str(tmp_path / "route.json"), route.model_dump(mode="json"))
    assert static_build_route(declaration(), reference) == "declarative"
