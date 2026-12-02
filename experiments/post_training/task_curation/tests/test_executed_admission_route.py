# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The executed-admission route verifies against its sealed census receipt."""

import hashlib
import json

import pytest
from pydantic import ValidationError

from experiments.post_training.task_curation.release_stages.census import static_build_route
from experiments.post_training.task_curation.release_stages.executed_admission_route import (
    ExecutedAdmissionRoute,
    build_executed_admission_route,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, seal_json

REVISION = "a" * 40
TREE = "b" * 40


def census_document(**overrides):
    census = {
        "census": {
            "source_id": "TaskTrove:swesmith-verifier-repaired-v5",
            "dataset_id": "open-athena/swesmith-verifier-repaired-v5-0bfcd894-taskspec-20261124g",
            "dataset_revision": "c" * 40,
            "measured_tasks": 7016,
            "task_count": 7016,
            "daytona_machine_slots": 7016,
            "daytona_execution_failures": 0,
            "daytona_count_basis": (
                "Coordinator ruling 2026-11-25 13:00 EST: declarative build contexts are acceptable "
                "for admission with execution evidence; the passing acceptance run built and executed "
                "its contexts through Daytona's declarative path without named snapshots."
            ),
            "classifier": (
                "calibration_inventory.task_blockers with actorless exemption; static_retention.STATIC_REASONS"
            ),
            **overrides,
        }
    }
    return census


def test_route_derives_the_declarative_route_from_a_clean_census_receipt(tmp_path, monkeypatch):
    document = census_document()
    receipt = tmp_path / "census-result.json"
    receipt.write_text(json.dumps(document))
    reference = ArtifactRef_of(receipt)
    route = build_executed_admission_route(
        source_id="TaskTrove:swesmith-verifier-repaired-v5",
        census_receipt=reference,
        census_document=document,
        producer_revision=REVISION,
        producer_tree_sha=TREE,
        acceptance_uri="iris://cw-us-east-02a/benfeuer/acceptance-swesmith-verifier-repaired-v5",
        acceptance_note="The controller no longer serves this job's live record (retention).",
    )
    assert route.docker_build_execution == "declarative"
    assert route.measured_tasks == 7016
    assert route.declarative_tasks == 7016
    assert route.dataset_id == document["census"]["dataset_id"]
    assert route.acceptance_uri.endswith("acceptance-swesmith-verifier-repaired-v5")
    assert route.census_receipt.sha256 == reference.sha256
    assert route.classification == document["census"]["classifier"]


def test_route_refuses_a_census_with_execution_failures(tmp_path):
    document = census_document(daytona_execution_failures=3)
    receipt = tmp_path / "census-result.json"
    receipt.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="clean declarative execution"):
        build_executed_admission_route(
            source_id="TaskTrove:swesmith-verifier-repaired-v5",
            census_receipt=ArtifactRef_of(receipt),
            census_document=document,
            producer_revision=REVISION,
            producer_tree_sha=TREE,
        )


def test_route_refuses_a_census_whose_basis_never_records_the_declarative_path(tmp_path):
    document = census_document(daytona_count_basis="measured from the staged population artifact")
    receipt = tmp_path / "census-result.json"
    receipt.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="declarative path"):
        build_executed_admission_route(
            source_id="TaskTrove:swesmith-verifier-repaired-v5",
            census_receipt=ArtifactRef_of(receipt),
            census_document=document,
            producer_revision=REVISION,
            producer_tree_sha=TREE,
        )


def test_route_accepts_a_revision_only_route_with_the_explicit_note():
    """Coordinator ruling 2026-12-02: revision-only with the tree-unavailable note."""
    route = ExecutedAdmissionRoute(
        source_id="TaskTrove:swesmith-verifier-repaired-v5",
        dataset_id="open-athena/swesmith-verifier-repaired-v5-0bfcd894-taskspec-20261124g",
        dataset_revision="c" * 40,
        census_receipt={"uri": "s3://bucket/census.json", "sha256": "d" * 64},
        producer_revision=REVISION,
        producer_tree_sha=None,
        tree_note="Tree unavailable; the byte-bound census receipt and the population binding carry the identity.",
        docker_build_execution="declarative",
        classification="staged_census declarative acceptance classification",
        measured_tasks=7016,
        declarative_tasks=7016,
    )
    assert route.producer_tree_sha is None
    assert route.tree_note


def test_route_refuses_a_silent_tree_omission():
    with pytest.raises(ValidationError, match="tree-unavailable note"):
        ExecutedAdmissionRoute(
            source_id="TaskTrove:swesmith-verifier-repaired-v5",
            dataset_id="open-athena/swesmith-verifier-repaired-v5-0bfcd894-taskspec-20261124g",
            dataset_revision="c" * 40,
            census_receipt={"uri": "s3://bucket/census.json", "sha256": "d" * 64},
            producer_revision=REVISION,
            producer_tree_sha=None,
            docker_build_execution="declarative",
            classification="staged_census declarative acceptance classification",
            measured_tasks=7016,
            declarative_tasks=7016,
        )


def test_route_model_rejects_a_non_sha256_producer_tree():
    with pytest.raises(ValidationError):
        ExecutedAdmissionRoute(
            source_id="TaskTrove:swesmith-verifier-repaired-v5",
            dataset_id="open-athena/swesmith-verifier-repaired-v5-0bfcd894-taskspec-20261124g",
            dataset_revision="c" * 40,
            census_receipt={"uri": "s3://bucket/census.json", "sha256": "d" * 64},
            producer_revision=REVISION,
            producer_tree_sha="not-a-tree",
            docker_build_execution="declarative",
            classification="staged_census declarative acceptance classification",
            measured_tasks=7016,
            declarative_tasks=7016,
        )


def ArtifactRef_of(path):
    raw = path.read_bytes()
    return ArtifactRef(uri=str(path), sha256=hashlib.sha256(raw).hexdigest())


def test_static_build_route_accepts_the_executed_admission_kind(tmp_path, monkeypatch):
    """static_build_route verifies the executed-admission route against the declaration."""
    declaration = {
        "id": "TaskTrove:swesmith-verifier-repaired-v5",
        "actor_census_input": {
            "dataset_id": "open-athena/swesmith-verifier-repaired-v5-0bfcd894-taskspec-20261124g",
            "dataset_revision": "c" * 40,
            "measured_tasks": 7016,
            "converter_version": "harbor-cohort-taskspec-v1",
            "converter_revision": REVISION,
        },
    }
    document = census_document()
    receipt = tmp_path / "census-result.json"
    receipt.write_text(json.dumps(document))
    route = build_executed_admission_route(
        source_id=declaration["id"],
        census_receipt=ArtifactRef_of(receipt),
        census_document=document,
        producer_revision=REVISION,
        producer_tree_sha=TREE,
    )
    root = tmp_path / "outputs"
    reference = seal_json(str(root / "routes" / "route.json"), route.model_dump(mode="json"))
    assert static_build_route(declaration, reference) == "declarative"


def test_static_build_route_refuses_a_foreign_population(tmp_path):
    declaration = {
        "id": "TaskTrove:swesmith-verifier-repaired-v5",
        "actor_census_input": {
            "dataset_id": "open-athena/another-release",
            "dataset_revision": "c" * 40,
            "measured_tasks": 7016,
        },
    }
    route = ExecutedAdmissionRoute(
        source_id=declaration["id"],
        dataset_id="open-athena/swesmith-verifier-repaired-v5-0bfcd894-taskspec-20261124g",
        dataset_revision="c" * 40,
        census_receipt={"uri": "s3://bucket/census.json", "sha256": "d" * 64},
        producer_revision=REVISION,
        producer_tree_sha=TREE,
        docker_build_execution="declarative",
        classification="staged_census declarative acceptance classification",
        measured_tasks=7016,
        declarative_tasks=7016,
    )
    summary_path = tmp_path / "route.json"
    summary_path.write_text(json.dumps(route.model_dump(mode="json")))
    with pytest.raises(ValueError, match="population differs"):
        static_build_route(declaration, ArtifactRef_of(summary_path))
