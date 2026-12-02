# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The swesmith-only census inputs carry the executed-admission route in build_route."""


import pytest

from experiments.post_training.task_curation.release_stages.census import CensusSourceRow
from experiments.post_training.task_curation.release_stages.executed_admission_route import (
    build_executed_admission_route,
)
from experiments.post_training.task_curation.release_stages.manifest import read_ref, seal_json
from experiments.post_training.task_curation.release_stages.swesmith_census_inputs import (
    build_route_from_census_receipt,
    write_census_inputs,
)

REVISION = "a" * 40
TREE = "b" * 40
SOURCE = "TaskTrove:swesmith-verifier-repaired-v5"


def census_document():
    return {
        "census": {
            "source_id": SOURCE,
            "dataset_id": "open-athena/swesmith-verifier-repaired-v5-0bfcd894-taskspec-20261124g",
            "dataset_revision": "c" * 40,
            "measured_tasks": 7016,
            "task_count": 7016,
            "daytona_machine_slots": 7016,
            "daytona_execution_failures": 0,
            "daytona_count_basis": (
                "the passing acceptance run built and executed its contexts through the declarative path"
            ),
        }
    }


def sealed_census(tmp_path, monkeypatch):
    return seal_json(str(tmp_path / "census-result.json"), census_document())


def inputs_document(producer):
    return {
        "kind": "atlas-census-inputs-v1",
        "sources": [],
        "producer": producer,
    }


def test_build_route_sources_its_pins_from_the_bound_inputs_document(tmp_path, monkeypatch):
    receipt = sealed_census(tmp_path, monkeypatch)
    route = build_route_from_census_receipt(
        source_id=SOURCE,
        census_receipt=receipt,
        inputs_document=inputs_document({"revision": REVISION, "tree_sha": TREE}),
        acceptance_uri="iris://cw-us-east-02a/benfeuer/acceptance-swesmith-verifier-repaired-v5",
        acceptance_note="controller retention",
    )
    assert route.producer_revision == REVISION
    assert route.producer_tree_sha == TREE
    assert route.docker_build_execution == "declarative"


def test_build_route_without_a_recorded_tree_carries_the_explicit_note(tmp_path, monkeypatch):
    """Coordinator ruling 2026-12-02: revision-only with the explicit tree-unavailable note."""
    receipt = sealed_census(tmp_path, monkeypatch)
    route = build_route_from_census_receipt(
        source_id=SOURCE,
        census_receipt=receipt,
        inputs_document=inputs_document({"revision": REVISION}),
        acceptance_uri="iris://cw-us-east-02a/benfeuer/acceptance-swesmith-verifier-repaired-v5",
        acceptance_note="controller retention",
    )
    assert route.producer_tree_sha is None
    assert "Tree unavailable" in route.tree_note


def test_build_route_refuses_a_missing_producer_revision(tmp_path, monkeypatch):
    receipt = sealed_census(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="producer revision"):
        build_route_from_census_receipt(
            source_id=SOURCE,
            census_receipt=receipt,
            inputs_document=inputs_document({}),
            acceptance_uri="iris://cw-us-east-02a/benfeuer/acceptance-swesmith-verifier-repaired-v5",
            acceptance_note="controller retention",
        )


def test_write_census_inputs_carries_the_route_in_build_route(tmp_path, monkeypatch):
    receipt = sealed_census(tmp_path, monkeypatch)
    route = build_executed_admission_route(
        source_id=SOURCE,
        census_receipt=receipt,
        census_document=census_document(),
        producer_revision=REVISION,
        producer_tree_sha=TREE,
        acceptance_uri="iris://cw-us-east-02a/benfeuer/acceptance-swesmith-verifier-repaired-v5",
        acceptance_note="controller retention",
    )
    route_reference = sealed_census(tmp_path, monkeypatch)
    declaration = {
        "id": SOURCE,
        "actor_census_input": {
            "dataset_id": route.dataset_id,
            "dataset_revision": route.dataset_revision,
            "measured_tasks": route.measured_tasks,
        },
    }
    reference = write_census_inputs(
        source_id=SOURCE,
        declaration=declaration,
        population_path="s3://bucket/population/",
        route=route,
        route_reference=route_reference,
        root=str(tmp_path / "outputs"),
    )
    document = read_ref(reference)
    row = CensusSourceRow(**document["sources"][0])
    assert row.source_id == SOURCE
    assert row.build_route is not None
    assert row.build_route["sha256"] == route_reference.sha256
    assert document["executed_admission_route"]["kind"] == "atlas-static-route-executed-admission-v1"
