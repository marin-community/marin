# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The census-inputs derivation binds build routes from the sealed routes manifest."""

import json

import pytest

from experiments.post_training.task_curation.release_stages.executed_admission_routes import (
    NO_DOCKER_BUILD_NOTE,
    ROUTES_MANIFEST_KIND,
    read_routes_manifest,
)
from experiments.post_training.task_curation.release_stages.graph import _seal_census_inputs
from experiments.post_training.task_curation.release_stages.manifest import seal_json
from experiments.post_training.task_curation.tests.test_executed_admission_routes import (
    DATASET,
    DATASET_REVISION,
    REVISION,
    SOURCE,
    TREE,
    bound,
    comparison_document,
    declaration,
    grading_document,
)


def route_document(tmp_path):
    """A minimal executed-admission route summary that verifies for the declaration."""
    comparison = bound(tmp_path, "comparison.json", comparison_document())
    return seal_json(
        str(tmp_path / "route.json"),
        {
            "kind": "atlas-static-route-executed-admission-v1",
            "source_id": SOURCE,
            "dataset_id": DATASET,
            "dataset_revision": DATASET_REVISION,
            "census_receipt": bound(tmp_path, "grading.json", grading_document()).model_dump(mode="json"),
            "producer_revision": REVISION,
            "producer_tree_sha": TREE,
            "docker_build_execution": "declarative",
            "classification": "fixture classification",
            "measured_tasks": 9008,
            "declarative_tasks": 9008,
            "acceptance_uri": comparison.uri,
            "acceptance_note": "fixture provenance pointer",
        },
    )


def manifest_document(tmp_path, sources, name="routes-manifest.json"):
    return seal_json(
        str(tmp_path / name),
        {"kind": ROUTES_MANIFEST_KIND, "sources": sources},
    )


def docker_counts(environment=0, grader=0):
    return {"environment_requirements": environment, "grader_environment": grader}


def sealed_census_inputs(tmp_path, declarations, reference, revision="a" * 40):
    return _seal_census_inputs(
        declarations=declarations,
        populations={source_id: f"s3://bucket/populations/{len(source_id)}" for source_id in declarations},
        release_root=str(tmp_path / "release"),
        source_revision=revision,
        executed_admission_routes=reference,
    )


def test_manifest_reader_requires_a_route_for_docker_carrying_sources(tmp_path):
    route = route_document(tmp_path)
    reference = manifest_document(
        tmp_path,
        {SOURCE: {"docker_build_tasks": docker_counts(grader=9213), "route": route.model_dump(mode="json")}},
    )
    sources = read_routes_manifest(reference)
    assert sources[SOURCE]["route"]["sha256"] == route.sha256


def zero_docker_entry():
    return {"docker_build_tasks": docker_counts(), "note": NO_DOCKER_BUILD_NOTE}


def test_manifest_reader_requires_the_no_docker_note_for_zero_docker_sources(tmp_path):
    reference = manifest_document(tmp_path, {SOURCE: zero_docker_entry()})
    assert read_routes_manifest(reference)[SOURCE]["note"] == NO_DOCKER_BUILD_NOTE
    missing_note = manifest_document(
        tmp_path, {SOURCE: {"docker_build_tasks": docker_counts()}}, name="missing-note.json"
    )
    with pytest.raises(ValueError, match="no-docker note"):
        read_routes_manifest(missing_note)


def test_manifest_reader_refuses_a_docker_source_without_a_route(tmp_path):
    reference = manifest_document(
        tmp_path, {SOURCE: {"docker_build_tasks": docker_counts(grader=9213), "note": "whatever"}}
    )
    with pytest.raises(ValueError, match="lacks its executed-admission route"):
        read_routes_manifest(reference)


def test_manifest_reader_refuses_missing_docker_counts(tmp_path):
    reference = manifest_document(tmp_path, {SOURCE: {"note": NO_DOCKER_BUILD_NOTE}})
    with pytest.raises(ValueError, match=r"lacks its measured .* count"):
        read_routes_manifest(reference)


def test_census_inputs_bind_a_manifest_route_for_a_source_without_its_own_binding(tmp_path):
    route = route_document(tmp_path)
    reference = manifest_document(
        tmp_path, {SOURCE: {"docker_build_tasks": docker_counts(grader=9008), "route": route.model_dump(mode="json")}}
    )
    sealed_census_inputs(tmp_path, {SOURCE: declaration()}, reference)
    document = json.loads((tmp_path / "release" / "census-inputs.json").read_text())
    assert document["rows"][0]["build_route"]["sha256"] == route.sha256


def test_census_inputs_prefer_the_manifest_route_over_a_stale_static_binding(tmp_path):
    """A static binding whose summary predates the strictness emits no route; the manifest corrects it."""
    route = route_document(tmp_path)
    reference = manifest_document(
        tmp_path, {SOURCE: {"docker_build_tasks": docker_counts(grader=9008), "route": route.model_dump(mode="json")}}
    )
    dec = declaration()
    dec["no_oracle_static_retention"] = {
        "source_id": SOURCE,
        "oracle_filter": {"sha256": "0" * 64, "uri": "s3://bucket/stale/oracle-filter.json"},
    }
    sealed_census_inputs(tmp_path, {SOURCE: dec}, reference)
    document = json.loads((tmp_path / "release" / "census-inputs.json").read_text())
    assert document["rows"][0]["build_route"]["sha256"] == route.sha256


def test_census_inputs_emit_no_route_for_a_zero_docker_manifest_entry(tmp_path):
    reference = manifest_document(tmp_path, {SOURCE: zero_docker_entry()})
    sealed_census_inputs(tmp_path, {SOURCE: declaration()}, reference)
    document = json.loads((tmp_path / "release" / "census-inputs.json").read_text())
    assert "build_route" not in document["rows"][0]


def test_census_inputs_refuse_a_manifest_route_for_another_source(tmp_path):
    route = route_document(tmp_path)
    reference = manifest_document(
        tmp_path, {SOURCE: {"docker_build_tasks": docker_counts(grader=9008), "route": route.model_dump(mode="json")}}
    )
    other = declaration()
    other["id"] = "TaskTrove:another-source"
    with pytest.raises(ValueError):
        sealed_census_inputs(tmp_path, {SOURCE: other}, reference)


def test_census_inputs_refuse_a_manifest_naming_undeclared_sources(tmp_path):
    route = route_document(tmp_path)
    reference = manifest_document(
        tmp_path,
        {SOURCE: {"docker_build_tasks": docker_counts(grader=9008), "route": route.model_dump(mode="json")}},
    )
    with pytest.raises(ValueError, match="names undeclared sources"):
        sealed_census_inputs(tmp_path, {}, reference)
