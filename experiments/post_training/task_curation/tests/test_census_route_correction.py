# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A frozen declarative admission must not become a zero-retention census."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from finestore.rl.curation import NoOracleStaticRetentionEvidence, SourceOrigin, source_display_name
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.models import DockerBuildContext, DockerBuildExecution
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.backend_capabilities import production_matrix, source_map
from experiments.post_training.task_curation.release_stages import census
from experiments.post_training.task_curation.release_stages import census_route_correction as correction
from experiments.post_training.task_curation.release_stages.census_route_correction import control_build_route
from experiments.post_training.task_curation.release_stages.reverification import compare_definitions
from experiments.post_training.task_curation.static_retention import NO_ORACLE_POLICY
from experiments.post_training.task_curation.tests.test_backend_capabilities import (
    RUNTIME,
    _survey_with_source,
    _unit_checkers,
)
from experiments.post_training.task_curation.tests.test_release_census_corpus import (
    _declaration_at,
    _population_at,
    _seal_json,
    _task_spec,
)
from experiments.post_training.task_curation.tests.test_reverification import probes

JEST = "TaskTrove:laion__exp_rpt_stack-jest-v5"


def declarative_task(task_id):
    task = _task_spec(task_id)
    build = DockerBuildContext(files=(inline_resource("Dockerfile", b"FROM ubuntu:24.04@sha256:" + b"a" * 64 + b"\n"),))
    return task.model_copy(
        update={
            "grader": task.grader.model_copy(
                update={
                    "environment": task.grader.environment.model_copy(
                        update={"docker_image": None, "docker_build": build}
                    )
                }
            )
        }
    )


def test_jest_424_declarative_tasks_remain_available_under_the_sealed_route(tmp_path, monkeypatch):
    tasks = [declarative_task(f"jest-{index}") for index in range(424)]
    population, digest = _population_at(tmp_path, JEST, tasks)
    declaration = _declaration_at(tmp_path, digest, measured_tasks=424).model_copy(
        update={
            "id": JEST,
            "display_name": source_display_name(JEST),
            "origin": SourceOrigin.TASKTROVE,
            "upstream_dataset": JEST.split(":", 1)[1],
            "upstream_name": JEST.split(":", 1)[1],
        }
    )
    evidence = NoOracleStaticRetentionEvidence(
        source_id=JEST,
        source_release=declaration.current_release,
        current_input=declaration.actor_census_input,
        intended_use="train",
        retained_cohort={"uri": "memory://cohort", "sha256": "6" * 64},
        retained_count=424,
        static_retained_count=424,
        exclusion_counts={},
        oracle_filter={"uri": "memory://filter", "sha256": "5" * 64},
        policy_sha256=NO_ORACLE_POLICY.sha256,
    )
    declaration = declaration.model_copy(
        update={
            "no_oracle_static_retention": evidence,
            "no_oracle_executability_policy": NO_ORACLE_POLICY,
        }
    )
    route = _seal_json(
        tmp_path,
        "route.json",
        {
            "source": {
                "source_id": JEST,
                "source_release": declaration.current_release.model_dump(mode="json"),
                "current_input": declaration.actor_census_input.model_dump(mode="json"),
                "input_cohort_sha256": "6" * 64,
                "intended_use": "train",
                "policy": NO_ORACLE_POLICY.model_dump(mode="json"),
            },
            "oracle_filter_sha256": "5" * 64,
            "static_retained_count": 424,
            "docker_build_execution": "declarative",
        },
    )
    row = census.CensusSourceRow(JEST, declaration.model_dump(mode="json"), population.path, route)
    source = SimpleNamespace(info=SimpleNamespace(id=JEST, oracle_filtration=None), declaration=declaration)
    result = census.measure_source(
        row, str(tmp_path / "census"), "a" * 40, str(tmp_path) + "/", sources_fn=lambda: {JEST: source}
    )
    assert result["static_blocked_tasks"] == 0
    assert result["static_reason_counts"] == {}
    assert result["declaration"]["status"] == "Available"
    assert result["inventory"]["retained_tasks"] == 424
    old_audit = _seal_json(
        tmp_path,
        "old-zero-audit.json",
        {
            "source_id": JEST,
            "input": declaration.actor_census_input.model_dump(mode="json"),
            "scanned_task_specs_sha256": result["inventory"]["scanned_task_specs_sha256"],
            "unique_static_blocked_tasks": 424,
            "docker_build_execution": "reject",
        },
    )
    before = StoragePath(old_audit.uri).read_bytes()
    old = {key: value for key, value in result.items() if key != "result_ref"}
    old.update(
        static_audit=old_audit.model_dump(mode="json"),
        static_blocked_tasks=424,
        static_reason_counts={"task_spec_unresolved_build": 424},
    )
    old["result_ref"] = _seal_json(tmp_path, "old-census.json", old).model_dump(mode="json")
    checkers = _unit_checkers()
    digests = {
        f"{index}:{part.name}": file_sha256(part)
        for index, part in enumerate(sorted((StoragePath(population.specs_output_dir) / "*.parquet").glob(), key=str))
    }
    backend = source_map(
        JEST,
        census.population_documents(population),
        production_matrix(checkers),
        checkers,
        digests,
        {"agent": RUNTIME, "grader": RUNTIME},
    )
    monkeypatch.setattr(correction, "production_checkers", lambda: checkers)
    fixed = correction.corrected_source(
        correction.SourceRouteCorrection(
            source_id=JEST,
            declaration=declaration.model_dump(mode="json"),
            census_result=old,
            backend=backend,
            static_route=route,
        ),
        _survey_with_source(backend, checkers),
        str(tmp_path / "corrected"),
    )
    assert fixed["state"] == "MEASURED" and fixed["tasks"] == 424
    assert fixed["census_result"]["static_blocked_tasks"] == 0
    assert fixed["census_result"]["prior_result_ref"] == old["result_ref"]
    assert StoragePath(old_audit.uri).read_bytes() == before


def test_a_build_without_a_recorded_route_is_unavailable_instead_of_zero_retained():
    task = declarative_task("unrecorded")
    with pytest.raises(ValueError, match="Build route unrecorded"):
        census.static_task_blockers(task, None)
    assert "task_spec_unresolved_build" in census.static_task_blockers(task, DockerBuildExecution.REJECT)
    assert census.static_task_blockers(task, DockerBuildExecution.DECLARATIVE) == set()


def test_backend_survey_preserves_the_qualified_declarative_grader_route():
    task = declarative_task("grader-build")
    document = task.model_dump(mode="json")
    checkers = _unit_checkers()
    defaults = {"agent": RUNTIME, "grader": RUNTIME}
    before = source_map(JEST, [document], production_matrix(checkers), checkers, {}, defaults)
    assert any("Unresolved Docker build" in error for error in before.backends["docker"].validation_errors)
    after = source_map(
        JEST,
        [document],
        production_matrix(checkers),
        checkers,
        {},
        defaults,
        docker_build=DockerBuildExecution.DECLARATIVE,
    )
    assert not any("Unresolved Docker build" in error for error in after.backends["docker"].validation_errors)
    assert after.backends["docker"].roles["grader"] == {"verify": 1}


@pytest.mark.parametrize("change", ["none", "missing-noop-route", "foreign-input", "partial-panel"])
def test_control_route_requires_a_conclusive_exact_input_and_each_recorded_arm(tmp_path, change):
    panel, _, old, current = probes()
    sample = _seal_json(tmp_path, "sample.json", panel.model_dump(mode="json"))
    observations = {
        "compiled_task_sha256": "a" * 64,
        "oracle": {
            "result_sha256": "b" * 64,
            "result": {"config": {"environment": {"kwargs": {"provisioning": "declarative"}}}},
        },
        "negative_control": {
            "trial": {"result": {"config": {"environment": {"kwargs": {"provisioning": "declarative"}}}}}
        },
    }
    outcome = {"oracle": {"reward": 1}, "noop": {"reward": 0}}
    old = old.model_copy(
        update={"sample": sample, "tasks": tuple(task.model_copy(update={"outcome": outcome}) for task in old.tasks)}
    )
    current = current.model_copy(
        update={
            "sample": sample,
            "tasks": tuple(
                task.model_copy(update={"observations": deepcopy(observations), "outcome": outcome})
                for task in current.tasks
            ),
        }
    )
    comparison = compare_definitions(panel, sample, old, current)
    if change == "missing-noop-route":
        current.tasks[0].observations["negative_control"]["trial"]["result"]["config"]["environment"]["kwargs"] = {}
    elif change == "partial-panel":
        current = current.model_copy(update={"tasks": current.tasks[:1]})
    declaration = {
        "id": panel.source_id,
        "actor_census_input": (
            _declaration_at(tmp_path, "b" * 64, measured_tasks=3).actor_census_input.model_dump(mode="json")
        ),
    }
    recorded_input = dict(declaration["actor_census_input"])
    if change == "foreign-input":
        recorded_input["dataset_revision"] = "foreign"
    reference = _seal_json(
        tmp_path,
        "comparison.json",
        {
            "comparison": comparison.model_dump(mode="json"),
            "current_input": recorded_input,
            "current": _seal_json(tmp_path, "current.json", current.model_dump(mode="json")).model_dump(mode="json"),
            "old": _seal_json(tmp_path, "old.json", old.model_dump(mode="json")).model_dump(mode="json"),
        },
    )
    if change == "none":
        assert control_build_route(declaration, reference) is DockerBuildExecution.DECLARATIVE
    else:
        with pytest.raises(ValueError):
            control_build_route(declaration, reference)


def test_identity_graph_verifies_its_nested_receipt_without_confusing_metadata(tmp_path):
    from experiments.post_training.task_curation.release_stages import policy_recut
    from experiments.post_training.task_curation.release_stages.manifest import seal_json

    identity = seal_json(str(tmp_path / "identity.json"), {"fingerprints": {}})
    receipt = seal_json(
        str(tmp_path / "receipt.json"),
        {"kind": "identity-composition", "identity": identity.model_dump(mode="json"), "fingerprint_count": 2},
    )
    proof = {
        "kind": "identity-backend-compose",
        "identity": {"kind": "identity-composition", "fingerprint_count": 2},
        "documents": {
            "identity_receipt": receipt.model_dump(mode="json"),
            "identity_survey": identity.model_dump(mode="json"),
        },
    }
    document = {
        "node": "identity_backend_compose",
        "release_id": "fixture",
        "receipt": receipt.model_dump(mode="json"),
        "proof": proof,
    }
    reference = seal_json(str(tmp_path / "graph.json"), document)
    assert policy_recut.graph_proof(reference, "identity_backend_compose", "fixture") == document
    proof["identity"]["fingerprint_count"] = 3
    invalid = seal_json(str(tmp_path / "bad.json"), document)
    with pytest.raises(ValueError, match="contradicts"):
        policy_recut.graph_proof(invalid, "identity_backend_compose", "fixture")
