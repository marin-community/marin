# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Static correction requires the original source route and the unchanged panel."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from finestore.rl.curation import NoOracleExecutabilityPolicy
from rigging.timing import Duration
from taskcompendium.identity import task_spec_json
from taskcompendium.models import DockerBuildContext, TaskSpec
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.release_stages import reverification_static_route as route
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, seal_json
from experiments.post_training.task_curation.release_stages.reverification_plan import static_route_reference
from experiments.post_training.task_curation.release_stages.reverification_static_route import qualification_route
from experiments.post_training.task_curation.tests.test_reverification import probes, task_document
from lib.taskcompendium.tests.test_root_delivery_contract import delivered_contract


def route_proof():
    source_id = "Marin:no-oracle"
    actor = {
        "dataset_id": "open-athena/fixture",
        "dataset_revision": "1" * 40,
        "converter_revision": "2" * 40,
        "converter_version": "v1",
        "measured_tasks": 1,
        "task_specs_sha256": "3" * 64,
        "evidence_url": "memory://census",
        "carry_forward": None,
    }
    policy = NoOracleExecutabilityPolicy(
        version=1,
        decision={"uri": "memory://ruling", "sha256": "4" * 64},
        executability_proof_required_for_no_oracle=False,
    )
    release = {
        "repo": actor["dataset_id"],
        "revision": actor["dataset_revision"],
        "url": "https://huggingface.co/datasets/open-athena/fixture/tree/" + "1" * 40,
    }
    reference = ArtifactRef(uri="memory://filter", sha256="5" * 64)
    binding = {
        "source_id": source_id,
        "retained_count": 1,
        "exclusion_counts": {},
        "oracle_filter": reference.model_dump(mode="json"),
        "current_input": actor,
        "source_release": release,
        "retained_cohort": {"uri": "memory://cohort", "sha256": "6" * 64},
        "policy_sha256": policy.sha256,
        "intended_use": "train",
        "static_retained_count": 1,
    }
    source = SimpleNamespace(
        source_id=source_id,
        mode="static",
        declaration={"id": source_id, "actor_census_input": actor, "no_oracle_static_retention": binding},
        oracle_filter=reference,
        current_input=actor,
    )
    summary = {
        "source": {
            "source_id": source_id,
            "current_input": actor,
            "source_release": release,
            "input_cohort_sha256": "6" * 64,
            "policy": policy.model_dump(mode="json"),
            "intended_use": "train",
        },
        "oracle_filter_sha256": reference.sha256,
        "docker_build_execution": "declarative",
        "static_retained_count": 1,
    }
    return source, summary


def test_original_route_is_bound_to_the_exact_qualification():
    source, summary = route_proof()
    assert qualification_route(source, summary) == "declarative"


@pytest.mark.parametrize("field", ["source", "filter", "population", "cohort", "policy", "mode"])
def test_unrelated_or_unmeasured_routes_cannot_widen_static_admission(field):
    source, summary = route_proof()
    summary = deepcopy(summary)
    if field == "source":
        summary["source"]["source_id"] = "Marin:other"
    elif field == "filter":
        summary["oracle_filter_sha256"] = "a" * 64
    elif field == "population":
        summary["source"]["current_input"]["task_specs_sha256"] = "b" * 64
    elif field == "cohort":
        summary["source"]["input_cohort_sha256"] = "c" * 64
    elif field == "policy":
        summary["source"]["policy"]["executability_proof_required_for_no_oracle"] = True
    else:
        summary["docker_build_execution"] = "assume-pass"
    with pytest.raises(ValueError):
        qualification_route(source, summary)


def test_static_child_uses_explicit_route_without_changing_the_original_task(tmp_path):
    task = TaskSpec.model_validate(task_document("no-oracle-build"))
    context = DockerBuildContext(files=(inline_resource("Dockerfile", b"FROM python:3.12-slim\n"),))
    task = task.model_copy(
        update={
            "grader": task.grader.model_copy(
                update={
                    "environment": task.grader.environment.model_copy(
                        update={"docker_build": context, "docker_image": None}
                    )
                }
            ),
            "integrity_contract": delivered_contract(),
            "resources": task.resources.model_copy(update={"oracle": ()}),
        }
    )
    repo = Path(__file__).resolve().parents[4]
    request = {
        "code_root": str(repo),
        "mode": "static",
        "adapter": "task-spec-import",
        "baseline": False,
        "records": [{"task_spec": task_spec_json(task)}],
    }
    incoming, outgoing = tmp_path / "request.json", tmp_path / "result.json"

    def execute():
        incoming.write_text(json.dumps(request))
        subprocess.run(
            [
                sys.executable,
                str(repo / "experiments/post_training/task_curation/release_stages/definition_process.py"),
                "--request",
                str(incoming),
                "--output",
                str(outgoing),
            ],
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(repo), *map(str, (repo / "lib").glob("*/src"))])},
            cwd=repo,
            check=True,
        )
        return json.loads(outgoing.read_text())["tasks"][0]

    missing = execute()
    assert missing["state"] == "unavailable" and missing["outcome"] is None
    request["docker_build_execution"] = "reject"
    rejected = execute()
    assert rejected["outcome"] == {"retained": False}
    assert "task_spec_unresolved_build" in rejected["observations"]["blockers"]
    request["docker_build_execution"] = "declarative"
    corrected = execute()
    assert corrected["state"] == "passed"
    assert corrected["outcome"] == {"retained": True}
    assert TaskSpec.model_validate_json(request["records"][0]["task_spec"]).grader.environment.docker_build == context


def test_correction_refuses_a_changed_sample_before_executing_any_definition(tmp_path, monkeypatch):
    panel, sample_ref, old, current = probes()
    prior_ref = ArtifactRef(uri="memory://prior", sha256="a" * 64)
    source = SimpleNamespace(
        source_id=panel.source_id,
        old_definition=old.definition,
        current_definition=current.definition,
        current_input={"pin": "frozen"},
    )
    plan = SimpleNamespace(cluster="cw-us-east-02a", artifact_root="s3://regional/fixture")
    bound = route.CorrectionInputs(plan, source, "declarative", prior_ref)
    previous = {
        "comparison": {
            "source_id": panel.source_id,
            "sample": sample_ref.model_dump(mode="json"),
            "old_definition": old.definition.model_dump(mode="json"),
            "current_definition": current.definition.model_dump(mode="json"),
        },
        "current_input": source.current_input,
    }
    monkeypatch.setattr(route, "correction_inputs", lambda request: bound)
    monkeypatch.setattr(route, "regional_worker", lambda *args: None)
    monkeypatch.setattr(route, "read_ref", lambda ref: previous if ref == prior_ref else panel.model_dump(mode="json"))
    monkeypatch.setattr(route, "population_sample", lambda source: (panel.model_copy(update={"population": 4}), {}))

    def unexpected_execution(*args):
        raise AssertionError("Changed sample must fail before preparing a runtime")

    monkeypatch.setattr(route, "RegionalPreparation", unexpected_execution)
    with pytest.raises(ValueError, match="changed the frozen source panel"):
        route.run_correction(None, None, {}, tmp_path)


@pytest.mark.parametrize("job_name", [None, "original-prepare", "original-controls"])
def test_correction_cannot_reuse_an_original_job_name(job_name):
    plan = SimpleNamespace(prepare_job="original-prepare", controls_job="original-controls")
    bound = route.CorrectionInputs(plan, None, "declarative", None)
    with pytest.raises(ValueError, match="separately registered job name"):
        route.submit_correction(bound, None, job_name)


def test_registered_correction_submits_only_its_bound_request_and_landed_driver(tmp_path, monkeypatch):
    plan = SimpleNamespace(
        prepare_job="original-prepare",
        controls_job="original-controls",
        current_revision="f" * 40,
        artifact_root=str(tmp_path),
    )
    request = ArtifactRef(uri="memory://request", sha256="a" * 64)
    archive = ArtifactRef(uri="memory://driver", sha256="b" * 64)
    bound = route.CorrectionInputs(plan, None, "declarative", None)
    monkeypatch.setattr(route, "require_clean_landed_checkout", lambda: "c" * 40)
    monkeypatch.setattr(route.guard, "sha_is_ancestor", lambda *args: True)
    monkeypatch.setattr(route, "git_value", lambda *args: "d" * 40)
    monkeypatch.setattr(route, "code_archive", lambda *args, **kwargs: archive)
    submitted = []

    def submit(selected_plan, specification):
        submitted.append((selected_plan, specification))
        return "/benfeuer/registered-correction"

    monkeypatch.setattr(route, "submit_worker", submit)
    assert route.submit_correction(bound, request, "registered-correction") == "/benfeuer/registered-correction"
    selected, specification = submitted[0]
    assert selected is plan
    assert specification.name == "registered-correction"
    assert specification.references["static-route-request-ref.json"] == request
    assert specification.timeout == Duration.from_hours(1)
    assert specification.secrets == ()
    driver = json.loads((tmp_path / "drivers" / ("c" * 40 + ".json")).read_text())
    assert driver["revision"] == "c" * 40 and driver["code"] == archive.model_dump(mode="json")


ACTOR_INPUT = {
    "dataset_id": "open-athena/fixture",
    "dataset_revision": "1" * 40,
    "converter_revision": "2" * 40,
    "converter_version": "v1",
    "measured_tasks": 1,
    "task_specs_sha256": "3" * 64,
    "evidence_url": "memory://census",
    "carry_forward": None,
}


def _pre_route_summary_reference() -> ArtifactRef:
    """Seal a pre-route static-retention summary: no recorded build route."""
    summary = {
        "source": {
            "source_id": "Marin:no-oracle",
            "current_input": ACTOR_INPUT,
            "source_release": {
                "repo": "open-athena/fixture",
                "revision": "1" * 40,
                "url": "https://huggingface.co/datasets/open-athena/fixture/tree/" + "1" * 40,
            },
            "input_cohort_sha256": "6" * 64,
            "policy": (
                NoOracleExecutabilityPolicy(
                    version=1,
                    decision={"uri": "memory://ruling", "sha256": "4" * 64},
                    executability_proof_required_for_no_oracle=False,
                ).model_dump(mode="json")
            ),
            "intended_use": "train",
        },
        "oracle_filter_sha256": "5" * 64,
        "executability": "unmeasured",
        "exclusion_counts": {},
        "static_retained_count": 1,
    }
    return seal_json("memory://retention/static-retention.json", summary)


def test_pre_route_static_retention_summaries_are_not_frozen_as_route_proofs():
    summary = _pre_route_summary_reference()
    assert (
        static_route_reference("Marin:no-oracle", {"qualifications": {}}, summary.model_dump(mode="json"), ACTOR_INPUT)
        is None
    )
