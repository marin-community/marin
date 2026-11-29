# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""An omitted route derives only from its sealed admission and archived producer."""

import hashlib
import io
import tarfile
from copy import deepcopy

import pytest

from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig
from experiments.post_training.task_curation.ingest_stages.receipts import StageInputs, StageReceipt
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification import FrozenDefinition
from experiments.post_training.task_curation.release_stages.reverification_plan import static_route_reference
from experiments.post_training.task_curation.release_stages.reverification_static_evidence import qualification_route
from experiments.post_training.task_curation.release_stages.reverification_static_producer import (
    PRODUCER_MODULE,
    declared_producer_mode,
    derive_static_route,
)
from experiments.post_training.task_curation.tests.test_reverification_static_route import route_proof

PRODUCER = (
    "from taskcompendium.models import DockerBuildExecution\n"
    "from experiments.post_training.task_curation.static_retention import collect_static_retention\n"
    "def static_retention_binding(*args):\n"
    "    return collect_static_retention(*args, docker_build=DockerBuildExecution.DECLARATIVE)\n"
)


@pytest.fixture
def producer_route(tmp_path):
    source, summary = route_proof()
    archive = tmp_path / "producer.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        info = tarfile.TarInfo(PRODUCER_MODULE)
        info.size = len(PRODUCER.encode())
        bundle.addfile(info, io.BytesIO(PRODUCER.encode()))
    code = ArtifactRef(uri=str(archive), sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    source.old_definition = FrozenDefinition(revision="a" * 40, tree_sha="b" * 40, definition_sha256="c" * 64, code=code)
    policy = IngestConfig(
        source_id=source.source_id,
        upstream={
            "repository": "fixture/source",
            "revision": "d" * 40,
            "path": "tasks.jsonl",
        },
        intended_use=("train",),
        converter_module="experiments.fixture",
        cluster="fixture",
        mode="ingest",
    )
    admission = {
        "source_id": source.source_id,
        "policy": policy.model_dump(mode="json"),
        "retained": {
            "static_retention": {
                "policy": summary["source"]["policy"],
                "evidence": deepcopy(source.declaration["no_oracle_static_retention"]),
            },
        },
    }
    admission_ref = seal(str(tmp_path / "admission.json"), admission)
    inputs = StageInputs(
        stage="declare",
        source_id=source.source_id,
        config_sha256=policy.digest(),
        source_revision=source.old_definition.revision,
        worker_argv_sha256="e" * 64,
        dependencies={},
        artifacts={},
    )
    stage = StageReceipt(inputs=inputs, outputs={"admission": admission_ref})
    stage_ref = seal(str(tmp_path / "stage.json"), stage.model_dump(mode="json"))
    return source, stage, stage_ref, admission, tmp_path


def test_derived_route_uses_the_sealed_producer_without_recreating_its_missing_summary(producer_route):
    source, _, stage_ref, _, root = producer_route
    proof = derive_static_route(source, stage_ref)
    assert qualification_route(source, proof.model_dump(mode="json")) == "declarative"
    assert proof.stage == stage_ref and proof.producer_code == source.old_definition.code
    assert proof.kind == "atlas-static-route-derived-from-ingest-v1"
    assert not (root / "static-retention.json").exists()


@pytest.mark.parametrize("change", ["source", "filter", "binding", "producer", "admission_reference", "code"])
def test_derived_route_fails_closed_on_any_original_binding_mismatch(producer_route, change):
    source, stage, stage_ref, admission, root = producer_route
    if change == "source":
        admission["source_id"] = "Marin:foreign"
    elif change == "filter":
        admission["retained"]["static_retention"]["evidence"]["oracle_filter"]["sha256"] = "9" * 64
    elif change == "binding":
        admission["retained"]["static_retention"]["evidence"]["current_input"]["task_specs_sha256"] = "9" * 64
    elif change == "producer":
        stage = stage.model_copy(update={"inputs": stage.inputs.model_copy(update={"source_revision": "9" * 40})})
    elif change == "admission_reference":
        proof = derive_static_route(source, stage_ref)
        with pytest.raises(ValueError):
            qualification_route(source, proof.model_copy(update={"admission": stage_ref}).model_dump(mode="json"))
        return
    else:
        proof = derive_static_route(source, stage_ref)
        with pytest.raises(ValueError):
            qualification_route(
                source, proof.model_copy(update={"producer_module_sha256": "9" * 64}).model_dump(mode="json")
            )
        return
    changed_ref = seal(str(root / "changed-admission.json"), admission)
    stage = stage.model_copy(update={"outputs": {"admission": changed_ref}})
    changed_stage = seal(str(root / "changed-stage.json"), stage.model_dump(mode="json"))
    with pytest.raises(ValueError):
        derive_static_route(source, changed_stage)


def test_producer_requires_an_explicit_unshadowed_route():
    with pytest.raises(ValueError, match="explicit"):
        declared_producer_mode(PRODUCER.replace("DockerBuildExecution.DECLARATIVE", "choose_route()"))
    with pytest.raises(ValueError, match="shadows"):
        declared_producer_mode(PRODUCER.replace("    return", "    DockerBuildExecution = unrelated\n    return"))


def test_future_plan_freezes_original_route_and_prefers_a_verified_correction(tmp_path):
    source, summary = route_proof()
    original = seal(str(tmp_path / "static-retention.json"), summary)
    selected = static_route_reference(
        source.source_id, {}, {"uri": str(tmp_path / "oracle-filter.json")}, source.current_input
    )
    assert selected == original and qualification_route(source, read_ref(selected)) == "declarative"
    corrected = seal(str(tmp_path / "corrected-route.json"), summary)
    comparison = seal(
        str(tmp_path / "comparison.json"),
        {
            "kind": "atlas-static-route-correction-v1",
            "comparison": {"source_id": source.source_id},
            "current_input": source.current_input,
            "route_proof": corrected.model_dump(mode="json"),
        },
    )
    evidence = {
        "qualifications": {
            source.source_id: {
                "current_input": source.current_input,
                "comparison": comparison.model_dump(mode="json"),
            }
        }
    }
    assert static_route_reference(source.source_id, evidence, None, source.current_input) == corrected
