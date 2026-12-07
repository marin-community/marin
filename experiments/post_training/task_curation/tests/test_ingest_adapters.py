# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measured original bindings and frozen QC retain the sealed population's identity."""

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.curation import SourceOrigin
from iris.resources.state import JobState
from marin.datakit.decon import build_eval_bloom
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    ExecutionRequirements,
    NoGrader,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import IntendedUse, OracleCommand, RawRow
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from taskcompendium.runtime.staging import resource_files
from taskcompendium.source_fingerprints import SourceIdentitySurvey
from zephyr.context import ZephyrContext

from experiments.post_training.task_curation.atlas_deployment import region_deployment
from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.datasets import calibforge_repair, structeval_repair, terminus_pivot_repair
from experiments.post_training.task_curation.datasets.tasktrove import math_repair, nl2bash_repair
from experiments.post_training.task_curation.datasets.tasktrove.code import EXECUTABLE_CONTROLS
from experiments.post_training.task_curation.datasets.tasktrove.math import MATH_CONTROLS
from experiments.post_training.task_curation.datasets.terminus_pivot import CONTROLS as TERMINUS_CONTROLS
from experiments.post_training.task_curation.full_qc import ReviewerVersion, local_reviewer
from experiments.post_training.task_curation.ingest_stages import lexical, qc, qualification_run, submission
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestStage, load_ingest_config
from experiments.post_training.task_curation.ingest_stages.overlap import review_population
from experiments.post_training.task_curation.ingest_stages.population import fingerprint_population
from experiments.post_training.task_curation.ingest_stages.publication import retention_plan, source_conversion
from experiments.post_training.task_curation.ingest_stages.qc import (
    QCRequest,
    prepare_sample,
    sample_qc_stage,
)
from experiments.post_training.task_curation.ingest_stages.qualification_run import land_qualification
from experiments.post_training.task_curation.ingest_stages.receipts import StageReceipt, seal_receipt
from experiments.post_training.task_curation.ingest_stages.worker import WorkerPhase
from experiments.post_training.task_curation.judges import PinnedLocalJudgeEndpoint
from experiments.post_training.task_curation.lexical_artifacts import (
    LexicalMeasurements,
    SourceTextPopulation,
)
from experiments.post_training.task_curation.lexical_scan import NGRAM, WORKER_RESOURCES
from experiments.post_training.task_curation.local import local_client
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.source_fingerprints import fingerprint_source
from experiments.post_training.task_curation.source_population_cache import PopulationLocations
from lib.taskcompendium.tests.decontamination_fixtures import decontamination_evidence


@pytest.mark.parametrize("publisher_revision", ["a" * 40, "b" * 40])
def test_original_source_binding_uses_measured_unique_count_and_preserves_conversion_drops(
    measured_job, publisher_revision
):
    original_revision = measured_job.execution.source_revision
    measured_job = replace(
        measured_job, execution=measured_job.execution.model_copy(update={"source_revision": publisher_revision})
    )
    source = source_conversion(measured_job)
    assert source.info.converted_examples.converter_revision == original_revision
    assert source.info.within_source_dedup.converter_revision == original_revision
    declaration = source.declaration
    assert declaration.task_count == 1
    assert source.info.converted_examples.input_rows == 2
    assert source.info.within_source_dedup.within_source_duplicates == 1
    assert (
        source.info.actor_census_input.task_specs_sha256
        == read_ref(measured_job.inputs.artifacts["dedup/population"])["task_specs_sha256"]
    )
    assert source.info.license_receipt.source_id == source.info.id


def test_lexical_adapter_runs_the_real_scan_on_the_deduplicated_population(measured_job, tmp_path, monkeypatch):
    evals = tmp_path / "evals"
    evals.mkdir()
    pq.write_table(
        pa.Table.from_pylist([{"id": "fixture-eval", "text": " ".join(f"UnrelatedWord{n}" for n in range(40))}]),
        evals / "eval.parquet",
    )
    with local_client() as client:
        with ZephyrContext(client=client, max_workers=1, resources=WORKER_RESOURCES) as context:
            bloom = build_eval_bloom(
                eval_data_sources=[str(evals)],
                output_path=str(tmp_path / "bloom"),
                ngram=NGRAM,
                estimated_doc_count=10000,
                max_workers=1,
                worker_resources=WORKER_RESOURCES,
                zephyr_context=context,
            )
    monkeypatch.setattr(lexical, "BLOOM", bloom.bloom_dir)
    monkeypatch.setattr(lexical, "regional_worker", lambda *args: "fixture")
    inputs = measured_job.inputs.model_copy(update={"stage": IngestStage.BACKEND_ORACLE, "dependencies": {}})
    oracle = seal_manifest({"complete": True}, str(tmp_path / "oracle.json"))
    parent = seal_receipt(str(tmp_path / "backend"), StageReceipt(inputs=inputs, outputs={"oracle": oracle}))
    job = replace(
        measured_job,
        inputs=inputs.model_copy(
            update={"stage": IngestStage.LEXICAL, "dependencies": {IngestStage.BACKEND_ORACLE: parent}}
        ),
        output_root=str(tmp_path / "lexical"),
    )
    outputs = lexical.lexical_stage(job)
    report = LexicalMeasurements.model_validate(read_ref(outputs["report"]))
    measured = report.measurements[job.execution.policy.source_id]
    assert measured["measured_tasks"] == 1 and measured["contaminated_tasks"] == 0
    assert pq.read_table(report.drop_manifests[job.execution.policy.source_id]).num_rows == 0


def test_failed_qc_is_a_sealed_informational_outcome_with_no_invented_verdict(measured_job, tmp_path, monkeypatch):
    # Controller discovery and process submission are external I/O boundaries.
    monkeypatch.setattr(submission, "submitted_job", lambda _: False)
    monkeypatch.setattr(submission, "submitted_job_state", lambda _: None)
    monkeypatch.setattr(qc, "regional_worker", lambda *args: "fixture")
    inputs = measured_job.inputs.model_copy(update={"stage": IngestStage.LEXICAL, "dependencies": {}})
    report = seal_manifest({"complete": True}, str(tmp_path / "lexical.json"))
    parent = seal_receipt(str(tmp_path / "lexical"), StageReceipt(inputs=inputs, outputs={"report": report}))
    inputs = inputs.model_copy(update={"stage": IngestStage.SAMPLE_QC, "dependencies": {IngestStage.LEXICAL: parent}})
    job = replace(measured_job, inputs=inputs, output_root=str(tmp_path / "sample"))
    reference = prepare_sample(job)
    request = QCRequest.model_validate(read_ref(reference))
    panel = read_ref(request.queue)["panels"][0]
    original = Path(panel["evidence_url"]).read_bytes()

    def unavailable(argv, *, check=False, **kwargs):
        if check:
            raise subprocess.CalledProcessError(1, argv)
        return subprocess.CompletedProcess(argv, 1)

    monkeypatch.setattr(submission.subprocess, "run", unavailable)
    prepared = seal_manifest(
        {
            "sample_request": reference.model_dump(mode="json"),
            "qc_outcome_uri": str(Path(job.output_root) / "outcome.json"),
        },
        str(tmp_path / "prepared.json"),
    )
    outcome_ref = submission.review_sample(prepared, job.execution, Path(__file__).resolve().parents[4])
    outcome = qc.QCOutcome.model_validate(read_ref(outcome_ref))
    assert outcome.sample_count == outcome.no_verdict_count == 1
    assert not outcome.sample_passed and outcome.review is None
    persisted = sample_qc_stage(job)
    assert read_ref(persisted["outcome"])["state"] == "unavailable"
    assert prepare_sample(job) == reference
    assert Path(panel["evidence_url"]).read_bytes() == original


def test_overlap_adapter_persists_only_sha_bound_regional_population_caches(measured_job, remote, tmp_path, monkeypatch):
    monkeypatch.setattr("experiments.post_training.task_curation.source_duplicates.load_referenced_json", lambda _: {})
    population = SourceTextPopulation.model_validate(read_ref(measured_job.inputs.artifacts["dedup/population"]))
    root = region_deployment(measured_job.execution.policy.cluster).region_prefix + f"tests/{tmp_path.name}"
    specs = StoragePath(root) / "candidate/specs/part-000000.parquet"
    specs.write_bytes(Path(population.specs_output_dir, "part-000000.parquet").read_bytes(), auto_mkdir=True)
    text = StoragePath(root) / "candidate/text/part-000000.parquet"
    text.write_bytes(next(Path(population.main_output_dir).glob("*.parquet")).read_bytes(), auto_mkdir=True)
    candidate = population.model_copy(
        update={"path": root + "/candidate", "specs_output_dir": str(specs.parent), "main_output_dir": str(text.parent)}
    )
    reference = seal_manifest(candidate.model_dump(mode="json"), root + "/candidate.json")
    actor = source_conversion(measured_job).info.actor_census_input
    measured = fingerprint_population(candidate.source_id, actor, reference, region_prefix=root)
    with specs.open("rb") as stream:
        row = pq.read_table(stream).to_pylist()[0]
    task = TaskSpec.model_validate_json(row["task_spec"]).model_copy(
        update={
            "id": "unrelated-reference",
            "context": ConversationInput(
                events=(TextMessage(role="user", content=" ".join(f"UnrelatedWord{n}" for n in range(40))),)
            ),
            "grader": NoGrader(reason="The reference fixture is never graded"),
            "resources": ResourceGroups(),
        }
    )
    baseline_path = StoragePath(root) / "baseline/specs.parquet"
    with baseline_path.open("wb", auto_mkdir=True) as stream:
        pq.write_table(pa.Table.from_pylist([{"task_spec": task.model_dump_json(), "runtime": "{}"}]), stream)
    digest = file_sha256(baseline_path)
    baseline = fingerprint_source([task.model_dump(mode="json")], {str(baseline_path): digest})
    survey = SourceIdentitySurvey(
        catalog_root=root,
        snapshot_id="fixture",
        generated_at="2026-11-28T00:00:00Z",
        fingerprints={"fixture:reference": baseline},
        reviews=[],
        groups=[],
        judge=None,
    )
    job = replace(measured_job, execution=measured_job.execution.model_copy(update={"artifact_root": root}))
    outputs = review_population(
        job.execution.artifact_root,
        measured,
        survey,
        PopulationLocations(files={digest: str(baseline_path)}),
        root + "/overlap",
    )
    reviewed = SourceIdentitySurvey.model_validate(read_ref(outputs["survey"]))
    locations = PopulationLocations.model_validate(read_ref(outputs["locators"]))
    prepared = locations.prepared[candidate.source_id]
    assert prepared.task_count == 1 and prepared.inputs_sha256 == canonical_sha256(measured.fingerprint.inputs)
    assert prepared.sha256 == file_sha256(StoragePath(prepared.uri))
    assert prepared.uri.startswith(root + "/overlap/")
    assert reviewed.reviews and all(row.verdict.label.value == "distinct" for row in reviewed.reviews)
    assert locations.files == measured.locations.files
    assert all(StoragePath(uri).bucket == StoragePath(root).bucket for uri in locations.files.values())


@pytest.mark.parametrize(("use", "flagged", "retained"), [("train", False, 1), ("train", True, 0), ("eval", True, 1)])
def test_retention_adapter_drops_only_training_overlap_after_quick_dedup(measured_job, tmp_path, use, flagged, retained):
    population = SourceTextPopulation.model_validate(read_ref(measured_job.inputs.artifacts["dedup/population"]))
    spec = next(Path(population.specs_output_dir).glob("*.parquet"))
    task_id = pq.read_table(spec).to_pylist()[0]["id"]
    evidence = tmp_path / "lexical"
    evidence.mkdir()
    pq.write_table(pa.table({"id": [task_id] if flagged else []}), evidence / "drop_manifest.parquet")
    measurement = decontamination_evidence(population.dataset_id, population.dataset_revision, population.task_count)
    measurement = measurement.model_copy(
        update={
            "receipt": None,
            "converter_revision": population.converter_revision,
            "text_renderer_version": population.text_renderer_version,
            "contaminated_tasks": int(flagged),
            "contaminated_fraction": float(flagged),
            "evidence_url": str(evidence / "measurement.json"),
        }
    )
    report = LexicalMeasurements(
        path=str(evidence),
        population_set="fixture",
        source_ids=[population.source_id],
        measurements={population.source_id: measurement.model_dump(mode="json")},
        drop_manifests={population.source_id: str(evidence / "drop_manifest.parquet")},
    )
    policy = measured_job.execution.policy.model_copy(update={"intended_use": (IntendedUse(use),)})
    job = replace(
        measured_job,
        execution=measured_job.execution.model_copy(update={"policy": policy}),
        inputs=measured_job.inputs.model_copy(
            update={
                "artifacts": {
                    **measured_job.inputs.artifacts,
                    "lexical/report": seal_manifest(report.model_dump(mode="json"), str(evidence / "report.json")),
                }
            }
        ),
    )
    plan, bound = retention_plan(job, population, str(tmp_path / "retention"))
    assert plan.raw_count == plan.unique_count == 1 and plan.within_source_duplicates == 0
    assert plan.retained_count == retained and plan.combined_drop_count == 1 - retained
    dropped = pq.read_table(plan.combined_drop_manifest_uri).to_pylist()
    assert [row["task_id"] for row in dropped] == ([] if retained else [task_id])
    assert bound.input.task_specs_sha256 == population.task_specs_sha256
    assert bound.use.value == use and bound.measurement.contaminated_tasks == int(flagged)
    assert retention_plan(job, population, str(tmp_path / "retention")) == (plan, bound)


def test_math_repair_declares_the_campaign_controls_and_replays_canonical_rows():
    task = TaskSpec(
        id="tasktrove-math_openreasoning-0001",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Compute 2+2 and box the result."),)),
        environment_requirements=EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS),
        execution_requirements=ExecutionRequirements(
            cpus=1, memory_mb=512, storage_mb=1024, agent_timeout_sec=60, verifier_timeout_sec=60
        ),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=VerifyitGrader(
            mode="exact",
            parameters={"expected": "4"},
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                packages_lock="/Users/benfeuer/qa-knowledge/grader-artifacts/images/env-278169f50750da36/2026.10.08/requirements.lock",
            ),
        ),
        resources=ResourceGroups(
            oracle=(inline_resource("solution/solve.sh", b"#!/bin/bash\nprintf '4' > /output/answer.txt\n"),),
            verifier=(inline_resource("verifier_data.json", json.dumps({"expected_answer": "4"}).encode()),),
        ),
    )
    serialized = task.model_dump_json()
    raw = RawRow(
        id="repaired",
        source=task.source,
        data={
            "path": "tasktrove-math_openreasoning-0001",
            "task_spec": serialized,
            "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        },
    )
    built = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image="ghcr.io/marin-community/rollout-images@sha256:" + "2" * 64,
    )
    converted = math_repair.convert(raw, ConversionContext(inputs={}, grader_environment=built))
    assert converted.task.grader.environment == built
    assert converted.task.grader.mode == task.grader.mode
    assert converted.task.grader.parameters == task.grader.parameters
    assert converted.task.resources == task.resources
    assert converted.task.id == "repaired"
    assert {change.field for change in converted.changes} == {"id", "grader.environment"}
    assert math_repair.INGEST_CONVERTER.controls is MATH_CONTROLS
    # The drifted packets failed exactly here: a reply-graded task whose controls carry the
    # campaign's golden oracle command satisfies the oracle delivery contract.
    assert isinstance(math_repair.INGEST_CONVERTER.controls.golden(converted.task), OracleCommand)


def test_terminus_repair_rebinds_the_grader_environment_and_keeps_the_campaign_controls():
    frozen = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        packages_lock="s3://fixture/images/env-905681748bd9e3db/2026.10.08/requirements.lock",
    )
    built = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image="ghcr.io/marin-community/rollout-images@sha256:" + "1" * 64,
    )
    original = TaskSpec(
        id="nemotron-terminal-pivot-00085dc4",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="State the next terminal action."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("python3", "/tests/grade.py"),
            cwd="/app",
            answer_path="/app/answer.txt",
            environment=frozen,
        ),
        resources=ResourceGroups(
            oracle=(inline_resource("solution/reference.json", b'{"action": "ls"}'),),
            verifier=(inline_resource("grade.py", b"print('ok')"),),
        ),
    )
    serialized = original.model_dump_json()
    raw = RawRow(
        id="repaired",
        source=original.source,
        data={
            "path": original.id,
            "task_spec": serialized,
            "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        },
    )
    context = ConversionContext(inputs={}, grader_environment=built)
    converted = terminus_pivot_repair.convert(raw, context)
    assert converted.task.grader.environment == built
    assert converted.task.grader.argv == original.grader.argv
    assert converted.task.environment_requirements == EnvironmentRequirements()
    assert converted.task.resources == original.resources
    assert {change.field for change in converted.changes} == {"id", "grader.environment"}
    assert terminus_pivot_repair.INGEST_CONVERTER.controls is TERMINUS_CONTROLS
    golden = terminus_pivot_repair.INGEST_CONVERTER.controls.golden(converted.task)
    assert isinstance(golden, OracleCommand) and golden.answer_file == "/app/answer.txt"
    tampered = replace(raw, data={**raw.data, "task_sha256": "0" * 64})
    with pytest.raises(ValueError, match="recorded content hash"):
        terminus_pivot_repair.convert(tampered, ConversionContext(inputs={}, grader_environment=None))


def test_nl2bash_repair_rebinds_the_grader_environment_and_keeps_the_campaign_controls():
    original = TaskSpec(
        id="tasktrove-nl2bash-072b80c0b785448a1781946be198bd460dadad280c5f12093596d65b0af8f57c",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="List /workspace into the capture file."),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image="ghcr.io/marin-community/atlas-repair-actor-nl2bash-20261118@sha256:" + "3" * 64,
        ),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=VerifyitGrader(
            mode="exact",
            parameters={"expected": "total 0"},
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                packages_lock="s3://fixture/images/env-278169f50750da36/2026.10.08/requirements.lock",
            ),
        ),
        resources=ResourceGroups(
            oracle=(
                inline_resource("setup_files/seeds/notes.txt", b"x"),
                inline_resource("solution/solve.sh", b"#!/bin/bash\nls /workspace > /output/command_capture.txt\n"),
            ),
            verifier=(inline_resource("nl2bash_expected.json", b"[]"),),
        ),
    )
    serialized = original.model_dump_json()
    raw = RawRow(
        id="repaired",
        source=original.source,
        data={
            "task_id": original.id,
            "task_spec": serialized,
            "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        },
    )
    built = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image="ghcr.io/marin-community/rollout-images@sha256:" + "4" * 64,
    )
    converted = nl2bash_repair.convert(raw, ConversionContext(inputs={}, grader_environment=built))
    assert converted.task.grader.environment == built
    assert converted.task.grader.mode == original.grader.mode
    assert converted.task.environment_requirements == original.environment_requirements
    assert converted.task.resources == original.resources
    assert {change.field for change in converted.changes} == {"id", "grader.environment"}
    assert nl2bash_repair.INGEST_CONVERTER.controls is EXECUTABLE_CONTROLS
    golden = nl2bash_repair.INGEST_CONVERTER.controls.golden(converted.task)
    assert isinstance(golden, OracleCommand) and golden.command == "bash /solution/solve.sh"


def test_sample_root_follows_the_pinned_profiles_storage_region_and_gpu_flavor():
    root = Path(__file__).resolve().parents[4]
    profile = local_reviewer(ReviewerVersion.V5)
    assert qc.sample_root_cluster(root, profile) == "cw-us-east-08a"
    endpoint = profile.endpoint
    assert isinstance(endpoint, PinnedLocalJudgeEndpoint)
    local = replace(
        endpoint.local,
        accelerator=replace(endpoint.local.accelerator, gpu_type="H100", gpu_count=8),
        env_vars={"MARIN_TEMP_PREFIX": "s3://marin-rno2a"},
    )
    h100 = replace(profile, endpoint=replace(endpoint, local=local))
    assert qc.sample_root_cluster(root, h100) == "cw-rno2a"


def test_structeval_repair_preserves_contracts_and_requires_the_official_grader():
    original = _retained_structeval_task()
    context = ConversionContext(inputs={}, grader_environment=None)
    raw = RawRow(id="repaired", source=original.source, data={"task_spec": original.model_dump_json()})
    converted = structeval_repair.convert(raw, context)
    assert converted.task.grader == original.grader
    assert {resource.path for resource in converted.task.resources.verifier} == {
        resource.path for resource in original.resources.verifier
    } | {"experiments/post_training/task_curation/datasets/structeval_paths.py"}
    assert {change.field for change in converted.changes} == {"id", "resources.verifier"}
    nograder = original.model_copy(update={"grader": NoGrader(reason="the evaluator grader is absent")})
    raw = replace(raw, data={"task_spec": nograder.model_dump_json()})
    with pytest.raises(ValueError, match="official non-renderable evaluator"):
        structeval_repair.convert(raw, context)


def _retained_structeval_task():
    return TaskSpec(
        id="structeval-path-validation-0001",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Convert the JSON to CSV."),)),
        environment_requirements=EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS),
        execution_requirements=ExecutionRequirements(
            cpus=1, memory_mb=512, storage_mb=1024, agent_timeout_sec=60, verifier_timeout_sec=60
        ),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("bash", "/tests/test.sh"),
            cwd="/",
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="structeval.lock"
            ),
        ),
        resources=ResourceGroups(
            verifier=(
                inline_resource(
                    "grade.py",
                    b"from experiments.post_training.task_curation.datasets" b".structeval_paths import path_exists\n",
                ),
                inline_resource("config.json", b"{}"),
            )
        ),
    )


def test_the_shipped_structeval_grader_imports_in_a_fresh_machine(tmp_path):
    original = _retained_structeval_task()
    raw = RawRow(id="repaired", source=original.source, data={"task_spec": original.model_dump_json()})
    repaired = structeval_repair.convert(raw, ConversionContext(inputs={}, grader_environment=None))
    tests = tmp_path / "tests"
    for resource in repaired.task.resources.verifier:
        target = tests / resource.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(resource_bytes(resource))
    # The grading machine's import resolution: the script directory on sys.path, no repository.
    program = (
        "import sys; sys.path.insert(0, {root!r});"
        "from experiments.post_training.task_curation.datasets.structeval_paths import path_exists;"
        "assert callable(path_exists)"
    )
    subprocess.run([sys.executable, "-c", program.format(root=str(tests))], check=True)


def _calibforge_envelope() -> dict:
    task = TaskSpec(
        id="contrastive_solver/data-processing_20260420_020307_004",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Build the combined orders file."),)),
        environment_requirements=EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS),
        execution_requirements=ExecutionRequirements(
            cpus=2, memory_mb=4096, storage_mb=10240, agent_timeout_sec=1500, verifier_timeout_sec=600
        ),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("bash", "/tests/test.sh"),
            cwd="/app",
            answer_path=None,
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_image="ubuntu:24.04@sha256:" + "7" * 64,
            ),
        ),
        resources=ResourceGroups(
            all=(inline_resource("setup_files/calibforge-initialize.sh", b"setup"),),
            verifier=(
                inline_resource("tests/test.sh", b"bash /tests/test.sh"),
                inline_resource("tests/test_outputs.py", b"def test_output():\n    assert True\n"),
            ),
        ),
    )
    return {"task": json.loads(task.model_dump_json()), "runtime": {"task_machine": {}, "verifier_machine": {}}}


def test_calibforge_repair_strips_the_redundant_tests_prefix():
    original = TaskSpec.model_validate(_calibforge_envelope()["task"])
    row_source = Source(dataset="open-athena/calibforge-v1-rebuilt", revision="1", row="0", importer_revision="repair")
    raw = RawRow(id="calibforge-repaired", source=row_source, data={"task_spec": original.model_dump_json()})
    converted = calibforge_repair.convert(raw, ConversionContext(inputs={}, grader_environment=None))
    assert converted.task.grader == original.grader
    assert [resource.path for resource in converted.task.resources.verifier] == ["test.sh", "test_outputs.py"]
    assert [resource.path for resource in converted.task.resources.all] == ["setup_files/calibforge-initialize.sh"]
    # The staged layout must meet the grader argv: the runtime installs verifier resources
    # at /tests/<path>, so the stripped declaration is what makes /tests/test.sh exist.
    staged = {staged.path for staged in resource_files(converted.task.resources.verifier, "/tests")}
    assert staged == {"/tests/test.sh", "/tests/test_outputs.py"}
    assert {change.field for change in converted.changes} == {"id", "source", "resources.verifier"}


def test_calibforge_repair_requires_the_script_verifier():
    original = TaskSpec.model_validate(_calibforge_envelope()["task"])
    nograder = original.model_copy(update={"grader": NoGrader(reason="the verifier script is absent")})
    raw = RawRow(id="calibforge-repaired", source=original.source, data={"task_spec": nograder.model_dump_json()})
    with pytest.raises(ValueError, match="script verifier grader"):
        calibforge_repair.convert(raw, ConversionContext(inputs={}, grader_environment=None))


def _report_execution(tmp_path):
    configs = Path(__file__).parents[1] / "ingest_stages/configs"
    return IngestExecution(
        policy=load_ingest_config(configs / "litmus-train.json"),
        source_revision="a" * 40,
        artifact_version="2026.11.28",
        artifact_root=str(tmp_path),
        worker_argv=("python", "-m", "worker"),
        initial_artifacts={},
    )


def test_every_ingest_config_declares_a_resolvable_source_origin():
    """The publication stage resolves each config's origin through the SourceOrigin enum.

    An unresolvable prefix fails only at declare, after the whole intake ran, so every
    config's ``source_id`` origin must be an enum member up front. The close-source
    configs (typed exclusion rulings) are not intake policies.
    """
    configs = Path(__file__).parents[1] / "ingest_stages/configs"
    for config in sorted(configs.glob("*.json")):
        if "reason" in json.loads(config.read_text(encoding="utf-8")):
            continue
        policy = load_ingest_config(config)
        origin = policy.source_id.split(":", 1)[0]
        assert SourceOrigin(origin) is not None, f"{config.name}: {origin} is not a SourceOrigin"


def test_worker_report_resubmits_a_failed_attempt(tmp_path, monkeypatch):
    monkeypatch.setattr(submission, "submitted_job_state", lambda job_id: JobState.FAILED)
    waited = []
    monkeypatch.setattr(submission.subprocess, "run", lambda *args, **kwargs: waited.append(args))
    assert submission.worker_report(_report_execution(tmp_path), WorkerPhase.PREPARE, tmp_path) is None
    assert waited == []


def test_worker_report_waits_on_a_live_worker_before_resubmitting(tmp_path, monkeypatch):
    monkeypatch.setattr(submission, "submitted_job_state", lambda job_id: JobState.RUNNING)
    waited = []
    monkeypatch.setattr(submission.subprocess, "run", lambda *args, **kwargs: waited.append(args[0]))
    execution = _report_execution(tmp_path)
    execution = execution.model_copy(
        update={"policy": execution.policy.model_copy(update={"job_owner": "qualification-owner"})}
    )
    assert submission.worker_report(execution, WorkerPhase.PREPARE, tmp_path) is None
    assert waited and waited[0][6] == "wait"
    assert waited[0][-1] == f"/qualification-owner/{submission.job_name(execution, WorkerPhase.PREPARE)}"


def test_land_qualification_refuses_an_existing_landing_branch(tmp_path, monkeypatch):
    monkeypatch.setattr(qualification_run, "already_landed", lambda *args, **kwargs: None)

    checkout = tmp_path / "checkout"
    subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
    (checkout / "marker.txt").write_text("seed\n")
    subprocess.run(["git", "-C", str(checkout), "add", "marker.txt"], check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@x", "-c", "user.name=t", "-C", str(checkout), "commit", "--quiet", "-m", "seed"],
        check=True,
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.qualification_run.REGISTRATION_DIRECTORY",
        tmp_path / "registration",
    )
    # The branch the landing would create already exists: refuse loudly instead of
    # letting `git worktree add -b` fail with an opaque exit code. The branch name
    # derives from the config digest, so compute it from the fixture's own policy.
    execution = _report_execution(tmp_path)
    subprocess.run(
        ["git", "-C", str(checkout), "branch", f"benfeuer/atlas-ingest-landing-{execution.policy.digest()[:16]}"],
        check=True,
    )
    with pytest.raises(ValueError, match="interrupted landing needs inspection"):
        land_qualification(
            execution,
            ArtifactRef(uri="s3://fixture/complete-report.json", sha256="0" * 64),
            checkout,
            tmp_path / "landings.jsonl",
        )
