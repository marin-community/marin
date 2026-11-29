# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tiny real TaskSpec payloads and typed receipts for recovery fault points."""

from dataclasses import dataclass
from hashlib import sha256

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.atlas.commands import (
    FinishStage,
    OutputRegistered,
    RegisterOutput,
    StageEvidence,
    StageOutput,
    StartWork,
    WorkStarted,
)
from finestore.atlas.evidence import EvidenceCandidate, ReceiptEvidence, ReceiptOutput
from finestore.atlas.execution_service import ExecutionService
from finestore.atlas.types import ExpectedHead, VerifiedObject
from rigging.filesystem.conditional_object import conditional_object
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    Source,
    TaskSpec,
    TextMessage,
)

from experiments.post_training.task_curation.atlas_payloads import payload_uri, receipt_digests
from experiments.post_training.task_curation.atlas_recovery.manifest import Case, GateManifest
from experiments.post_training.task_curation.atlas_recovery.subjects import identity, start_request


@dataclass(frozen=True)
class RegisteredStage:
    request: StartWork
    started: WorkStarted
    registered: OutputRegistered


def task_payload(manifest: GateManifest, case: Case) -> bytes:
    """Serialize a synthetic transport fixture; this task is never admitted or graded."""
    task = TaskSpec(
        id=f"atlas-recovery:{case.value}",
        context=ConversationInput(events=(TextMessage(role="user", content="Return recovery fixture ok."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=NoGrader(reason="synthetic recovery transport fixture; no grading or admission"),
        source=Source(
            dataset="atlas-recovery-fixture",
            revision="synthetic-v1",
            row=case.value,
            importer_revision=manifest.code.revision,
        ),
    )
    buffer = pa.BufferOutputStream()
    pq.write_table(pa.table({"task": [task.model_dump_json()]}), buffer)
    return buffer.getvalue().to_pybytes()


def register_stage(
    execution: ExecutionService,
    manifest: GateManifest,
    case: Case,
    *,
    manifest_uri: str,
) -> RegisteredStage:
    request = start_request(manifest, case, manifest_uri=manifest_uri)
    started = execution.start_work(request)
    data = task_payload(manifest, case)
    digest = sha256(data).hexdigest()
    artifact = identity(manifest, f"payload/{case.value}")
    uri = payload_uri(manifest.payload_root, request.stage.run_id, artifact, digest)
    obj = conditional_object(uri)
    prior = obj.read()
    if prior is None:
        version = obj.write(data, expected_version=None)
    else:
        if prior.data != data:
            raise ValueError("an immutable recovery payload already contains different bytes")
        version = prior.version
    registered = execution.register_output(
        RegisterOutput(
            context=request.context.model_copy(update={"request_id": identity(manifest, f"register/{case.value}")}),
            lease=started.lease,
            run_id=request.stage.run_id,
            stage_key=request.stage.stage_key,
            role="tasks",
            object=VerifiedObject(
                artifact_id=artifact,
                uri=uri,
                region=manifest.region,
                object_version=version,
                sha256=digest,
                bytes=len(data),
                rows=1,
                output_contract_id=request.stage.output_contract_id,
                verified_at=manifest.started_at,
            ),
            group_artifact_id=None,
            source_version=None,
            population=None,
        )
    )
    return RegisteredStage(request, started, registered)


def completion_request(
    execution: ExecutionService,
    manifest: GateManifest,
    case: Case,
    registered: RegisteredStage,
) -> FinishStage:
    request, started, output = registered.request, registered.started, registered.registered
    finish = FinishStage(
        context=request.context.model_copy(update={"request_id": identity(manifest, f"finish/{case.value}")}),
        lease=started.lease,
        run=ExpectedHead(aggregate_id=request.stage.run_id, revision=1),
        stage_generation=1,
        supersedes_completion_id=None,
        reuse_key=request.stage.reuse_key,
        code=manifest.code,
        outputs=(StageOutput(role="tasks", registration_id=output.registration_id),),
        evidence=(),
        evidence_candidates=(),
        completion_intent_id=identity(manifest, f"completion/{case.value}"),
    )
    inputs, outputs, _ = receipt_digests(execution.engine, finish)
    candidate = EvidenceCandidate(
        id=identity(manifest, f"receipt/{case.value}"),
        import_provenance=None,
        payload=ReceiptEvidence(
            kind="receipt",
            contract_id=request.stage.output_contract_id,
            stage_key=request.stage.stage_key,
            input_sha256=inputs,
            output_sha256=outputs,
            producer_revision=manifest.code.revision,
            verified=True,
            outputs=(ReceiptOutput(role="tasks", artifact_id=identity(manifest, f"payload/{case.value}")),),
        ),
    )
    return finish.model_copy(
        update={
            "evidence_candidates": (candidate,),
            "evidence": (StageEvidence(role="receipt", kind="evidence", id=candidate.id),),
        }
    )
