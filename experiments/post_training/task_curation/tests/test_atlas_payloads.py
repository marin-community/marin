# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime
from hashlib import sha256
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.atlas.commands import FinishStage, RegisterOutput, StageEvidence, StageOutput
from finestore.atlas.evidence import EvidenceCandidate, ReceiptEvidence, ReceiptOutput
from finestore.atlas.execution_reconciliation import ProviderReconciliation
from finestore.atlas.execution_service import ExecutionService
from finestore.atlas.execution_store import ExecutionConflict
from finestore.atlas.run_inputs import stage_reuse_key
from finestore.atlas.types import ExpectedHead, VerifiedObject
from finestore.testing.atlas_execution import ScratchIntake, execution_request
from finestore.testing.atlas_scheduler import FileScheduler
from rigging.filesystem.conditional_object import conditional_object
from sqlalchemy import text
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

from experiments.post_training.task_curation.atlas_payloads import AtlasPayloadVerifier, payload_uri, receipt_digests

pytestmark = pytest.mark.docker


def test_payload_and_receipt_are_verified_from_bytes_and_sealed_database_inputs(adapter_case, tmp_path):
    engine, case = adapter_case
    contract = uuid4()
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.definition (id,kind,name,version,digest) "
                "VALUES (:id,'output_contract','task_spec','1',repeat('d',64))"
            ),
            {"id": str(contract)},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.output_contract_definition "
                "(definition_id,schema_name,schema_version,format) VALUES (:id,'task_spec',1,'parquet')"
            ),
            {"id": str(contract)},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.output_role_requirement "
                "(definition_id,role,kind,minimum_count,maximum_count) VALUES (:id,'tasks','artifact',1,1),"
                "(:id,'receipt','evidence',1,1)"
            ),
            {"id": str(contract)},
        )
        request = execution_request(connection, case)
    request = request.model_copy(update={"stage": request.stage.model_copy(update={"output_contract_id": contract})})
    request = request.model_copy(
        update={"stage": request.stage.model_copy(update={"reuse_key": stage_reuse_key(request.stage, "d" * 64)})}
    )
    verifier = AtlasPayloadVerifier(engine, str(tmp_path / "payloads"), "fixture")
    service = ExecutionService(
        engine,
        ProviderReconciliation(engine, FileScheduler(tmp_path / "scheduler"), "service:execution"),
        verifier,
        ScratchIntake(engine),
        "service:execution",
    )
    started = service.start_work(request)
    task = TaskSpec(
        id="fixture",
        context=ConversationInput(events=(TextMessage(role="user", content="Return ok."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=NoGrader(reason="payload transport fixture"),
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
    )
    buffer = pa.BufferOutputStream()
    pq.write_table(pa.table({"task": [task.model_dump_json()]}), buffer)
    data = buffer.getvalue().to_pybytes()
    artifact, digest = uuid4(), sha256(data).hexdigest()
    uri = payload_uri(verifier.payload_root, request.stage.run_id, artifact, digest)
    version = conditional_object(uri).write(data, expected_version=None)
    output = RegisterOutput(
        context=request.context.model_copy(update={"request_id": uuid4()}),
        lease=started.lease,
        run_id=request.stage.run_id,
        stage_key=request.stage.stage_key,
        role="tasks",
        object=VerifiedObject(
            artifact_id=artifact,
            uri=uri,
            region="fixture",
            object_version=version,
            sha256=digest,
            bytes=len(data),
            rows=1,
            output_contract_id=contract,
            verified_at=datetime.now(UTC),
        ),
        group_artifact_id=None,
        source_version=None,
        population=None,
    )
    registered = service.register_output(output)
    finish = FinishStage(
        context=request.context.model_copy(update={"request_id": uuid4()}),
        lease=started.lease,
        run=ExpectedHead(aggregate_id=request.stage.run_id, revision=1),
        stage_generation=1,
        supersedes_completion_id=None,
        reuse_key=request.stage.reuse_key,
        code=request.stage.code,
        outputs=(StageOutput(role="tasks", registration_id=registered.registration_id),),
        evidence=(),
        evidence_candidates=(),
        completion_intent_id=uuid4(),
    )
    input_digest, output_digest, _ = receipt_digests(engine, finish)
    evidence = EvidenceCandidate(
        id=uuid4(),
        import_provenance=None,
        payload=ReceiptEvidence(
            kind="receipt",
            contract_id=contract,
            stage_key=request.stage.stage_key,
            input_sha256="0" * 64,
            output_sha256=output_digest,
            producer_revision=request.stage.code.revision,
            verified=True,
            outputs=(ReceiptOutput(role="tasks", artifact_id=artifact),),
        ),
    )
    finish = finish.model_copy(
        update={
            "evidence_candidates": (evidence,),
            "evidence": (StageEvidence(role="receipt", kind="evidence", id=evidence.id),),
        }
    )
    with pytest.raises(ExecutionConflict, match="receipt digests"):
        service.finish_stage(finish)
    correct = evidence.model_copy(update={"payload": evidence.payload.model_copy(update={"input_sha256": input_digest})})
    finish = finish.model_copy(update={"evidence_candidates": (correct,)})
    unlinked = correct.model_copy(update={"id": uuid4()})
    with pytest.raises(ExecutionConflict, match="cited"):
        service.finish_stage(finish.model_copy(update={"evidence_candidates": (correct, unlinked)}))
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.evidence").scalar_one() == 0
    finished = service.finish_stage(finish)
    assert finished.artifact_ids == (artifact,)
    with engine.connect() as connection:
        row = connection.exec_driver_sql("SELECT input_sha256,output_sha256 FROM atlas_ledger.receipt_evidence").one()
        assert tuple(row) == (input_digest, output_digest)
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.committed_output").scalar_one() == 1


def test_payload_region_and_content_address_cannot_be_redirected(adapter_case, tmp_path):
    engine, case = adapter_case
    with engine.begin() as connection:
        request = execution_request(connection, case)
    verifier = AtlasPayloadVerifier(engine, str(tmp_path), "fixture")
    service = ExecutionService(
        engine,
        ProviderReconciliation(engine, FileScheduler(tmp_path / "scheduler"), "service:execution"),
        verifier,
        ScratchIntake(engine),
        "service:execution",
    )
    started = service.start_work(request)
    output = RegisterOutput(
        context=request.context.model_copy(update={"request_id": uuid4()}),
        lease=started.lease,
        run_id=request.stage.run_id,
        stage_key=request.stage.stage_key,
        role="tasks",
        object=VerifiedObject(
            artifact_id=uuid4(),
            uri=str(tmp_path / "other-attempt"),
            region="another-region",
            object_version="untrusted",
            sha256="a" * 64,
            bytes=0,
            rows=0,
            output_contract_id=request.stage.output_contract_id,
            verified_at=datetime.now(UTC),
        ),
        group_artifact_id=None,
        source_version=None,
        population=None,
    )
    with pytest.raises(ExecutionConflict, match="region or immutable attempt"):
        service.register_output(output)
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.output_registration").scalar_one() == 0
