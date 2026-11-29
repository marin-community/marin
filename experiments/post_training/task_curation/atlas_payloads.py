# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Attempt-addressed payload verification and relational stage-receipt checks."""

from dataclasses import dataclass
from hashlib import sha256
from uuid import UUID

import pyarrow.parquet as pq
from finestore.atlas.commands import FinishStage, RegisterOutput
from finestore.atlas.evidence import ReceiptEvidence
from finestore.atlas.execution_store import ExecutionConflict
from pydantic_core import to_jsonable_python
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.conditional_object import conditional_object
from rigging.telemetry.serialization import json_bytes
from sqlalchemy import Engine, text
from taskcompendium.models import TaskSpec

READ_CHUNK_BYTES = 8 * 1024 * 1024


def payload_uri(root: str, run_id: UUID, artifact_id: UUID, digest: str) -> str:
    return f"{root.rstrip('/')}/{run_id}/{artifact_id}/{digest}"


def receipt_digests(engine: Engine, command: FinishStage) -> tuple[str, str, tuple[tuple[str, UUID], ...]]:
    """Reconstruct receipt digests from sealed run inputs and candidate output rows."""
    with engine.connect() as connection:
        inputs = [
            dict(row)
            for row in connection.execute(
                text(
                    "SELECT role,source_version_id,population_id,artifact_id,definition_id,"
                    "measurement_id,evidence_id,digest "
                    "FROM atlas_ledger.run_binding WHERE run_id=:run ORDER BY role,id"
                ),
                {"run": str(command.run.aggregate_id)},
            ).mappings()
        ]
        outputs = []
        for output in sorted(command.outputs, key=lambda item: (item.role, str(item.registration_id))):
            row = (
                connection.execute(
                    text(
                        "SELECT o.role,o.artifact_id,a.sha256,a.bytes,a.object_version "
                        "FROM atlas_ledger.output_registration o "
                        "JOIN atlas_ledger.artifact a ON a.id=o.artifact_id WHERE o.id=:id AND o.run_id=:run"
                    ),
                    {"id": str(output.registration_id), "run": str(command.run.aggregate_id)},
                )
                .mappings()
                .one()
            )
            if row["role"] != output.role:
                raise ExecutionConflict("receipt output role differs from its registered candidate")
            outputs.append(dict(row))
    return (
        sha256(json_bytes(to_jsonable_python(inputs))).hexdigest(),
        sha256(json_bytes(to_jsonable_python(outputs))).hexdigest(),
        tuple((row["role"], row["artifact_id"]) for row in outputs),
    )


@dataclass(frozen=True)
class AtlasPayloadVerifier:
    """Verify regional bytes before registration; no object-store evidence authority."""

    engine: Engine
    payload_root: str
    region: str

    def verify_output(self, command: RegisterOutput) -> None:
        if command.source_version is not None or command.population is not None:
            raise ExecutionConflict("version and task-index validation require their later-phase binding")
        value = command.object
        expected_uri = payload_uri(self.payload_root, command.run_id, value.artifact_id, value.sha256)
        if value.uri != expected_uri or value.region != self.region:
            raise ExecutionConflict("payload region or immutable attempt address differs")
        obj = conditional_object(value.uri)
        if obj.version() != value.object_version:
            raise ExecutionConflict("payload version differs before verification")
        filesystem, path = filesystem_for(value.uri)
        digest, size = sha256(), 0
        with filesystem.open(path, "rb") as stream:
            while chunk := stream.read(READ_CHUNK_BYTES):
                digest.update(chunk)
                size += len(chunk)
        if (digest.hexdigest(), size) != (value.sha256, value.bytes):
            raise ExecutionConflict("payload digest or size differs")
        with self.engine.connect() as connection:
            contract = connection.execute(
                text(
                    "SELECT schema_name,schema_version,format FROM atlas_ledger.output_contract_definition "
                    "WHERE definition_id=:id"
                ),
                {"id": str(value.output_contract_id)},
            ).one()
        # This first binding supports the existing typed TaskSpec parquet contract only.
        if (contract.schema_name, contract.schema_version, contract.format) != ("task_spec", 1, "parquet"):
            raise ExecutionConflict("no payload validator is bound for this output contract")
        with filesystem.open(path, "rb") as stream:
            parquet = pq.ParquetFile(stream)
            if parquet.metadata.num_rows != value.rows or "task" not in parquet.schema_arrow.names:
                raise ExecutionConflict("task payload schema or row count differs")
            for batch in parquet.iter_batches(batch_size=512, columns=["task"]):
                for encoded in batch.column(0).to_pylist():
                    TaskSpec.model_validate_json(encoded)
        if obj.version() != value.object_version:
            raise ExecutionConflict("payload changed during verification")

    def verify_receipts(self, command: FinishStage) -> None:
        input_digest, output_digest, outputs = receipt_digests(self.engine, command)
        for candidate in command.evidence_candidates:
            payload = candidate.payload
            if not isinstance(payload, ReceiptEvidence) or not payload.verified:
                raise ExecutionConflict("execution adapter verifies only typed stage receipts")
            if (payload.input_sha256, payload.output_sha256) != (input_digest, output_digest):
                raise ExecutionConflict("receipt digests differ from persisted inputs and outputs")
            if sorted((item.role, item.artifact_id) for item in payload.outputs) != sorted(outputs):
                raise ExecutionConflict("receipt outputs differ from the exact stage output set")
