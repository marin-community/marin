# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Scratch-ledger inputs and real local payload verification for recovery tests."""

from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import Connection, Engine, text

from finestore.atlas.commands import FinishStage, RegisterOutput, StageOutput, StartWork
from finestore.atlas.execution_store import ExecutionConflict
from finestore.atlas.inputs import SourceCandidate, StageInput
from finestore.atlas.run_inputs import stage_reuse_key
from finestore.atlas.types import CodeIdentity, CommandContext, ExpectedHead, Lease, VerifiedObject, Workflow
from finestore.rl.curation import SourceUse
from finestore.testing.atlas import AtlasFixture
from finestore.testing.atlas_dispatch import seed_dispatch_plan


@dataclass(frozen=True)
class ScratchIntake:
    engine: Engine

    def check(self, command: StartWork) -> None:
        if not str(self.engine.url.database).startswith("marina_test_"):
            raise ExecutionConflict("test authority is restricted to disposable scratch databases")


@dataclass(frozen=True)
class LocalPayloadVerifier:
    root: Path

    def verify_output(self, command: RegisterOutput) -> None:
        if command.source_version is not None or command.population is not None:
            raise ExecutionConflict("payload-only test binding cannot verify source-version or population metadata")
        payload = Path(command.object.uri)
        if not payload.is_relative_to(self.root):
            raise ExecutionConflict("output is outside the scratch payload root")
        data = payload.read_bytes()
        if (sha256(data).hexdigest(), len(data)) != (command.object.sha256, command.object.bytes):
            raise ExecutionConflict("payload digest or size differs from its registration")

    def verify_receipts(self, command: FinishStage) -> None:
        if command.evidence_candidates:
            raise ExecutionConflict("local payload-only fixture has no receipt authority")


def execution_request(connection: Connection, case: AtlasFixture) -> StartWork:
    candidate = SourceCandidate(
        id=uuid4(),
        canonical_id=f"scratch:{uuid4().hex}",
        display_name="scratch",
        upstream_url="https://example.invalid/scratch",
        publisher=None,
    )

    plan = seed_dispatch_plan(connection, case, str(uuid4()), maximum_cost_microunits=20)
    request = StartWork(
        context=CommandContext(
            contract_version=2,
            dispatch_fence=None,
            request_id=uuid4(),
            actor="service:execution",
            policy_id=UUID(case.policy),
            policy_sha256="b" * 64,
        ),
        execution_id=uuid4(),
        work_item_id=uuid4(),
        workflow=Workflow.INGEST,
        source_id=candidate.id,
        source_version_id=None,
        intended_use=SourceUse.TRAIN,
        candidate=candidate,
        stage=StageInput(
            run_id=uuid4(),
            stage_key="convert",
            attempt=1,
            code=CodeIdentity(revision="a" * 40, tree_sha256="a" * 64, clean=True),
            reuse_key="b" * 64,
            output_contract_id=UUID(case.contract),
            bindings=(),
        ),
        dispatch=plan,
        expected_registration=None,
        expected_lifecycle=None,
        lease_duration=3600,
        retry_budget=2,
        cost_budget_microunits=100,
        idempotency_key=uuid4().hex,
    )
    return request.model_copy(
        update={"stage": request.stage.model_copy(update={"reuse_key": stage_reuse_key(request.stage, "a" * 64)})}
    )


def output_request(start: StartWork, lease: Lease, root: Path) -> RegisterOutput:
    data = b"immutable stage result"
    path = root / "tasks.bin"
    path.write_bytes(data)
    return RegisterOutput(
        context=start.context.model_copy(update={"request_id": uuid4()}),
        lease=lease,
        run_id=start.stage.run_id,
        stage_key=start.stage.stage_key,
        role="tasks",
        object=VerifiedObject(
            artifact_id=uuid4(),
            uri=str(path),
            region="fixture",
            object_version="immutable",
            sha256=sha256(data).hexdigest(),
            bytes=len(data),
            rows=None,
            output_contract_id=start.stage.output_contract_id,
            verified_at=datetime.now(UTC),
        ),
        group_artifact_id=None,
        source_version=None,
        population=None,
    )


def completion_request(start: StartWork, lease: Lease, registration: UUID) -> FinishStage:
    return FinishStage(
        context=start.context.model_copy(update={"request_id": uuid4()}),
        lease=lease,
        run=ExpectedHead(aggregate_id=start.stage.run_id, revision=1),
        stage_generation=1,
        supersedes_completion_id=None,
        reuse_key=start.stage.reuse_key,
        code=start.stage.code,
        outputs=(StageOutput(role="tasks", registration_id=registration),),
        evidence=(),
        evidence_candidates=(),
        completion_intent_id=uuid4(),
    )


def source_lifecycle(connection: Connection, case: AtlasFixture, state: str, *, excluded_reason: bool) -> None:
    for kind, target, action in (
        ("source_registration", "registered", "registered"),
        ("source_lifecycle", state, "created"),
    ):
        connection.execute(
            text("INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) " "VALUES (:kind,:source)"),
            {"kind": kind, "source": case.source},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,"
                "to_state,fencing_token,actor,reason) "
                "VALUES (:id,:kind,:source,1,0,:event,'uninitialized',:state,0,'service:fixture','imported lifecycle')"
            ),
            {"id": str(uuid4()), "kind": kind, "source": case.source, "event": action, "state": target},
        )
    if excluded_reason:
        claim = str(uuid4())
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.decision "
                "(id,kind,source_id,source_version_id,authority,policy_id,reason_code,reason_text) "
                "VALUES (:id,'exclusion_claim',:source,:version,'service:fixture',:policy,"
                "'grader_defect','checker defect')"
            ),
            {"id": claim, "source": case.source, "version": case.version, "policy": case.policy},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.exclusion_claim_decision "
                "(decision_id,exclusion_reason,repairable) VALUES (:id,'grader_defect',TRUE)"
            ),
            {"id": claim},
        )
