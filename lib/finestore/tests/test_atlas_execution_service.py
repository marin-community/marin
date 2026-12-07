# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from uuid import UUID, uuid4

import pytest
from finestore.atlas.execution_reconciliation import ProviderReconciliation
from finestore.atlas.execution_service import ExecutionService
from finestore.atlas.execution_store import ExecutionConflict
from finestore.atlas.inputs import RunBinding
from finestore.atlas.reconciliation import UnresolvedDispatch
from finestore.atlas.run_inputs import input_digest, stage_reuse_key
from finestore.atlas.types import ExpectedHead, Lease, Workflow
from finestore.testing.atlas import census
from finestore.testing.atlas_execution import (
    LocalPayloadVerifier,
    ScratchIntake,
    completion_request,
    execution_request,
    output_request,
    source_lifecycle,
)
from sqlalchemy import text

pytestmark = pytest.mark.docker


class UnsubmittedScheduler:
    def lookup(self, dispatch):
        return UnresolvedDispatch(reason="external scheduler not submitted by this scratch fixture")


@pytest.fixture
def execution_service(atlas_engine, tmp_path):
    return ExecutionService(
        atlas_engine,
        ProviderReconciliation(atlas_engine, UnsubmittedScheduler(), "service:execution"),
        LocalPayloadVerifier(tmp_path),
        ScratchIntake(atlas_engine),
        "service:execution",
    )


@pytest.fixture
def start_request(atlas_engine, atlas_case):
    with atlas_engine.begin() as connection:
        return execution_request(connection, atlas_case)


def test_execution_roundtrip_keeps_candidates_private_until_completion(
    execution_service, start_request, atlas_engine, tmp_path
):
    started = execution_service.start_work(start_request)
    assert execution_service.start_work(start_request) == started
    output = output_request(start_request, started.lease, tmp_path)
    registered = execution_service.register_output(output)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.committed_output").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 1
    completion = completion_request(start_request, started.lease, registered.registration_id)
    finished = execution_service.finish_stage(completion)
    assert finished.artifact_ids == (output.object.artifact_id,)
    assert execution_service.finish_stage(completion) == finished
    # A committed receipt remains replayable if its external object becomes unavailable.
    (tmp_path / "tasks.bin").unlink()
    assert execution_service.register_output(output) == registered
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.committed_output").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.command_receipt").scalar_one() == 3


def test_ingest_known_source_or_alias_refuses_without_claim_or_spend(
    execution_service, start_request, atlas_engine, atlas_case
):
    candidate = start_request.candidate.model_copy(update={"canonical_id": atlas_case.source})
    changed = start_request.model_copy(update={"candidate": candidate})
    with pytest.raises(ExecutionConflict, match="already known"):
        execution_service.start_work(changed)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_reservation").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.command_receipt").scalar_one() == 0


def test_tampered_upload_and_conflicting_completion_preserve_winning_result(
    execution_service, start_request, atlas_engine, tmp_path
):
    started = execution_service.start_work(start_request)
    output = output_request(start_request, started.lease, tmp_path)
    (tmp_path / "tasks.bin").write_bytes(b"damaged")
    with pytest.raises(ExecutionConflict, match="digest"):
        execution_service.register_output(output)
    output = output_request(start_request, started.lease, tmp_path)
    registered = execution_service.register_output(output)
    completion = completion_request(start_request, started.lease, registered.registration_id)
    finished = execution_service.finish_stage(completion)
    different = completion.model_copy(update={"context": completion.context.model_copy(update={"request_id": uuid4()})})
    with pytest.raises(ExecutionConflict, match="revision"):
        execution_service.finish_stage(different)
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT count(*) FROM atlas_ledger.stage_completion WHERE run_id=:run"),
                {"run": str(finished.run_id)},
            ).scalar_one()
            == 1
        )


@pytest.mark.parametrize(
    "state,pin,reasons",
    [
        ("Pending", True, True),
        ("Admitted", True, True),
        ("Unknown", True, True),
        ("Excluded", False, True),
        ("Excluded", True, False),
    ],
)
def test_repair_refuses_any_other_starting_source_type(
    execution_service, start_request, atlas_engine, atlas_case, state, pin, reasons
):
    with atlas_engine.begin() as connection:
        source_lifecycle(connection, atlas_case, state, excluded_reason=reasons)
    request = start_request.model_copy(
        update={
            "workflow": Workflow.REPAIR,
            "source_id": UUID(atlas_case.source),
            "source_version_id": UUID(atlas_case.version) if pin else None,
            "candidate": None,
            "expected_registration": ExpectedHead(aggregate_id=UUID(atlas_case.source), revision=1),
            "expected_lifecycle": ExpectedHead(aggregate_id=UUID(atlas_case.source), revision=1),
        }
    )
    with pytest.raises(ExecutionConflict):
        execution_service.start_work(request)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 0


def test_repair_claims_only_pinned_excluded_source_with_reasons(
    execution_service, start_request, atlas_engine, atlas_case
):
    with atlas_engine.begin() as connection:
        source_lifecycle(connection, atlas_case, "Excluded", excluded_reason=True)
    request = start_request.model_copy(
        update={
            "workflow": Workflow.REPAIR,
            "source_id": UUID(atlas_case.source),
            "source_version_id": UUID(atlas_case.version),
            "candidate": None,
            "expected_registration": ExpectedHead(aggregate_id=UUID(atlas_case.source), revision=1),
            "expected_lifecycle": ExpectedHead(aggregate_id=UUID(atlas_case.source), revision=1),
        }
    )
    started = execution_service.start_work(request)
    with atlas_engine.connect() as connection:
        row = connection.execute(
            text("SELECT source_id,source_version_id FROM atlas_ledger.work_item WHERE id=:id"),
            {"id": str(started.lease.work_item_id)},
        ).one()
        assert tuple(row) == (UUID(atlas_case.source), UUID(atlas_case.version))
        assert connection.execute(
            text("SELECT atlas_ledger.has_open_claims(:source,:version)"),
            {"source": atlas_case.source, "version": atlas_case.version},
        ).scalar_one()


def test_expired_stage_owner_cannot_register_after_service_takes_over(
    execution_service, start_request, atlas_engine, atlas_case, tmp_path
):
    with atlas_engine.begin() as connection:
        source_lifecycle(connection, atlas_case, "Unknown", excluded_reason=False)
        old = connection.execute(
            text("SELECT * FROM atlas_ledger.aggregate_head " "WHERE aggregate_type='work_item' AND aggregate_id=:id"),
            {"id": atlas_case.work},
        ).one()
    request = start_request.model_copy(
        update={
            "execution_id": UUID(atlas_case.execution),
            "work_item_id": UUID(atlas_case.work),
            "source_id": UUID(atlas_case.source),
            "candidate": None,
            "idempotency_key": atlas_case.work,
            "retry_budget": 1,
            "stage": start_request.stage.model_copy(update={"attempt": 2}),
            "dispatch": start_request.dispatch.model_copy(
                update={"retries": start_request.dispatch.retries.model_copy(update={"failure_retries": 0})}
            ),
            "expected_registration": ExpectedHead(aggregate_id=UUID(atlas_case.source), revision=1),
            "expected_lifecycle": ExpectedHead(aggregate_id=UUID(atlas_case.source), revision=1),
        }
    )
    started = execution_service.start_work(request)
    assert started.lease.fencing_token > old.fencing_token
    expired = Lease(
        work_item_id=UUID(atlas_case.work),
        revision=old.revision,
        fencing_token=old.fencing_token,
        owner=old.owner,
        expires_at=old.lease_expires_at,
    )
    output = output_request(request, expired, tmp_path)
    output = output.model_copy(update={"context": output.context.model_copy(update={"actor": old.owner})})
    original_service = ExecutionService(
        atlas_engine,
        ProviderReconciliation(atlas_engine, UnsubmittedScheduler(), old.owner),
        LocalPayloadVerifier(tmp_path),
        ScratchIntake(atlas_engine),
        old.owner,
    )
    with pytest.raises(ExecutionConflict, match="lease is stale"):
        original_service.register_output(output)
    rebound = output.model_copy(
        update={
            "lease": started.lease,
            "run_id": UUID(atlas_case.run),
            "context": output.context.model_copy(update={"actor": "service:execution"}),
        }
    )
    with pytest.raises(ExecutionConflict, match="different dispatch fence"):
        execution_service.register_output(rebound)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.output_registration").scalar_one() == 0


def test_output_cannot_switch_to_another_valid_policy_mid_execution(
    execution_service, start_request, atlas_engine, tmp_path
):
    started = execution_service.start_work(start_request)
    alternative = uuid4()
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.definition (id,kind,name,version,digest) "
                "VALUES (:id,'policy','alternative','1',repeat('e',64))"
            ),
            {"id": str(alternative)},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.policy_definition "
                "(definition_id,policy_description,evaluator_entrypoint,evaluator_revision) "
                "VALUES (:id,'another valid policy','fixture.policy',repeat('a',40))"
            ),
            {"id": str(alternative)},
        )
    output = output_request(start_request, started.lease, tmp_path)
    output = output.model_copy(
        update={"context": output.context.model_copy(update={"policy_id": alternative, "policy_sha256": "e" * 64})}
    )
    with pytest.raises(ExecutionConflict, match="execution policy"):
        execution_service.register_output(output)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.output_registration").scalar_one() == 0


@pytest.mark.parametrize("invalid", ["infra_measurement", "stale_verification", "unverified_receipt"])
def test_ineligible_bound_evidence_refuses_work_before_reserving_compute(
    execution_service, start_request, atlas_engine, atlas_case, invalid
):
    if invalid != "unverified_receipt":
        identity = census(atlas_engine, atlas_case, "infra" if invalid == "infra_measurement" else "measured")
        kind = "measurement"
    else:
        identity, kind = str(uuid4()), "evidence"
        with atlas_engine.begin() as connection:
            connection.execute(
                text("INSERT INTO atlas_ledger.evidence (id,kind,run_id) VALUES (:id,'receipt',:run)"),
                {"id": identity, "run": atlas_case.run},
            )
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.receipt_evidence "
                    "(evidence_id,contract_id,stage_key,input_sha256,output_sha256,producer_revision,verified) "
                    "VALUES (:id,:contract,'convert',repeat('a',64),repeat('b',64),repeat('a',40),FALSE)"
                ),
                {"id": identity, "contract": atlas_case.contract},
            )
    with atlas_engine.begin() as connection:
        if invalid != "stale_verification":
            connection.execute(
                text("INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) VALUES (:kind,:id)"),
                {"kind": kind, "id": identity},
            )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,to_state,"
                "fencing_token,actor,reason) SELECT :event,aggregate_type,aggregate_id,revision+1,revision,event_id,"
                "'verified',state,'verified',fencing_token,'service:verifier','controlled inconsistent head' "
                "FROM atlas_ledger.aggregate_head WHERE aggregate_type=:kind AND aggregate_id=:id"
            ),
            {"event": str(uuid4()), "kind": kind, "id": identity},
        )
        digest = input_digest(connection, kind, UUID(identity))
    binding = RunBinding(role="input", kind=kind, id=UUID(identity), digest=digest)
    stage = start_request.stage.model_copy(update={"bindings": (binding,)})
    stage = stage.model_copy(update={"reuse_key": stage_reuse_key(stage, "a" * 64)})
    request = start_request.model_copy(update={"stage": stage})
    with pytest.raises(ExecutionConflict, match=r"qualifying|verified"):
        execution_service.start_work(request)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 0
