# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from dataclasses import replace
from uuid import UUID, uuid4

import pytest
from finestore.atlas.execution_budget import CapacityExceeded, CapacityKind
from finestore.atlas.execution_reconciliation import ProviderReconciliation
from finestore.atlas.execution_service import ExecutionService
from finestore.atlas.execution_store import ExecutionConflict
from finestore.atlas.inputs import RunBinding
from finestore.atlas.run_inputs import input_digest, stage_reuse_key
from finestore.atlas.submission import submit_once
from finestore.testing.atlas import census, verify_artifact
from finestore.testing.atlas_dispatch import seed_another_stage, seed_dispatched_run
from finestore.testing.atlas_execution import LocalPayloadVerifier, ScratchIntake, execution_request
from finestore.testing.atlas_scheduler import FileScheduler
from sqlalchemy import text

pytestmark = pytest.mark.docker


@pytest.fixture
def pending_dispatch(atlas_engine, atlas_case, tmp_path):
    verify_artifact(atlas_engine, atlas_case)
    with atlas_engine.begin() as connection:
        request = execution_request(connection, atlas_case)
        environment = uuid4()
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.definition (id,kind,name,version,digest) "
                "VALUES (:id,'environment_image','submission-test','1',repeat('d',64))"
            ),
            {"id": str(environment)},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.environment_image_definition "
                "(definition_id,image_digest,lockfile_text,lockfile_sha256) "
                "VALUES (:id,'example.invalid/runtime@sha256:' || repeat('a',64),'',repeat('e',64))"
            ),
            {"id": str(environment)},
        )
    measurement = UUID(census(atlas_engine, atlas_case, "measured"))
    with atlas_engine.connect() as connection:
        digest = input_digest(connection, "measurement", measurement)
    bindings = (
        RunBinding(role="protocol", kind="definition", id=UUID(atlas_case.protocol), digest="c" * 64),
        RunBinding(role="input", kind="artifact", id=UUID(atlas_case.artifact), digest="a" * 64),
        RunBinding(role="census", kind="measurement", id=measurement, digest=digest),
    )
    stage = request.stage.model_copy(update={"bindings": bindings})
    stage = stage.model_copy(update={"reuse_key": stage_reuse_key(stage, "a" * 64)})
    request = request.model_copy(
        update={
            "stage": stage,
            "dispatch": request.dispatch.model_copy(update={"environment_definition_id": environment}),
        }
    )
    scheduler = FileScheduler(tmp_path / "scheduler")
    service = ExecutionService(
        atlas_engine,
        ProviderReconciliation(atlas_engine, scheduler, "service:execution"),
        LocalPayloadVerifier(tmp_path),
        ScratchIntake(atlas_engine),
        "service:execution",
    )
    service.start_work(request)
    return request, scheduler


def invalidate(engine, identity):
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,to_state,"
                "fencing_token,actor,reason) SELECT :event,aggregate_type,aggregate_id,revision+1,revision,event_id,"
                "'invalidated',state,'invalidated',fencing_token,'service:verifier','invalidated before dispatch' "
                "FROM atlas_ledger.aggregate_head WHERE aggregate_type='artifact' AND aggregate_id=:id"
            ),
            {"event": str(uuid4()), "id": str(identity)},
        )


def assert_not_dispatched(engine, scheduler):
    assert not list(scheduler.root.glob("*.json"))
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_attempt").scalar_one() == 0


@pytest.mark.parametrize("definition", ["environment", "contract", "input"])
def test_retirement_after_claim_refuses_rpc_without_burning_marker(
    atlas_engine, atlas_case, pending_dispatch, definition
):
    request, scheduler = pending_dispatch
    identity = {
        "environment": request.dispatch.environment_definition_id,
        "contract": request.stage.output_contract_id,
        "input": UUID(atlas_case.protocol),
    }[definition]
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.definition_retirement "
                "(definition_id,reason_code,reason_text,actor) VALUES (:id,'retired','not eligible','service:policy')"
            ),
            {"id": str(identity)},
        )
    with pytest.raises(ExecutionConflict, match="retired"):
        submit_once(atlas_engine, scheduler, scheduler, request.dispatch.intent_id, actor=request.context.actor)
    assert_not_dispatched(atlas_engine, scheduler)


@pytest.mark.parametrize("subject", ["workspace", "input"])
def test_input_invalidation_after_claim_refuses_rpc_and_retains_reservation(
    atlas_engine, atlas_case, pending_dispatch, subject
):
    request, scheduler = pending_dispatch
    identity = request.dispatch.workspace_artifact_id if subject == "workspace" else UUID(atlas_case.artifact)
    invalidate(atlas_engine, identity)
    with pytest.raises(ExecutionConflict, match=r"verified|invalidated"):
        submit_once(atlas_engine, scheduler, scheduler, request.dispatch.intent_id, actor=request.context.actor)
    assert_not_dispatched(atlas_engine, scheduler)
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT maximum_cost_microunits FROM atlas_ledger.budget_reservation"
            ).scalar_one()
            == 20
        )


def test_late_overrun_refuses_previously_reserved_dispatch_without_erasing_usage(
    atlas_engine, atlas_case, pending_dispatch
):
    request, scheduler = pending_dispatch
    other_case = replace(atlas_case, execution=str(request.execution_id), source=str(request.source_id))
    other = seed_another_stage(atlas_engine, other_case, stage_key="other")
    seed_dispatched_run(atlas_engine, other, maximum_cost_microunits=20)
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.run_usage "
                "(id,run_id,external_event_id,chip_milliseconds,input_tokens,output_tokens,cost_microunits) "
                "VALUES (:id,:run,'late-overrun',0,0,0,110)"
            ),
            {"id": str(uuid4()), "run": other.run},
        )
    with pytest.raises(CapacityExceeded) as error:
        submit_once(atlas_engine, scheduler, scheduler, request.dispatch.intent_id, actor=request.context.actor)
    assert (error.value.kind, error.value.exposure, error.value.limit) == (CapacityKind.COST, 130, 100)
    assert_not_dispatched(atlas_engine, scheduler)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT sum(cost_microunits) FROM atlas_ledger.run_usage").scalar_one() == 110
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_reservation").scalar_one() == 2


def test_local_preparation_failure_can_retry_same_intent_without_duplicate_job(atlas_engine, pending_dispatch):
    request, scheduler = pending_dispatch

    class UnavailableWorkspace(FileScheduler):
        def prepare(self, plan):
            raise FileNotFoundError("external workspace unavailable before any RPC")

    with pytest.raises(FileNotFoundError):
        submit_once(
            atlas_engine,
            scheduler,
            UnavailableWorkspace(scheduler.root),
            request.dispatch.intent_id,
            actor=request.context.actor,
        )
    assert_not_dispatched(atlas_engine, scheduler)
    assert submit_once(atlas_engine, scheduler, scheduler, request.dispatch.intent_id, actor=request.context.actor)
    assert len(list(scheduler.root.glob("*.json"))) == 1


def test_invalidation_during_local_preparation_is_rechecked_before_marker(atlas_engine, pending_dispatch):
    request, scheduler = pending_dispatch

    class InvalidatingPreparation(FileScheduler):
        @contextmanager
        def prepare(self, plan):
            with super().prepare(plan) as prepared:
                invalidate(atlas_engine, plan.workspace_artifact_id)
                yield prepared

    with pytest.raises(ExecutionConflict, match=r"verified|invalidated"):
        submit_once(
            atlas_engine,
            scheduler,
            InvalidatingPreparation(scheduler.root),
            request.dispatch.intent_id,
            actor=request.context.actor,
        )
    assert_not_dispatched(atlas_engine, scheduler)


def test_observed_retry_overrun_refuses_reserved_dispatch_before_marker(atlas_engine, atlas_case, pending_dispatch):
    request, scheduler = pending_dispatch
    other_case = replace(atlas_case, execution=str(request.execution_id), source=str(request.source_id))
    other = seed_another_stage(atlas_engine, other_case, stage_key="other")
    values = seed_dispatched_run(atlas_engine, other, maximum_cost_microunits=20)
    observation = str(uuid4())
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.dispatch_observation "
                "(id,intent_id,outcome,scheduler_job,reason) VALUES (:id,:intent,'terminal',:job,'observed retries')"
            ),
            {"id": observation, "intent": values["intent"], "job": values["scheduler_job"]},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.dispatch_terminal_result "
                "(observation_id,outcome,error_class,reason_code,failure_attempts,preemption_attempts,cost_microunits) "
                "VALUES (:id,'failed','integration','application_failed',3,0,NULL)"
            ),
            {"id": observation},
        )
    with pytest.raises(CapacityExceeded) as error:
        submit_once(atlas_engine, scheduler, scheduler, request.dispatch.intent_id, actor=request.context.actor)
    assert (error.value.kind, error.value.exposure, error.value.limit) == (CapacityKind.RETRY, 4, 2)
    assert_not_dispatched(atlas_engine, scheduler)


def test_verification_event_mismatch_after_claim_refuses_qualifying_input_before_rpc(atlas_engine, pending_dispatch):
    request, scheduler = pending_dispatch
    identity = next(binding.id for binding in request.stage.bindings if binding.kind == "measurement")
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,to_state,"
                "fencing_token,actor,reason) SELECT :event,aggregate_type,aggregate_id,revision+1,revision,event_id,"
                "'verified',state,'verified',fencing_token,'service:verifier','controlled mismatched event' "
                "FROM atlas_ledger.aggregate_head WHERE aggregate_type='measurement' AND aggregate_id=:id"
            ),
            {"event": str(uuid4()), "id": str(identity)},
        )
    with pytest.raises(ExecutionConflict, match="matching verified"):
        submit_once(atlas_engine, scheduler, scheduler, request.dispatch.intent_id, actor=request.context.actor)
    assert_not_dispatched(atlas_engine, scheduler)
