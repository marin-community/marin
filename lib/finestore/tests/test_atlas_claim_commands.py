# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from datetime import timedelta
from uuid import uuid4

import pytest
from finestore.atlas.claim_control import PostgresClaimControl
from finestore.atlas.dispatch_claims import (
    NativeAttempt,
    claim_dispatch,
    expire_dispatch_claims,
    request_dispatch,
)
from finestore.atlas.execution_reconciliation import ClaimReconciliation
from finestore.atlas.execution_service import ExecutionService
from finestore.atlas.finish_stage import finish_stage
from finestore.atlas.transactions import command_transaction
from finestore.testing.atlas_claims import set_dispatch_clock
from finestore.testing.atlas_execution import (
    LocalPayloadVerifier,
    ScratchIntake,
    completion_request,
    execution_request,
    output_request,
)
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker
ACTOR = "service:execution"


def test_claimed_commands_commit_and_replay_after_dispatch_success(atlas_engine, atlas_case, tmp_path):
    service = ExecutionService(
        atlas_engine,
        ClaimReconciliation(atlas_engine),
        LocalPayloadVerifier(tmp_path),
        ScratchIntake(atlas_engine),
        ACTOR,
    )
    with atlas_engine.begin() as connection:
        start = execution_request(connection, atlas_case)
    started = service.start_work(start)
    with atlas_engine.begin() as connection:
        submitted = request_dispatch(connection, start.dispatch.intent_id, actor=ACTOR)
    held = claim_dispatch(
        atlas_engine,
        submitted.request_id,
        generation=submitted.generation,
        job_name=submitted.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        incarnation_id=uuid4(),
        actor=ACTOR,
    )
    assert held is not None
    command = output_request(start, started.lease, tmp_path)
    # Missing fencing fails at the database write boundary, leaving no receipt.
    with pytest.raises(DBAPIError):
        service.register_output(command)
    command = command.model_copy(update={"context": command.context.model_copy(update={"dispatch_fence": held.fence()})})
    registered = service.register_output(command)
    finish = completion_request(start, started.lease, registered.registration_id)
    finish = finish.model_copy(update={"context": finish.context.model_copy(update={"dispatch_fence": held.fence()})})
    result = service.finish_stage(finish)
    assert service.finish_stage(finish) == result
    assert service.register_output(command) == registered
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state FROM atlas_ledger.dispatch_claim").scalar_one() == "SUCCEEDED"
        assert connection.execute(
            text(
                "SELECT state,owner,lease_expires_at FROM atlas_ledger.aggregate_head "
                "WHERE aggregate_type='work_item' AND aggregate_id=:work"
            ),
            {"work": str(start.work_item_id)},
        ).one() == ("completed", None, None)
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 1


def test_committed_completion_recovers_without_job_exit_or_provider_read(atlas_engine, atlas_case, tmp_path):
    service = ExecutionService(
        atlas_engine,
        ClaimReconciliation(atlas_engine),
        LocalPayloadVerifier(tmp_path),
        ScratchIntake(atlas_engine),
        ACTOR,
    )
    with atlas_engine.begin() as connection:
        start = execution_request(connection, atlas_case)
    started = service.start_work(start)
    with atlas_engine.begin() as connection:
        submitted = request_dispatch(connection, start.dispatch.intent_id, actor=ACTOR)
    control = PostgresClaimControl(atlas_engine, ACTOR)
    held = control.claim(
        submitted.request_id,
        submitted.generation,
        submitted.job_name,
        NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
    )
    assert held is not None and held.lease_expires_at is not None
    command = output_request(start, started.lease, tmp_path)
    command = command.model_copy(update={"context": command.context.model_copy(update={"dispatch_fence": held.fence()})})
    registered = service.register_output(command)
    finish = completion_request(start, started.lease, registered.registration_id)
    finish = finish.model_copy(update={"context": finish.context.model_copy(update={"dispatch_fence": held.fence()})})
    # Commit the command, then lose the process before the separate dispatch result.
    with command_transaction(atlas_engine, finish, authenticated_actor=ACTOR) as transaction:
        finish_stage(transaction, finish)
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, held.lease_expires_at + timedelta(seconds=1))
    assert expire_dispatch_claims(atlas_engine) == ()
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state FROM atlas_ledger.dispatch_claim").scalar_one() == "SUCCEEDED"
