# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from finestore.atlas.commands import RegisterOutput
from finestore.atlas.transactions import (
    CommandAuthorityError,
    CommandTransaction,
    RequestConflict,
    command_transaction,
)
from finestore.atlas.types import CommandContext, Lease, VerifiedObject
from finestore.testing.atlas import AtlasFixture, take_over, verify_artifact
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


@pytest.fixture
def output_command(atlas_engine: Engine, atlas_case: AtlasFixture) -> RegisterOutput:
    take_over(atlas_engine, atlas_case)
    verify_artifact(atlas_engine, atlas_case)
    with atlas_engine.connect() as connection:
        lease = connection.execute(
            text("SELECT * FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item' AND aggregate_id=:work"),
            {"work": atlas_case.work},
        ).one()
    return RegisterOutput(
        context=CommandContext(
            contract_version=2,
            dispatch_fence=None,
            request_id=uuid4(),
            actor="service:new",
            policy_id=UUID(atlas_case.policy),
            policy_sha256="b" * 64,
        ),
        lease=Lease(
            work_item_id=UUID(atlas_case.work),
            revision=lease.revision,
            fencing_token=lease.fencing_token,
            owner=lease.owner,
            expires_at=lease.lease_expires_at,
        ),
        run_id=UUID(atlas_case.run),
        stage_key="convert",
        role="tasks",
        object=VerifiedObject(
            artifact_id=UUID(atlas_case.artifact),
            uri="s3://fixture/tasks",
            region="fixture",
            object_version="1",
            sha256="a" * 64,
            bytes=20,
            rows=2,
            output_contract_id=UUID(atlas_case.contract),
            verified_at=datetime.now(UTC),
        ),
        group_artifact_id=None,
        source_version=None,
        population=None,
    )


def record_candidate(transaction: CommandTransaction, command: RegisterOutput) -> UUID:
    """Use an actual fenced typed result as the transaction's observable effect."""
    registration = uuid4()
    values = {
        "request": str(command.context.request_id),
        "registration": str(registration),
        "artifact": str(command.object.artifact_id),
        "run": str(command.run_id),
        "role": command.role,
        "work": str(command.lease.work_item_id),
        "fence": command.lease.fencing_token,
        "owner": command.lease.owner,
    }
    transaction.connection.execute(
        text(
            "INSERT INTO atlas_ledger.output_registration "
            "(id,artifact_id,run_id,role,verification_event_id,work_item_id,fencing_token,owner) "
            "SELECT :registration,:artifact,:run,:role,event_id,:work,:fence,:owner "
            "FROM atlas_ledger.aggregate_head WHERE aggregate_type='artifact' AND aggregate_id=:artifact"
        ),
        values,
    )
    transaction.connection.execute(
        text(
            "INSERT INTO atlas_ledger.register_output_result (request_id,registration_id) "
            "VALUES (:request,:registration)"
        ),
        values,
    )
    return registration


def test_command_retry_returns_original_receipt_and_effect(atlas_engine: Engine, output_command: RegisterOutput):
    with command_transaction(atlas_engine, output_command, authenticated_actor="service:new") as transaction:
        assert not transaction.replayed
        registration = record_candidate(transaction, output_command)
        original = transaction.receipt()
    with command_transaction(atlas_engine, output_command, authenticated_actor="service:new") as transaction:
        assert transaction.replayed
        assert transaction.receipt() == original
        assert str(
            transaction.connection.execute(
                text("SELECT registration_id FROM atlas_ledger.register_output_result WHERE request_id=:request"),
                {"request": str(original.request_id)},
            ).scalar_one()
        ) == str(registration)
        assert (
            transaction.connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.output_registration").scalar_one()
            == 1
        )


def test_changed_request_id_content_preserves_original_result(atlas_engine: Engine, output_command: RegisterOutput):
    with command_transaction(atlas_engine, output_command, authenticated_actor="service:new") as transaction:
        registration = record_candidate(transaction, output_command)
    changed = output_command.model_copy(update={"role": "different"})
    with pytest.raises(RequestConflict):
        with command_transaction(atlas_engine, changed, authenticated_actor="service:new"):
            pytest.fail("conflicting request entered the write scope")
    with atlas_engine.connect() as connection:
        assert str(
            connection.exec_driver_sql("SELECT registration_id FROM atlas_ledger.register_output_result").scalar_one()
        ) == str(registration)
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.command_receipt").scalar_one() == 1


def test_failed_command_rolls_back_receipt_and_effect_then_can_retry(
    atlas_engine: Engine, output_command: RegisterOutput
):
    with pytest.raises(RuntimeError, match="interrupted"):
        with command_transaction(atlas_engine, output_command, authenticated_actor="service:new") as transaction:
            record_candidate(transaction, output_command)
            raise RuntimeError("interrupted before commit")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.command_receipt").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.output_registration").scalar_one() == 0
    with command_transaction(atlas_engine, output_command, authenticated_actor="service:new") as transaction:
        assert not transaction.replayed
        record_candidate(transaction, output_command)


def test_missing_typed_result_rolls_back_receipt(atlas_engine: Engine, output_command: RegisterOutput):
    with pytest.raises(DBAPIError, match="missing typed command result"):
        with command_transaction(atlas_engine, output_command, authenticated_actor="service:new"):
            pass
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.command_receipt").scalar_one() == 0


def test_duplicate_request_waits_for_owner_transaction(atlas_engine: Engine, output_command: RegisterOutput):
    contender = create_engine(atlas_engine.url, connect_args={"startup_params": {"lock_timeout": "100ms"}})
    try:
        with command_transaction(atlas_engine, output_command, authenticated_actor="service:new") as transaction:
            registration = record_candidate(transaction, output_command)
            with pytest.raises(DBAPIError) as error:
                with command_transaction(contender, output_command, authenticated_actor="service:new"):
                    pytest.fail("duplicate request bypassed its uncommitted owner")
            assert error.value.orig.args[0]["C"] == "55P03"
        with command_transaction(contender, output_command, authenticated_actor="service:new") as transaction:
            assert transaction.replayed
            assert str(
                transaction.connection.exec_driver_sql(
                    "SELECT registration_id FROM atlas_ledger.register_output_result"
                ).scalar_one()
            ) == str(registration)
    finally:
        contender.dispose()


@pytest.mark.parametrize("mismatch", ["actor", "policy"])
def test_request_authority_mismatch_creates_no_receipt(
    atlas_engine: Engine, output_command: RegisterOutput, mismatch: str
):
    context = (
        output_command.context.model_copy(update={"policy_sha256": "c" * 64})
        if mismatch == "policy"
        else output_command.context
    )
    command = output_command.model_copy(update={"context": context})
    with pytest.raises(CommandAuthorityError):
        with command_transaction(
            atlas_engine, command, authenticated_actor="service:other" if mismatch == "actor" else "service:new"
        ):
            pytest.fail("unverified authority entered the write scope")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.command_receipt").scalar_one() == 0


def test_policy_retirement_cannot_race_a_command_commit(atlas_engine: Engine, output_command: RegisterOutput):
    contender = create_engine(atlas_engine.url, connect_args={"startup_params": {"lock_timeout": "100ms"}})
    retirement = text(
        "INSERT INTO atlas_ledger.definition_retirement (definition_id,reason_code,reason_text,actor) "
        "VALUES (:id,'policy_replaced','replacement policy is required','service:policy')"
    )
    try:
        with command_transaction(atlas_engine, output_command, authenticated_actor="service:new") as transaction:
            record_candidate(transaction, output_command)
            with pytest.raises(DBAPIError) as error:
                with contender.begin() as other:
                    other.execute(retirement, {"id": str(output_command.context.policy_id)})
            assert error.value.orig.args[0]["C"] == "55P03"
        with contender.begin() as other:
            other.execute(retirement, {"id": str(output_command.context.policy_id)})
        context = output_command.context.model_copy(update={"request_id": uuid4()})
        new_request = output_command.model_copy(update={"context": context})
        with pytest.raises(CommandAuthorityError):
            with command_transaction(atlas_engine, new_request, authenticated_actor="service:new"):
                pytest.fail("new command accepted the retired policy")
        with command_transaction(atlas_engine, output_command, authenticated_actor="service:new") as replay:
            assert replay.replayed
        with atlas_engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.command_receipt").scalar_one() == 1
            assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.output_registration").scalar_one() == 1
    finally:
        contender.dispose()
