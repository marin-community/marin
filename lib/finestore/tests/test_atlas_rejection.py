# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from finestore.atlas.reconciliation import OpenDispatch, RunningDispatch, reconcile_open_dispatches
from finestore.atlas.rejection import RejectedDispatch, record_rejection_usage
from finestore.atlas.types import ErrorClass
from finestore.testing.atlas import AtlasFixture
from finestore.testing.atlas_dispatch import seed_another_stage, seed_dispatched_run
from sqlalchemy import Connection, Engine, create_engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


class RejectingScheduler:
    def lookup(self, dispatch: OpenDispatch) -> RejectedDispatch:
        return RejectedDispatch(
            scheduler_job=dispatch.scheduler_job_name,
            provider="fixture-controller",
            external_receipt_id=str(dispatch.id),
            observed_at=datetime.now(UTC),
            error_class=ErrorClass.POLICY,
            reason_code="REQUEST_REJECTED_BEFORE_START",
        )


class AcceptedScheduler:
    def lookup(self, dispatch: OpenDispatch) -> RunningDispatch:
        return RunningDispatch(scheduler_job=dispatch.scheduler_job_name)


def test_definitive_prestart_rejection_records_typed_zero_and_settles_once(
    atlas_engine: Engine, atlas_case: AtlasFixture
):
    seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    reconcile_open_dispatches(atlas_engine, RejectingScheduler(), actor="service:reconciler")
    again = reconcile_open_dispatches(atlas_engine, RejectingScheduler(), actor="service:reconciler")
    assert again.terminal_intent_ids == ()
    other = seed_another_stage(atlas_engine, atlas_case, stage_key="after-rejection")
    seed_dispatched_run(atlas_engine, other, maximum_cost_microunits=100)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql(
            "SELECT state,owner FROM atlas_ledger.aggregate_head " "WHERE aggregate_type='work_item' ORDER BY state"
        ).all() == [
            ("claimed", "service:new"),
            ("failed", None),
        ]
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_rejection").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.known_zero_usage").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT cost_microunits FROM atlas_ledger.run_usage").scalar_one() == 0
        assert (
            connection.exec_driver_sql("SELECT actual_cost_microunits FROM atlas_ledger.budget_settlement").scalar_one()
            == 0
        )


def test_rejection_cannot_erase_a_previously_accepted_dispatch(atlas_engine: Engine, atlas_case: AtlasFixture):
    seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    reconcile_open_dispatches(atlas_engine, AcceptedScheduler(), actor="service:reconciler")
    with pytest.raises(DBAPIError, match="cannot follow acceptance"):
        reconcile_open_dispatches(atlas_engine, RejectingScheduler(), actor="service:reconciler")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.run_usage").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_observation").scalar_one() == 1


def terminal_readback(connection: Connection, values: dict[str, str]) -> None:
    for statement in (
        "INSERT INTO atlas_ledger.dispatch_observation (id,intent_id,outcome,scheduler_job,reason) "
        "VALUES (:observation,:intent,'terminal',:scheduler_job,'finished before first poll')",
        "INSERT INTO atlas_ledger.dispatch_terminal_result "
        "(observation_id,outcome,error_class,reason_code,failure_attempts,preemption_attempts,cost_microunits) "
        "VALUES (:observation,'failed','infra','root_failed',1,0,NULL)",
    ):
        connection.execute(text(statement), values)


def direct_rejection(connection: Connection, values: dict[str, str]) -> None:
    observation = uuid4()
    rejection = RejectedDispatch(
        scheduler_job=values["scheduler_job"],
        provider="fixture-controller",
        external_receipt_id=str(uuid4()),
        observed_at=datetime.now(UTC),
        error_class=ErrorClass.POLICY,
        reason_code="REQUEST_REJECTED_BEFORE_START",
    )
    parameters = values | {"rejection": str(observation)}
    for statement in (
        "INSERT INTO atlas_ledger.dispatch_observation (id,intent_id,outcome,scheduler_job,reason) "
        "VALUES (:rejection,:intent,'rejected',:scheduler_job,'asserted prestart rejection')",
        "INSERT INTO atlas_ledger.dispatch_terminal_result "
        "(observation_id,outcome,error_class,reason_code,failure_attempts,preemption_attempts,cost_microunits) "
        "VALUES (:rejection,'failed','policy','REQUEST_REJECTED_BEFORE_START',0,0,0)",
    ):
        connection.execute(text(statement), parameters)
    record_rejection_usage(
        connection,
        intent_id=UUID(values["intent"]),
        run_id=UUID(values["run"]),
        observation_id=observation,
        rejection=rejection,
        actor="service:reconciler",
    )


def test_direct_rejection_cannot_release_a_terminal_unknown_cost_reservation(
    atlas_engine: Engine, atlas_case: AtlasFixture
):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    with atlas_engine.begin() as connection:
        terminal_readback(connection, values)
    with pytest.raises(DBAPIError, match="pre-start rejection"):
        with atlas_engine.begin() as connection:
            direct_rejection(connection, values)
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql("SELECT cost_microunits FROM atlas_ledger.dispatch_terminal_result").scalar_one()
            is None
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.run_usage").scalar_one() == 0
        assert (
            connection.exec_driver_sql(
                "SELECT maximum_cost_microunits FROM atlas_ledger.budget_reservation"
            ).scalar_one()
            == 80
        )


def test_rejection_serializes_with_uncommitted_terminal_history(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    contender = create_engine(atlas_engine.url, connect_args={"startup_params": {"lock_timeout": "100ms"}})
    try:
        with atlas_engine.begin() as connection:
            terminal_readback(connection, values)
            with pytest.raises(DBAPIError) as error:
                with contender.begin() as other:
                    direct_rejection(other, values)
            assert error.value.orig.args[0]["C"] == "55P03"
        with pytest.raises(DBAPIError, match="pre-start rejection"):
            with contender.begin() as other:
                direct_rejection(other, values)
        with atlas_engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0
            assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_observation").scalar_one() == 1
    finally:
        contender.dispose()


def test_direct_rejection_cannot_replace_existing_usage(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.run_usage "
                "(id,run_id,external_event_id,chip_milliseconds,input_tokens,output_tokens,cost_microunits) "
                "VALUES (:id,:run,'already-metered',100,0,0,20)"
            ),
            {"id": str(uuid4()), "run": values["run"]},
        )
    with pytest.raises(DBAPIError, match="pre-start rejection"):
        with atlas_engine.begin() as connection:
            direct_rejection(connection, values)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT sum(cost_microunits) FROM atlas_ledger.run_usage").scalar_one() == 20
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0


def test_direct_rejection_cannot_follow_a_prior_rejection(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    reconcile_open_dispatches(atlas_engine, RejectingScheduler(), actor="service:reconciler")
    with pytest.raises(DBAPIError, match="pre-start rejection"):
        with atlas_engine.begin() as connection:
            direct_rejection(connection, values)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_rejection").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 1
