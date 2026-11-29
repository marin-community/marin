# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Barrier
from uuid import UUID, uuid4

import pytest
from finestore.atlas.metering import MeteringCompletion
from finestore.atlas.metering_store import register_metering_completion, settle_metered_reservation
from finestore.testing.atlas import AtlasFixture
from finestore.testing.atlas_dispatch import seed_another_stage, seed_dispatched_run
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


def final_usage(engine: Engine, values: dict[str, str], cost: int) -> None:
    values = values | {"usage": str(uuid4()), "terminal": str(uuid4()), "cost": cost}
    with engine.begin() as connection:
        for statement in (
            "INSERT INTO atlas_ledger.run_usage "
            "(id,run_id,external_event_id,chip_milliseconds,input_tokens,output_tokens,cost_microunits) "
            "VALUES (:usage,:run,:usage,100,0,0,:cost)",
            "INSERT INTO atlas_ledger.dispatch_observation (id,intent_id,outcome,scheduler_job,reason) "
            "VALUES (:terminal,:intent,'terminal',:scheduler_job,'final metering readback')",
            "INSERT INTO atlas_ledger.dispatch_terminal_result "
            "(observation_id,outcome,error_class,reason_code,failure_attempts,preemption_attempts,cost_microunits) "
            "VALUES (:terminal,'exhausted','infra','final_metering',2,0,:cost)",
        ):
            connection.execute(text(statement), values)
        completion = MeteringCompletion(
            contract_version=1,
            id=uuid4(),
            intent_id=UUID(values["intent"]),
            run_id=UUID(values["run"]),
            terminal_observation_id=UUID(values["terminal"]),
            provider="fixture-metering",
            external_receipt_id=values["terminal"],
            actual_cost_microunits=cost,
            usage_event_ids=(UUID(values["usage"]),),
            provider_completed_at=datetime.now(UTC),
        )
        register_metering_completion(connection, completion, actor="service:metering")
        settle_metered_reservation(connection, completion.id, actor="service:metering")


def test_unknown_inflight_spend_stays_reserved(atlas_engine: Engine, atlas_case: AtlasFixture):
    seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    other = seed_another_stage(atlas_engine, atlas_case, stage_key="other")
    with pytest.raises(DBAPIError, match="execution cost budget exhausted"):
        seed_dispatched_run(atlas_engine, other, maximum_cost_microunits=30)
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT sum(maximum_cost_microunits) FROM atlas_ledger.budget_reservation"
            ).scalar_one()
            == 80
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0


def test_final_usage_releases_unused_reservation_without_erasing_spend(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    final_usage(atlas_engine, values, 20)
    other = seed_another_stage(atlas_engine, atlas_case, stage_key="other")
    seed_dispatched_run(atlas_engine, other, maximum_cost_microunits=80)
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql("SELECT actual_cost_microunits FROM atlas_ledger.budget_settlement").scalar_one()
            == 20
        )
        assert connection.exec_driver_sql("SELECT sum(cost_microunits) FROM atlas_ledger.run_usage").scalar_one() == 20
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 2
        assert (
            connection.exec_driver_sql(
                "SELECT sum(maximum_cost_microunits) FROM atlas_ledger.budget_reservation"
            ).scalar_one()
            == 160
        )


def test_concurrent_reservations_cannot_exceed_shared_execution_budget(atlas_engine: Engine, atlas_case: AtlasFixture):
    other = seed_another_stage(atlas_engine, atlas_case, stage_key="other")
    barrier = Barrier(2)

    def reserve(case: AtlasFixture) -> bool:
        barrier.wait(timeout=10)
        try:
            seed_dispatched_run(atlas_engine, case, maximum_cost_microunits=60)
            return True
        except DBAPIError as error:
            assert error.orig.args[0]["C"] == "23514"
            assert "execution cost budget exhausted" in str(error)
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, (atlas_case, other)))
    assert sorted(results) == [False, True]
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT sum(maximum_cost_microunits) FROM atlas_ledger.budget_reservation"
            ).scalar_one()
            == 60
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 1


def test_observed_overspend_is_recorded_and_blocks_new_dispatch(atlas_engine: Engine, atlas_case: AtlasFixture):
    seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.run_usage "
                "(id,run_id,external_event_id,chip_milliseconds,input_tokens,output_tokens,cost_microunits) "
                "VALUES (:id,:run,'metered-overrun',100,0,0,90)"
            ),
            {"id": str(uuid4()), "run": atlas_case.run},
        )
    other = seed_another_stage(atlas_engine, atlas_case, stage_key="other")
    with pytest.raises(DBAPIError, match="execution cost budget exhausted"):
        seed_dispatched_run(atlas_engine, other, maximum_cost_microunits=20)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT sum(cost_microunits) FROM atlas_ledger.run_usage").scalar_one() == 90
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 1


def test_settlement_cannot_release_budget_without_final_usage(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    with pytest.raises(DBAPIError, match="settlement requires matching metering completion"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.budget_settlement "
                    "(intent_id,terminal_observation_id,actual_cost_microunits,actor) "
                    "VALUES (:intent,:observation,0,'service:metering')"
                ),
                values,
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0
        assert (
            connection.exec_driver_sql(
                "SELECT maximum_cost_microunits FROM atlas_ledger.budget_reservation"
            ).scalar_one()
            == 80
        )


def test_late_metering_preserves_settlement_and_automatically_adjusts_remaining_budget(
    atlas_engine: Engine, atlas_case: AtlasFixture
):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    final_usage(atlas_engine, values, 20)
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.run_usage "
                "(id,run_id,external_event_id,chip_milliseconds,input_tokens,output_tokens,cost_microunits) "
                "VALUES (:id,:run,'late-metering',100,0,0,30)"
            ),
            {"id": str(uuid4()), "run": atlas_case.run},
        )
    other = seed_another_stage(atlas_engine, atlas_case, stage_key="other")
    with pytest.raises(DBAPIError, match="execution cost budget exhausted"):
        seed_dispatched_run(atlas_engine, other, maximum_cost_microunits=60)
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql("SELECT actual_cost_microunits FROM atlas_ledger.budget_settlement").scalar_one()
            == 20
        )
        assert connection.exec_driver_sql("SELECT sum(cost_microunits) FROM atlas_ledger.run_usage").scalar_one() == 50
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_adjustment").scalar_one() == 1


def test_terminal_and_usage_without_metering_completion_cannot_settle(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    values |= {"usage": str(uuid4()), "terminal": str(uuid4())}
    with atlas_engine.begin() as connection:
        for statement in (
            "INSERT INTO atlas_ledger.run_usage "
            "(id,run_id,external_event_id,chip_milliseconds,input_tokens,output_tokens,cost_microunits) "
            "VALUES (:usage,:run,:usage,100,0,0,20)",
            "INSERT INTO atlas_ledger.dispatch_observation (id,intent_id,outcome,scheduler_job,reason) "
            "VALUES (:terminal,:intent,'terminal',:scheduler_job,'terminal readback')",
            "INSERT INTO atlas_ledger.dispatch_terminal_result "
            "(observation_id,outcome,error_class,reason_code,failure_attempts,preemption_attempts,cost_microunits) "
            "VALUES (:terminal,'exhausted','infra','terminal',2,0,20)",
        ):
            connection.execute(text(statement), values)
    with pytest.raises(DBAPIError, match="metering"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.budget_settlement "
                    "(intent_id,terminal_observation_id,actual_cost_microunits,actor) "
                    "VALUES (:intent,:terminal,20,'service:metering')"
                ),
                values,
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0
