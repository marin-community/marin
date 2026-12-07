# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from finestore.atlas.metering import MeteringCompletion
from finestore.atlas.metering_store import register_metering_completion, settle_metered_reservation
from finestore.atlas.reconciliation import OpenDispatch, RootOutcome, TerminalDispatch, reconcile_open_dispatches
from finestore.atlas.types import ErrorClass
from finestore.testing.atlas import AtlasFixture
from finestore.testing.atlas_dispatch import seed_another_stage, seed_dispatched_run
from sqlalchemy import Connection, Engine, create_engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


class UnpricedRoot:
    def lookup(self, dispatch: OpenDispatch) -> TerminalDispatch:
        return TerminalDispatch(
            scheduler_job=dispatch.scheduler_job_name,
            outcome=RootOutcome.EXHAUSTED,
            error_class=ErrorClass.INFRA,
            reason_code="root_retries_exhausted",
            failure_attempts=2,
            preemption_attempts=0,
            cost_microunits=None,
        )


def usage_event(connection: Connection, run_id: UUID, cost: int) -> UUID:
    event = uuid4()
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.run_usage "
            "(id,run_id,external_event_id,chip_milliseconds,input_tokens,output_tokens,cost_microunits) "
            "VALUES (:id,:run,:external,100,0,0,:cost)"
        ),
        {"id": str(event), "run": str(run_id), "external": str(event), "cost": cost},
    )
    return event


def metering_receipt(engine: Engine, case: AtlasFixture, *, costs: tuple[int, ...]) -> MeteringCompletion:
    values = seed_dispatched_run(engine, case, maximum_cost_microunits=80)
    reconcile_open_dispatches(engine, UnpricedRoot(), actor="service:reconciler")
    with engine.begin() as connection:
        terminal = connection.exec_driver_sql(
            "SELECT observation_id FROM atlas_ledger.dispatch_terminal_result"
        ).scalar_one()
        events = tuple(usage_event(connection, UUID(case.run), cost) for cost in costs)
    return MeteringCompletion(
        contract_version=1,
        id=uuid4(),
        intent_id=UUID(values["intent"]),
        run_id=UUID(case.run),
        terminal_observation_id=terminal,
        provider="fixture-metering",
        external_receipt_id=str(uuid4()),
        actual_cost_microunits=sum(costs),
        usage_event_ids=events,
        provider_completed_at=datetime.now(UTC),
    )


@pytest.fixture
def completion(atlas_engine: Engine, atlas_case: AtlasFixture) -> MeteringCompletion:
    return metering_receipt(atlas_engine, atlas_case, costs=(20, 10))


@pytest.mark.parametrize("costs", [(20, 10), (0,)])
def test_final_metering_settles_unknown_terminal_cost_without_rewriting_it(
    atlas_engine: Engine, atlas_case: AtlasFixture, costs: tuple[int, ...]
):
    receipt = metering_receipt(atlas_engine, atlas_case, costs=costs)
    with atlas_engine.begin() as connection:
        register_metering_completion(connection, receipt, actor="service:metering")
        settle_metered_reservation(connection, receipt.id, actor="service:metering")
    other = seed_another_stage(atlas_engine, atlas_case, stage_key="after-metering")
    seed_dispatched_run(atlas_engine, other, maximum_cost_microunits=100 - sum(costs))
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql("SELECT cost_microunits FROM atlas_ledger.dispatch_terminal_result").scalar_one()
            is None
        )
        assert connection.exec_driver_sql(
            "SELECT actual_cost_microunits FROM atlas_ledger.budget_settlement"
        ).scalar_one() == sum(costs)
        assert connection.exec_driver_sql(
            "SELECT count(*) FROM atlas_ledger.metering_completion_usage"
        ).scalar_one() == len(costs)
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_adjustment").scalar_one() == 0


@pytest.mark.parametrize("defect", ["wrong_total", "missing_event"])
def test_incomplete_or_inconsistent_metering_cannot_release_budget(
    atlas_engine: Engine, completion: MeteringCompletion, defect: str
):
    bad = completion.model_copy(
        update=(
            {"actual_cost_microunits": 31}
            if defect == "wrong_total"
            else {"usage_event_ids": completion.usage_event_ids[:1], "actual_cost_microunits": 20}
        )
    )
    with pytest.raises(DBAPIError, match="metering completion requires exact final usage"):
        with atlas_engine.begin() as connection:
            register_metering_completion(connection, bad, actor="service:metering")
            settle_metered_reservation(connection, bad.id, actor="service:metering")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.metering_completion").scalar_one() == 0
        assert (
            connection.exec_driver_sql(
                "SELECT maximum_cost_microunits FROM atlas_ledger.budget_reservation"
            ).scalar_one()
            == 80
        )


def test_metering_cannot_cite_another_runs_usage(
    atlas_engine: Engine, atlas_case: AtlasFixture, completion: MeteringCompletion
):
    other = seed_another_stage(atlas_engine, atlas_case, stage_key="other")
    with atlas_engine.begin() as connection:
        foreign_event = usage_event(connection, UUID(other.run), 30)
    bad = completion.model_copy(update={"usage_event_ids": (foreign_event,)})
    with pytest.raises(DBAPIError) as error:
        with atlas_engine.begin() as connection:
            register_metering_completion(connection, bad, actor="service:metering")
    assert error.value.orig.args[0]["C"] == "23503"
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.metering_completion").scalar_one() == 0


def test_metering_receipt_is_sealed_and_late_usage_before_settlement_is_adjusted(
    atlas_engine: Engine, completion: MeteringCompletion
):
    with atlas_engine.begin() as connection:
        register_metering_completion(connection, completion, actor="service:metering")
    with atlas_engine.begin() as connection:
        late = usage_event(connection, completion.run_id, 5)
    with pytest.raises(DBAPIError, match="fact children are already sealed"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.metering_completion_usage (completion_id,usage_id,run_id) "
                    "VALUES (:receipt,:usage,:run)"
                ),
                {"receipt": str(completion.id), "usage": str(late), "run": str(completion.run_id)},
            )
    with atlas_engine.begin() as connection:
        settle_metered_reservation(connection, completion.id, actor="service:metering")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT usage_id FROM atlas_ledger.budget_adjustment").scalar_one() == late
        assert (
            connection.exec_driver_sql("SELECT actual_cost_microunits FROM atlas_ledger.budget_settlement").scalar_one()
            == 30
        )
        assert connection.exec_driver_sql("SELECT sum(cost_microunits) FROM atlas_ledger.run_usage").scalar_one() == 35


def test_metering_snapshot_serializes_with_concurrent_usage(atlas_engine: Engine, completion: MeteringCompletion):
    contender = create_engine(atlas_engine.url, connect_args={"startup_params": {"lock_timeout": "100ms"}})
    try:
        with atlas_engine.begin() as connection:
            register_metering_completion(connection, completion, actor="service:metering")
            with pytest.raises(DBAPIError) as error:
                with contender.begin() as other:
                    usage_event(other, completion.run_id, 5)
            assert error.value.orig.args[0]["C"] == "55P03"
        with contender.begin() as other:
            late = usage_event(other, completion.run_id, 5)
        with atlas_engine.begin() as connection:
            settle_metered_reservation(connection, completion.id, actor="service:metering")
        with atlas_engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT usage_id FROM atlas_ledger.budget_adjustment").scalar_one() == late
    finally:
        contender.dispose()


def test_original_metered_usage_cannot_be_mislabelled_as_a_late_adjustment(
    atlas_engine: Engine, completion: MeteringCompletion
):
    with atlas_engine.begin() as connection:
        register_metering_completion(connection, completion, actor="service:metering")
        settle_metered_reservation(connection, completion.id, actor="service:metering")
    with pytest.raises(DBAPIError, match="budget adjustment must cite late usage"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text("INSERT INTO atlas_ledger.budget_adjustment (usage_id,intent_id) VALUES (:usage,:intent)"),
                {"usage": str(completion.usage_event_ids[0]), "intent": str(completion.intent_id)},
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_adjustment").scalar_one() == 0
