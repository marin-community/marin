# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from uuid import uuid4

import pytest
from finestore.atlas.reconciliation import (
    DispatchScheduler,
    OpenDispatch,
    RootOutcome,
    RunningDispatch,
    TerminalDispatch,
    UnresolvedDispatch,
    reconcile_open_dispatches,
)
from finestore.atlas.types import ErrorClass
from finestore.testing.atlas import AtlasFixture
from finestore.testing.atlas_dispatch import seed_dispatched_run
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


def reconcile(engine: Engine, values: dict[str, str], outcome: str, event: str) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.dispatch_observation (id,intent_id,outcome,scheduler_job,reason) "
                "VALUES (:observation,:intent,'terminal',:scheduler_job,'scheduler terminal readback')"
            ),
            values,
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.dispatch_terminal_result "
                "(observation_id,outcome,error_class,reason_code,failure_attempts,preemption_attempts,cost_microunits) "
                "VALUES (:observation,:outcome,'infra','final_root_result',1,0,10)"
            ),
            values | {"outcome": outcome},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,"
                "to_state,fencing_token,actor,reason,scheduler_job,error_class,reconciliation_observation_id) "
                "VALUES (:event,'work_item',:work,3,2,:lease,:terminal,'claimed',:terminal,2,"
                "'service:reconciler','terminal scheduler reconciliation',:scheduler_job,'infra',:observation)"
            ),
            values | {"terminal": event},
        )


def test_final_root_exhaustion_releases_work_and_cannot_be_reclaimed(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    reconcile(atlas_engine, values, "exhausted", "budget_exhausted")
    with atlas_engine.connect() as connection:
        assert connection.execute(
            text(
                "SELECT state,owner,lease_expires_at FROM atlas_ledger.aggregate_head "
                "WHERE aggregate_type='work_item' AND aggregate_id=:work"
            ),
            values,
        ).one() == ("budget_exhausted", None, None)
    with pytest.raises(DBAPIError, match="terminal aggregate cannot transition"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.transition "
                    "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,"
                    "to_state,fencing_token,actor,reason,owner,lease_expires_at) VALUES "
                    "(:id,'work_item',:work,4,3,:event,'claimed','budget_exhausted','claimed',3,"
                    "'service:new','illegal restart','service:new',clock_timestamp()+interval '1 hour')"
                ),
                values | {"id": str(uuid4())},
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_terminal_result").scalar_one() == 1


def test_scheduler_success_without_finish_stage_cannot_complete_work(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    with pytest.raises(DBAPIError, match="matching terminal dispatch"):
        reconcile(atlas_engine, values, "succeeded", "completed")
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT state FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item'"
            ).scalar_one()
            == "claimed"
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_terminal_result").scalar_one() == 0


def test_unleased_work_cannot_skip_to_completed(atlas_engine: Engine, atlas_case: AtlasFixture):
    work = str(uuid4())
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.work_item (id,execution_id,kind,priority,idempotency_key) "
                "VALUES (:work,:execution,'review',1,:work)"
            ),
            {"work": work, "execution": atlas_case.execution},
        )
        connection.execute(
            text("INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) VALUES ('work_item',:work)"),
            {"work": work},
        )
    with pytest.raises(DBAPIError, match="active lease or reconciliation"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.transition "
                    "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,to_state,"
                    "fencing_token,actor,reason) VALUES (:id,'work_item',:work,1,0,'completed',"
                    "'uninitialized','completed',0,'service:intruder','no lease')"
                ),
                {"id": str(uuid4()), "work": work},
            )
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT revision FROM atlas_ledger.aggregate_head WHERE aggregate_id=:work"), {"work": work}
            ).scalar_one()
            == 0
        )


class SchedulerReadback:
    """Stateful external scheduler boundary; the ledger and its locks remain real."""

    def __init__(self, state: UnresolvedDispatch | RunningDispatch | TerminalDispatch):
        self.state = state

    def lookup(self, dispatch: OpenDispatch) -> UnresolvedDispatch | RunningDispatch | TerminalDispatch:
        return self.state


def terminal_root(outcome: RootOutcome, scheduler_job: str) -> TerminalDispatch:
    return TerminalDispatch(
        scheduler_job=scheduler_job,
        outcome=outcome,
        error_class=None if outcome == RootOutcome.SUCCEEDED else ErrorClass.INFRA,
        reason_code="scheduler_terminal",
        failure_attempts=2,
        preemption_attempts=1,
        cost_microunits=30,
    )


def completed_stage(engine: Engine, values: dict[str, str]) -> None:
    values = values | {"finish_request": str(uuid4()), "completion": str(uuid4())}
    with engine.begin() as connection:
        for statement in (
            "INSERT INTO atlas_ledger.command_receipt (request_id,command,request_sha256,actor,policy_id) "
            "VALUES (:finish_request,'finish_stage',repeat('a',64),'service:new',:policy)",
            "INSERT INTO atlas_ledger.stage_completion "
            "(id,execution_id,stage_key,run_id,generation,command_request_id,reuse_key,"
            "work_item_id,fencing_token,owner) "
            "VALUES (:completion,:execution,'convert',:run,1,:finish_request,repeat('b',64),:work,2,'service:new')",
            "INSERT INTO atlas_ledger.finish_stage_result (request_id,completion_id) VALUES "
            "(:finish_request,:completion)",
        ):
            connection.execute(text(statement), values)


def test_pull_reconciliation_records_exhaustion_once_and_releases_work(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    scheduler = SchedulerReadback(terminal_root(RootOutcome.EXHAUSTED, values["scheduler_job"]))
    first = reconcile_open_dispatches(atlas_engine, scheduler, actor="service:reconciler")
    again = reconcile_open_dispatches(atlas_engine, scheduler, actor="service:reconciler")
    assert tuple(map(str, first.terminal_intent_ids)) == (values["intent"],)
    assert again.terminal_intent_ids == ()
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql(
            "SELECT state,owner,lease_expires_at FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item'"
        ).one() == (
            "budget_exhausted",
            None,
            None,
        )
        assert connection.exec_driver_sql(
            "SELECT outcome,failure_attempts,preemption_attempts,cost_microunits FROM "
            "atlas_ledger.dispatch_terminal_result"
        ).one() == ("exhausted", 2, 1, 30)
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_observation").scalar_one() == 1


def test_ambiguous_dispatch_stays_unresolved_until_scheduler_readback(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    scheduler = SchedulerReadback(UnresolvedDispatch(reason="lookup_temporarily_unavailable"))
    result = reconcile_open_dispatches(atlas_engine, scheduler, actor="service:reconciler")
    reconcile_open_dispatches(atlas_engine, scheduler, actor="service:reconciler")
    assert tuple(map(str, result.unresolved_intent_ids)) == (values["intent"],)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql(
            "SELECT state,owner FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item'"
        ).one() == (
            "claimed",
            "service:new",
        )
        assert (
            connection.exec_driver_sql("SELECT outcome FROM atlas_ledger.dispatch_observation").scalar_one()
            == "ambiguous"
        )
    scheduler.state = terminal_root(RootOutcome.EXHAUSTED, values["scheduler_job"])
    reconcile_open_dispatches(atlas_engine, scheduler, actor="service:reconciler")
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT state FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item'"
            ).scalar_one()
            == "budget_exhausted"
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_observation").scalar_one() == 2


@pytest.mark.parametrize("has_receipt", [False, True])
def test_scheduler_exit_zero_requires_committed_stage_receipt(
    atlas_engine: Engine, atlas_case: AtlasFixture, has_receipt: bool
):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    if has_receipt:
        completed_stage(atlas_engine, values)
    reconcile_open_dispatches(
        atlas_engine,
        SchedulerReadback(terminal_root(RootOutcome.SUCCEEDED, values["scheduler_job"])),
        actor="service:reconciler",
    )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql(
            "SELECT state,owner FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item'"
        ).one() == (
            "completed" if has_receipt else "failed",
            None,
        )
        assert connection.exec_driver_sql(
            "SELECT outcome,error_class,reason_code FROM atlas_ledger.dispatch_terminal_result"
        ).one() == (
            ("succeeded", None, "scheduler_terminal")
            if has_receipt
            else ("failed", "integration", "root_exit_without_completion")
        )


def test_late_old_root_does_not_release_a_new_lease_holder(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    released, claimed = str(uuid4()), str(uuid4())
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,to_state,"
                "fencing_token,actor,reason) VALUES (:id,'work_item',:work,3,2,:lease,'released','claimed','released',"
                "2,'service:new','handoff')"
            ),
            values | {"id": released},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,to_state,"
                "fencing_token,actor,reason,owner,lease_expires_at) VALUES "
                "(:id,'work_item',:work,4,3,:prior,'claimed','released','claimed',3,'service:next','takeover',"
                "'service:next',clock_timestamp()+interval '1 hour')"
            ),
            values | {"id": claimed, "prior": released},
        )
    reconcile_open_dispatches(
        atlas_engine,
        SchedulerReadback(terminal_root(RootOutcome.EXHAUSTED, values["scheduler_job"])),
        actor="service:reconciler",
    )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql(
            "SELECT state,owner,fencing_token,revision FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item'"
        ).one() == (
            "claimed",
            "service:next",
            3,
            4,
        )
        assert (
            connection.exec_driver_sql("SELECT outcome FROM atlas_ledger.dispatch_terminal_result").scalar_one()
            == "exhausted"
        )


class LockCheckingScheduler:
    def __init__(self, engine: Engine):
        self.engine = engine

    def lookup(self, dispatch: OpenDispatch) -> RunningDispatch:
        with self.engine.begin() as connection:
            connection.execute(
                text("SELECT id FROM atlas_ledger.dispatch_intent WHERE id=:id FOR UPDATE NOWAIT"),
                {"id": str(dispatch.id)},
            ).one()
            connection.execute(
                text(
                    "SELECT aggregate_id FROM atlas_ledger.aggregate_head "
                    "WHERE aggregate_type='work_item' AND aggregate_id=:work FOR UPDATE NOWAIT"
                ),
                {"work": str(dispatch.work_item_id)},
            ).one()
        return RunningDispatch(scheduler_job=dispatch.scheduler_job_name)


def test_scheduler_lookup_does_not_hold_database_locks(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    scheduler: DispatchScheduler = LockCheckingScheduler(atlas_engine)
    reconcile_open_dispatches(atlas_engine, scheduler, actor="service:reconciler")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql(
            "SELECT outcome,scheduler_job FROM atlas_ledger.dispatch_observation"
        ).one() == (
            "reconciled",
            values["scheduler_job"],
        )
        assert (
            connection.exec_driver_sql(
                "SELECT state FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item'"
            ).scalar_one()
            == "claimed"
        )


@pytest.mark.parametrize("state", ["running", "terminal"])
def test_wrong_scheduler_job_cannot_terminate_work(atlas_engine: Engine, atlas_case: AtlasFixture, state: str):
    seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    wrong_job = (
        RunningDispatch(scheduler_job="/different/root")
        if state == "running"
        else terminal_root(RootOutcome.EXHAUSTED, "/different/root")
    )
    with pytest.raises(ValueError, match="scheduler job identity"):
        reconcile_open_dispatches(atlas_engine, SchedulerReadback(wrong_job), actor="service:reconciler")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_terminal_result").scalar_one() == 0
        assert (
            connection.exec_driver_sql(
                "SELECT state FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item'"
            ).scalar_one()
            == "claimed"
        )


def test_unknown_terminal_cost_releases_work_but_retains_reservation(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    terminal = TerminalDispatch(
        scheduler_job=values["scheduler_job"],
        outcome=RootOutcome.EXHAUSTED,
        error_class=ErrorClass.INFRA,
        reason_code="final_root_retry",
        failure_attempts=2,
        preemption_attempts=0,
        cost_microunits=None,
    )
    reconcile_open_dispatches(atlas_engine, SchedulerReadback(terminal), actor="service:reconciler")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql(
            "SELECT state,owner FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item'"
        ).one() == ("budget_exhausted", None)
        assert (
            connection.exec_driver_sql("SELECT cost_microunits FROM atlas_ledger.dispatch_terminal_result").scalar_one()
            is None
        )
        assert (
            connection.exec_driver_sql(
                "SELECT maximum_cost_microunits FROM atlas_ledger.budget_reservation"
            ).scalar_one()
            == 80
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0


class AddressedScheduler:
    def __init__(self, jobs: dict[str, TerminalDispatch]):
        self.jobs = jobs

    def lookup(self, dispatch: OpenDispatch) -> TerminalDispatch:
        return self.jobs[dispatch.scheduler_job_name]


def test_replacement_caller_reconciles_original_parent_namespace(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    original_job = values["scheduler_job"]
    scheduler = AddressedScheduler({original_job: terminal_root(RootOutcome.EXHAUSTED, original_job)})
    reconcile_open_dispatches(atlas_engine, scheduler, actor="service:replacement-parent")
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql("SELECT scheduler_job FROM atlas_ledger.dispatch_observation").scalar_one()
            == original_job
        )
        assert (
            connection.exec_driver_sql(
                "SELECT actor FROM atlas_ledger.transition WHERE reconciliation_observation_id IS NOT NULL"
            ).scalar_one()
            == "service:replacement-parent"
        )
        assert (
            connection.exec_driver_sql(
                "SELECT state FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item'"
            ).scalar_one()
            == "budget_exhausted"
        )


def test_database_rejects_wrong_job_readback(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    with pytest.raises(DBAPIError, match="scheduler job identity"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.dispatch_observation (id,intent_id,outcome,scheduler_job,reason) "
                    "VALUES (:observation,:intent,'terminal','/wrong/parent','mismatched readback')"
                ),
                values,
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_observation").scalar_one() == 0


def test_terminal_observation_cannot_commit_without_typed_result(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    with pytest.raises(DBAPIError):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.dispatch_observation (id,intent_id,outcome,scheduler_job,reason) "
                    "VALUES (:observation,:intent,'terminal',:scheduler_job,'partial terminal receipt')"
                ),
                values,
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_observation").scalar_one() == 0
