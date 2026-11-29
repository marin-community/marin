# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from uuid import uuid4

import pytest
from finestore.testing.atlas import AtlasFixture, take_over
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


def dispatched_run(engine: Engine, case: AtlasFixture) -> dict[str, str]:
    take_over(engine, case)
    values = {name: str(uuid4()) for name in ("request", "intent", "observation", "event")}
    values |= {"work": case.work, "run": case.run, "execution": case.execution, "policy": case.policy}
    with engine.begin() as connection:
        values["lease"] = str(
            connection.execute(
                text(
                    "SELECT event_id FROM atlas_ledger.aggregate_head WHERE "
                    "aggregate_type='work_item' AND aggregate_id=:work"
                ),
                values,
            ).scalar_one()
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.command_receipt (request_id,command,request_sha256,actor,policy_id) "
                "VALUES (:request,'start_work',repeat('a',64),'service:new',:policy)"
            ),
            values,
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.start_work_result "
                "(request_id,execution_id,run_id,work_item_id,lease_event_id) VALUES "
                "(:request,:execution,:run,:work,:lease)"
            ),
            values,
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.dispatch_intent "
                "(id,execution_id,run_id,command_request_id,target_cluster,entrypoint_definition_id,"
                "request_sha256,work_item_id,fencing_token,owner) VALUES "
                "(:intent,:execution,:run,:request,'fixture',:policy,repeat('a',64),:work,2,'service:new')"
            ),
            values,
        )
    return values


def reconcile(engine: Engine, values: dict[str, str], outcome: str, event: str) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.dispatch_observation (id,intent_id,outcome,scheduler_job,reason) "
                "VALUES (:observation,:intent,'terminal','/fixture/root','scheduler terminal readback')"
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
                "'service:reconciler','terminal scheduler reconciliation','/fixture/root','infra',:observation)"
            ),
            values | {"terminal": event},
        )


def test_final_root_exhaustion_releases_work_and_cannot_be_reclaimed(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = dispatched_run(atlas_engine, atlas_case)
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
    values = dispatched_run(atlas_engine, atlas_case)
    with pytest.raises(DBAPIError, match="matching terminal dispatch"):
        reconcile(atlas_engine, values, "succeeded", "completed")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state FROM atlas_ledger.aggregate_head").scalar_one() == "claimed"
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
