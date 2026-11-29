# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from uuid import uuid4

import pytest
from finestore.testing.atlas import verify_artifact
from finestore.testing.atlas_dispatch import seed_dispatched_run
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


@pytest.mark.parametrize("fact", ["output", "completion"])
def test_new_owner_cannot_relabel_an_old_remote_run_at_the_database_boundary(atlas_engine, atlas_case, fact):
    seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=20)
    verification = verify_artifact(atlas_engine, atlas_case)
    released, claimed, request, completion = (str(uuid4()) for _ in range(4))
    values = {
        "work": atlas_case.work,
        "run": atlas_case.run,
        "artifact": atlas_case.artifact,
        "policy": atlas_case.policy,
        "execution": atlas_case.execution,
        "verification": verification,
        "released": released,
        "claimed": claimed,
        "request": request,
        "completion": completion,
        "registration": str(uuid4()),
    }
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,to_state,"
                "fencing_token,actor,reason) SELECT :released,'work_item',:work,revision+1,revision,event_id,"
                "'released',state,'released',fencing_token,'service:new','hand off ownership' "
                "FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item' AND aggregate_id=:work"
            ),
            values,
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,to_state,"
                "fencing_token,actor,reason,owner,lease_expires_at) "
                "SELECT :claimed,'work_item',:work,revision+1,revision,"
                "event_id,'claimed',state,'claimed',3,'service:replacement','new attempt','service:replacement',"
                "clock_timestamp()+interval '1 hour' FROM atlas_ledger.aggregate_head "
                "WHERE aggregate_type='work_item' AND aggregate_id=:work"
            ),
            values,
        )
    with pytest.raises(DBAPIError) as error:
        with atlas_engine.begin() as connection:
            if fact == "output":
                connection.execute(
                    text(
                        "INSERT INTO atlas_ledger.output_registration "
                        "(id,artifact_id,run_id,role,verification_event_id,work_item_id,fencing_token,owner) VALUES "
                        "(:registration,:artifact,:run,'tasks',:verification,:work,3,'service:replacement')"
                    ),
                    values,
                )
            else:
                connection.execute(
                    text(
                        "INSERT INTO atlas_ledger.command_receipt "
                        "(request_id,command,request_sha256,actor,policy_id) "
                        "VALUES (:request,'finish_stage',repeat('a',64),'service:replacement',:policy)"
                    ),
                    values,
                )
                connection.execute(
                    text(
                        "INSERT INTO atlas_ledger.stage_completion "
                        "(id,execution_id,stage_key,run_id,generation,command_request_id,reuse_key,"
                        "work_item_id,fencing_token,owner) "
                        "VALUES (:completion,:execution,'convert',:run,1,:request,repeat('b',64),"
                        ":work,3,'service:replacement')"
                    ),
                    values,
                )
                connection.execute(
                    text(
                        "INSERT INTO atlas_ledger.finish_stage_result (request_id,completion_id) "
                        "VALUES (:request,:completion)"
                    ),
                    values,
                )
    assert error.value.orig.args[0]["C"] == "40001"
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.output_registration").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 0
