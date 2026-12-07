# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from uuid import uuid4

import pytest
from finestore.testing.atlas import AtlasFixture, census
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


def oracle_measurement(engine: Engine, case: AtlasFixture, *, noop_expected: int, observation_population: str) -> str:
    values = {name: str(uuid4()) for name in ("measurement", "event", "grader")}
    values |= {
        "population": case.population,
        "observed_population": observation_population,
        "run": case.run,
        "protocol": case.protocol,
        "noop_expected": noop_expected,
    }
    statements = (
        "INSERT INTO atlas_ledger.definition (id,kind,name,version,digest) "
        "VALUES (:grader,'grader','fixture oracle','1',repeat('a',64))",
        "INSERT INTO atlas_ledger.grader_definition "
        "(definition_id,entrypoint,code_revision,minimum_reward,maximum_reward,success_threshold,timeout_seconds) "
        "VALUES (:grader,'fixture.grader',repeat('a',40),0,1,1,10)",
        "INSERT INTO atlas_ledger.measurement "
        "(id,kind,protocol_definition_id,run_id,outcome,subject_population_id,verified,verification_event_id) "
        "VALUES (:measurement,'oracle_control',:protocol,:run,'measured',:population,TRUE,:event)",
        "INSERT INTO atlas_ledger.oracle_control_measurement "
        "(measurement_id,population_id,grader_definition_id) VALUES (:measurement,:population,:grader)",
        "INSERT INTO atlas_ledger.oracle_observation "
        "(measurement_id,population_id,task_id,control,outcome,reward,reason_code,explanation) VALUES "
        "(:measurement,:observed_population,repeat('1',64),'oracle','pass',1,'accepted','reference passes'),"
        "(:measurement,:observed_population,repeat('1',64),'noop','fail',0,'rejected','empty response fails')",
        "INSERT INTO atlas_ledger.oracle_control_count "
        "(measurement_id,control,checked_count,expected_count,infra_count,unavailable_count,inapplicable_count) "
        "VALUES (:measurement,'oracle',1,1,0,0,0),(:measurement,'noop',1,:noop_expected,0,0,0)",
        "INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) VALUES ('measurement',:measurement)",
        "INSERT INTO atlas_ledger.transition "
        "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,to_state,"
        "fencing_token,actor,reason) "
        "VALUES (:event,'measurement',:measurement,1,0,'verified','uninitialized','verified',0,"
        "'service:verifier','oracle and noop observations checked')",
    )
    with engine.begin() as connection:
        for statement in statements:
            connection.execute(text(statement), values)
    return str(values["measurement"])


def test_oracle_pass_and_noop_failure_are_both_correct_control_outcomes(atlas_engine: Engine, atlas_case: AtlasFixture):
    measurement = oracle_measurement(
        atlas_engine, atlas_case, noop_expected=1, observation_population=atlas_case.population
    )
    with atlas_engine.connect() as connection:
        assert connection.execute(
            text(
                "SELECT control,checked_count,expected_count FROM atlas_ledger.oracle_control_count "
                "WHERE measurement_id=:id ORDER BY control"
            ),
            {"id": measurement},
        ).all() == [("noop", 1, 1), ("oracle", 1, 1)]
        assert connection.execute(
            text(
                "SELECT control,outcome FROM atlas_ledger.oracle_observation WHERE measurement_id=:id ORDER BY control"
            ),
            {"id": measurement},
        ).all() == [("noop", "fail"), ("oracle", "pass")]


def test_conflating_noop_failure_with_a_failed_control_cannot_verify(atlas_engine: Engine, atlas_case: AtlasFixture):
    with pytest.raises(DBAPIError, match="oracle and noop counts differ from observations"):
        oracle_measurement(atlas_engine, atlas_case, noop_expected=0, observation_population=atlas_case.population)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.measurement").scalar_one() == 0


def test_observations_cannot_switch_to_another_valid_population(atlas_engine: Engine, atlas_case: AtlasFixture):
    with pytest.raises(DBAPIError, match="foreign key constraint"):
        oracle_measurement(atlas_engine, atlas_case, noop_expected=1, observation_population=atlas_case.other_population)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.oracle_observation").scalar_one() == 0


def test_content_identity_preserves_duplicate_occurrences_in_the_database(
    atlas_engine: Engine, atlas_case: AtlasFixture
):
    population = str(uuid4())
    with atlas_engine.begin() as connection:
        values = {
            "population": population,
            "version": atlas_case.version,
            "artifact": atlas_case.artifact,
            "run": atlas_case.run,
            "protocol": atlas_case.protocol,
        }
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.population "
                "(id,source_version_id,role,task_count,membership_digest,membership_artifact_id,produced_by_run_id) "
                "VALUES (:population,:version,'raw',2,repeat('f',64),:artifact,:run)"
            ),
            values,
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.task_index "
                "(population_id,task_id,identity_definition_id,task_version,payload_artifact_id,payload_row) "
                "VALUES (:population,repeat('1',64),:protocol,repeat('a',64),:artifact,0)"
            ),
            values,
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.task_occurrence "
                "(population_id,ordinal,task_id,upstream_task_id,task_version,payload_artifact_id,payload_row) VALUES "
                "(:population,0,repeat('1',64),'first-run-task',repeat('a',64),:artifact,0),"
                "(:population,1,repeat('1',64),'second-run-task',repeat('b',64),:artifact,1)"
            ),
            values,
        )
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT count(*) FROM atlas_ledger.task_index WHERE population_id=:population"), values
            ).scalar_one()
            == 1
        )
        assert connection.execute(
            text(
                "SELECT upstream_task_id FROM atlas_ledger.task_occurrence WHERE "
                "population_id=:population ORDER BY ordinal"
            ),
            values,
        ).scalars().all() == ["first-run-task", "second-run-task"]


def test_invalidated_measurement_cannot_reenter_verified_state(atlas_engine: Engine, atlas_case: AtlasFixture):
    measurement = census(atlas_engine, atlas_case, "measured")
    invalidation = str(uuid4())
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,"
                "to_state,fencing_token,actor,reason) SELECT :event,'measurement',:id,2,1,event_id,'invalidated',"
                "'verified','invalidated',0,'service:drift','observation integrity revoked' "
                "FROM atlas_ledger.aggregate_head WHERE aggregate_type='measurement' AND aggregate_id=:id"
            ),
            {"id": measurement, "event": invalidation},
        )
    with pytest.raises(DBAPIError, match="terminal aggregate cannot transition"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.transition "
                    "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,"
                    "to_state,fencing_token,actor,reason) VALUES (:event,'measurement',:id,3,2,:prior,'verified',"
                    "'invalidated','verified',0,'service:verifier','illegal receipt resurrection')"
                ),
                {"id": measurement, "event": str(uuid4()), "prior": invalidation},
            )
    with atlas_engine.connect() as connection:
        assert connection.execute(
            text("SELECT state,revision FROM atlas_ledger.aggregate_head WHERE aggregate_id=:id"), {"id": measurement}
        ).one() == ("invalidated", 2)
