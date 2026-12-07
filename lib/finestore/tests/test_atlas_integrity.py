# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from uuid import uuid4

import pytest
from finestore.testing.atlas import AtlasFixture, census, seed_admission, seed_reviewer, take_over, verify_artifact
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


def test_stale_output_and_completion_cannot_commit_after_takeover(atlas_engine: Engine, atlas_case: AtlasFixture):
    take_over(atlas_engine, atlas_case)
    event = verify_artifact(atlas_engine, atlas_case)
    registration = str(uuid4())
    statement = text(
        "INSERT INTO atlas_ledger.output_registration "
        "(id,artifact_id,run_id,role,verification_event_id,work_item_id,fencing_token,owner) "
        "VALUES (:id,:artifact,:run,'tasks',:event,:work,:fence,:owner)"
    )
    values = {
        "id": registration,
        "artifact": atlas_case.artifact,
        "run": atlas_case.run,
        "event": event,
        "work": atlas_case.work,
    }
    with pytest.raises(DBAPIError, match="stale output or completion fence"):
        with atlas_engine.begin() as connection:
            connection.execute(statement, values | {"fence": 1, "owner": "service:old"})
    with atlas_engine.begin() as connection:
        connection.execute(statement, values | {"fence": 2, "owner": "service:new"})
    with pytest.raises(DBAPIError, match="stale output or completion fence"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.stage_completion "
                    "(id,execution_id,stage_key,run_id,generation,command_request_id,reuse_key,work_item_id,"
                    "fencing_token,owner) VALUES (:id,:execution,'convert',:run,1,:request,"
                    "repeat('b',64),:work,1,'service:old')"
                ),
                {
                    "id": str(uuid4()),
                    "execution": atlas_case.execution,
                    "run": atlas_case.run,
                    "request": str(uuid4()),
                    "work": atlas_case.work,
                },
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.output_registration").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 0


def test_head_cannot_be_rewritten_without_audit_event(atlas_engine: Engine, atlas_case: AtlasFixture):
    with pytest.raises(DBAPIError, match="head changes require an event"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text("UPDATE atlas_ledger.aggregate_head SET owner='service:intruder' " "WHERE aggregate_id=:work"),
                {"work": atlas_case.work},
            )
    with pytest.raises(DBAPIError, match="head changes require an event"):
        with atlas_engine.begin() as connection:
            connection.exec_driver_sql("UPDATE atlas_ledger.authority_head SET revision=7")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT owner FROM atlas_ledger.aggregate_head").scalar_one() == "service:old"
        assert connection.exec_driver_sql("SELECT revision FROM atlas_ledger.authority_head").scalar_one() == 0


def test_failed_retry_keeps_the_verified_measurement_selection(atlas_engine: Engine, atlas_case: AtlasFixture):
    selected = census(atlas_engine, atlas_case, "measured")
    selection = str(uuid4())
    statement = text(
        "INSERT INTO atlas_ledger.measurement_selection "
        "(id,population_id,measurement_id,protocol_definition_id,policy_id,supersedes_id,reason) "
        "VALUES (:id,:population,:measurement,:protocol,:policy,:prior,'fixture selection')"
    )
    values = {"population": atlas_case.population, "protocol": atlas_case.protocol, "policy": atlas_case.policy}
    with atlas_engine.begin() as connection:
        connection.execute(statement, values | {"id": selection, "measurement": selected, "prior": None})
    failed = census(atlas_engine, atlas_case, "infra")
    with pytest.raises(DBAPIError, match="not verified and eligible"):
        with atlas_engine.begin() as connection:
            connection.execute(statement, values | {"id": str(uuid4()), "measurement": failed, "prior": selection})
    with atlas_engine.connect() as connection:
        assert (
            str(connection.exec_driver_sql("SELECT measurement_id FROM atlas_ledger.current_measurement").scalar_one())
            == selected
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.measurement").scalar_one() == 2
        assert connection.exec_driver_sql("SELECT revision FROM atlas_ledger.authority_head").scalar_one() == 1
        assert (
            str(
                connection.exec_driver_sql(
                    "SELECT measurement_selection_id FROM atlas_ledger.authority_event"
                ).scalar_one()
            )
            == selection
        )


def test_decision_and_definition_retirement_advance_a_rebuildable_authority_head(
    atlas_engine: Engine, atlas_case: AtlasFixture
):
    decision = str(uuid4())
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.decision "
                "(id,kind,source_id,authority,policy_id,reason_code,reason_text) VALUES "
                "(:id,'license',:source,'service:policy',:policy,'approved','fixture license')"
            ),
            {"id": decision, "source": atlas_case.source, "policy": atlas_case.policy},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.license_decision "
                "(decision_id,intended_use,permission,resolver_definition_id) VALUES (:id,'train','approved',:policy)"
            ),
            {"id": decision, "policy": atlas_case.policy},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.definition_retirement (definition_id,reason_code,reason_text,actor) "
                "VALUES (:id,'replaced','new definition supersedes old','service:policy')"
            ),
            {"id": atlas_case.protocol},
        )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT revision FROM atlas_ledger.authority_head").scalar_one() == 2
        assert connection.exec_driver_sql("SELECT max(revision) FROM atlas_ledger.authority_event").scalar_one() == 2
        assert (
            str(
                connection.exec_driver_sql(
                    "SELECT decision_id FROM atlas_ledger.authority_event WHERE revision=1"
                ).scalar_one()
            )
            == decision
        )


def test_verification_seals_evidence_against_later_appends(atlas_engine: Engine, atlas_case: AtlasFixture):
    measurement = census(atlas_engine, atlas_case, "measured")
    with pytest.raises(DBAPIError, match="already sealed"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.census_count "
                    "(measurement_id,dimension,value,count) VALUES (:id,'kind','extra',1000)"
                ),
                {"id": measurement},
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.census_count").scalar_one() == 0


def quality_measurement(engine: Engine, case: AtlasFixture, returned: int) -> str:
    measurement, event = str(uuid4()), str(uuid4())
    with engine.begin() as connection:
        reviewer = seed_reviewer(connection)
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.measurement "
                "(id,kind,protocol_definition_id,run_id,outcome,subject_population_id,verified,verification_event_id) "
                "VALUES (:id,'qc',:protocol,:run,'measured',:population,TRUE,:event)"
            ),
            {
                "id": measurement,
                "protocol": case.protocol,
                "run": case.run,
                "population": case.population,
                "event": event,
            },
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.qc_measurement "
                "(measurement_id,population_id,reviewer_definition_id,rubric_definition_id,scope,attempted_count,"
                "returned_count,conclusive_count,quality_result,qualification_passed) "
                "SELECT :id,:population,:reviewer,rubric_definition_id,'canary',2,:returned,0,'unknown',TRUE "
                "FROM atlas_ledger.reviewer_definition WHERE definition_id=:reviewer"
            ),
            {"id": measurement, "population": case.population, "reviewer": reviewer, "returned": returned},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.qc_observation "
                "(measurement_id,population_id,task_id,verdict,status,response_status,"
                "conclusive,explanation,response_sha256) "
                "VALUES (:id,:population,repeat('1',64),'unknown','reviewed','returned',FALSE,"
                "'returned inconclusive response',repeat('a',64)),"
                "(:id,:population,repeat('2',64),'unknown','unavailable','timeout',FALSE,'request timed out',NULL)"
            ),
            {"id": measurement, "population": case.population},
        )
        connection.execute(
            text("INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) " "VALUES ('measurement',:id)"),
            {"id": measurement},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,to_state,"
                "fencing_token,actor,reason) VALUES (:event,'measurement',:id,1,0,'verified',"
                "'uninitialized','verified',0,'service:verifier','observation integrity')"
            ),
            {"id": measurement, "event": event},
        )
    return measurement


def test_corrupt_qc_counts_cannot_be_registered_as_verified(atlas_engine: Engine, atlas_case: AtlasFixture):
    with pytest.raises(DBAPIError, match="corrupt or missing QC observations"):
        quality_measurement(atlas_engine, atlas_case, returned=2)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.measurement").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.qc_observation").scalar_one() == 0


def test_low_conclusive_qc_stays_selectable_without_a_lifecycle_decision(atlas_engine: Engine, atlas_case: AtlasFixture):
    measurement = quality_measurement(atlas_engine, atlas_case, returned=1)
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.measurement_selection "
                "(id,population_id,measurement_id,protocol_definition_id,policy_id,reason) "
                "VALUES (:id,:population,:measurement,:protocol,:policy,'verified observations, informational quality')"
            ),
            {
                "id": str(uuid4()),
                "population": atlas_case.population,
                "measurement": measurement,
                "protocol": atlas_case.protocol,
                "policy": atlas_case.policy,
            },
        )
    with atlas_engine.connect() as connection:
        assert (
            str(connection.exec_driver_sql("SELECT measurement_id FROM atlas_ledger.current_measurement").scalar_one())
            == measurement
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.decision").scalar_one() == 0


@pytest.mark.parametrize("event", ["renewed", "released", "completed"])
def test_expired_owner_cannot_renew_or_close_its_lease(atlas_engine: Engine, atlas_case: AtlasFixture, event: str):
    with pytest.raises(DBAPIError, match="lease owner is stale or expired"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.transition "
                    "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,"
                    "from_state,to_state,fencing_token,actor,reason,owner,lease_expires_at) VALUES "
                    "(:id,'work_item',:work,2,1,:prior,:event,'claimed',:event,1,'service:old','late event',"
                    "CASE WHEN :event='renewed' THEN 'service:old' END,"
                    "CASE WHEN :event='renewed' THEN clock_timestamp()+interval '1 hour' END)"
                ),
                {"id": str(uuid4()), "work": atlas_case.work, "prior": atlas_case.lease_event, "event": event},
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT revision,owner FROM atlas_ledger.aggregate_head").one() == (
            1,
            "service:old",
        )


def test_measurement_selection_cannot_supersede_a_different_subject(atlas_engine: Engine, atlas_case: AtlasFixture):
    first = census(atlas_engine, atlas_case, "measured")
    other = census(atlas_engine, replace(atlas_case, population=atlas_case.other_population), "measured")
    selection = str(uuid4())
    statement = text(
        "INSERT INTO atlas_ledger.measurement_selection "
        "(id,population_id,measurement_id,protocol_definition_id,policy_id,supersedes_id,reason) "
        "VALUES (:id,:population,:measurement,:protocol,:policy,:prior,'selection chain regression')"
    )
    common = {"protocol": atlas_case.protocol, "policy": atlas_case.policy}
    with atlas_engine.begin() as connection:
        connection.execute(
            statement,
            common | {"id": selection, "population": atlas_case.population, "measurement": first, "prior": None},
        )
    with pytest.raises(DBAPIError, match="different subject or protocol"):
        with atlas_engine.begin() as connection:
            connection.execute(
                statement,
                common
                | {
                    "id": str(uuid4()),
                    "population": atlas_case.other_population,
                    "measurement": other,
                    "prior": selection,
                },
            )
    with atlas_engine.connect() as connection:
        assert (
            str(connection.exec_driver_sql("SELECT measurement_id FROM atlas_ledger.current_measurement").scalar_one())
            == first
        )


def test_unpinned_intake_records_pending_without_fabricating_a_version(atlas_engine: Engine, atlas_case: AtlasFixture):
    source, decision = str(uuid4()), str(uuid4())
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.source (id,canonical_id,display_name,upstream_url) "
                "VALUES (:id,:id,'unpinned intake','https://example.invalid/intake')"
            ),
            {"id": source},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.decision "
                "(id,kind,source_id,authority,policy_id,reason_code,reason_text) VALUES "
                "(:id,'transition',:source,'service:intake',:policy,'pin_unresolved','intake awaits a real revision')"
            ),
            {"id": decision, "source": source, "policy": atlas_case.policy},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition_decision "
                "(decision_id,source_id,from_state,to_state,expected_revision) "
                "VALUES (:id,:source,'Unknown','Pending',0)"
            ),
            {"id": decision, "source": source},
        )
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT count(*) FROM atlas_ledger.source_version WHERE source_id=:id"), {"id": source}
            ).scalar_one()
            == 0
        )
        assert connection.execute(
            text("SELECT to_state,source_version_id FROM atlas_ledger.transition_decision " "WHERE decision_id=:id"),
            {"id": decision},
        ).one() == ("Pending", None)


def test_source_selection_advances_authority_with_the_exact_selected_fact(
    atlas_engine: Engine, atlas_case: AtlasFixture
):
    selection = str(uuid4())
    with atlas_engine.begin() as connection:
        transition, _ = seed_admission(connection, atlas_case)
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.source_selection (id,source_id,intended_use,source_version_id,decision_id) "
                "VALUES (:id,:source,'train',:version,:transition)"
            ),
            {"id": selection, "source": atlas_case.source, "version": atlas_case.version, "transition": transition},
        )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT revision FROM atlas_ledger.authority_head").scalar_one() == 3
        assert (
            str(
                connection.exec_driver_sql(
                    "SELECT source_selection_id FROM atlas_ledger.authority_event WHERE revision=3"
                ).scalar_one()
            )
            == selection
        )


def test_open_claim_blocks_admission_until_that_version_has_a_recorded_clearance(
    atlas_engine: Engine, atlas_case: AtlasFixture
):
    claim = str(uuid4())
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.decision "
                "(id,kind,source_id,source_version_id,authority,policy_id,reason_code,reason_text) "
                "VALUES (:id,'exclusion_claim',:source,:version,'service:review',:policy,"
                "'grader_defect','wrong grading')"
            ),
            {"id": claim, "source": atlas_case.source, "version": atlas_case.version, "policy": atlas_case.policy},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.exclusion_claim_decision (decision_id,exclusion_reason,repairable) "
                "VALUES (:id,'grader-defect',TRUE)"
            ),
            {"id": claim},
        )
        connection.execute(
            text("INSERT INTO atlas_ledger.claim_application (claim_id,source_version_id) VALUES (:claim,:version)"),
            {"claim": claim, "version": atlas_case.version},
        )
    with pytest.raises(DBAPIError, match="Admitted is blocked while a claim is open"):
        with atlas_engine.begin() as connection:
            seed_admission(connection, atlas_case)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.transition_decision").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.exclusion_claim_decision").scalar_one() == 1
    measurement = census(atlas_engine, atlas_case, "measured")
    with atlas_engine.begin() as connection:
        clearance = str(uuid4())
        values = {
            "id": clearance,
            "claim": claim,
            "source": atlas_case.source,
            "version": atlas_case.version,
            "policy": atlas_case.policy,
            "measurement": measurement,
        }
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.decision "
                "(id,kind,source_id,source_version_id,authority,policy_id,reason_code,reason_text) "
                "VALUES (:id,'claim_clearance',:source,:version,'service:review',:policy,"
                "'cleared','verified repair evidence')"
            ),
            values,
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.claim_clearance_decision (decision_id,claim_id,source_version_id) "
                "VALUES (:id,:claim,:version)"
            ),
            values,
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.decision_citation (decision_id,measurement_id,role) "
                "VALUES (:id,:measurement,'repair verification')"
            ),
            values,
        )
        seed_admission(connection, atlas_case)
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql("SELECT to_state FROM atlas_ledger.transition_decision").scalar_one()
            == "Admitted"
        )
