# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from uuid import uuid4

import pytest
from finestore.testing.atlas import AtlasFixture, seed_admission
from finestore.testing.atlas_backup import prepared_backup, seal
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


def test_prepare_and_backup_do_not_expose_a_release_before_finalize(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = prepared_backup(atlas_engine, atlas_case)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_seal").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_publication").scalar_one() == 0
    seal(atlas_engine, values)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_seal").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_publication").scalar_one() == 0


def test_authority_change_after_backup_rejects_finalize_without_exposing_release(
    atlas_engine: Engine, atlas_case: AtlasFixture
):
    values = prepared_backup(atlas_engine, atlas_case)
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.definition_retirement (definition_id,reason_code,reason_text,actor) "
                "VALUES (:id,'revoked','revoked after backup','service:policy')"
            ),
            {"id": atlas_case.protocol},
        )
    with pytest.raises(DBAPIError, match="stale prepare or missing verified private backup"):
        seal(atlas_engine, values)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_seal").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_publication").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.command_receipt").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.backup_receipt").scalar_one() == 1


@pytest.mark.parametrize("omitted", ["aggregate_head", "backup_table_count", "backup_invariant"])
def test_incomplete_backup_proof_cannot_expose_a_release(atlas_engine: Engine, atlas_case: AtlasFixture, omitted):
    omitted_tables = {omitted}
    if omitted == "aggregate_head":
        omitted_tables.add("transition")
    values = prepared_backup(atlas_engine, atlas_case, omit=frozenset(omitted_tables))
    with pytest.raises(DBAPIError, match="missing verified private backup"):
        seal(atlas_engine, values)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_seal").scalar_one() == 0


def test_backup_for_other_code_identity_cannot_finalize(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = prepared_backup(atlas_engine, atlas_case, backup_revision="b" * 40)
    with pytest.raises(DBAPIError, match="missing verified private backup"):
        seal(atlas_engine, values)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_seal").scalar_one() == 0


def test_publication_backup_must_match_the_sealed_membership(atlas_engine: Engine, atlas_case: AtlasFixture):
    first = prepared_backup(atlas_engine, atlas_case)
    seal(atlas_engine, first)
    publication = prepared_backup(
        atlas_engine, atlas_case, operation="publish", release_id=first["release"], membership="b" * 64
    )
    with pytest.raises(DBAPIError, match="publication membership differs"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.command_receipt (request_id,command,request_sha256,actor,policy_id) "
                    "VALUES (:request,'publish_release',repeat('a',64),'service:release',:policy)"
                ),
                publication,
            )
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.release_publication "
                    "(release_id,seal_id,authority_revision,command_request_id,prepare_id,backup_receipt_id) "
                    "VALUES (:release,:seal,:authority,:request,:prepare,:receipt)"
                ),
                publication | {"seal": first["seal"]},
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_publication").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_seal").scalar_one() == 1


def test_sealed_release_and_committed_backup_children_cannot_grow(atlas_engine: Engine, atlas_case: AtlasFixture):
    with atlas_engine.begin() as connection:
        _, admission = seed_admission(connection, atlas_case)
    values = prepared_backup(atlas_engine, atlas_case)
    values |= {"version": atlas_case.version, "population": atlas_case.population, "admission": admission}
    seal(atlas_engine, values)
    for statement in (
        "INSERT INTO atlas_ledger.release_artifact (release_id,role,artifact_id) VALUES (:release,'late',:dump)",
        "INSERT INTO atlas_ledger.release_member "
        "(release_id,source_version_id,population_id,admission_decision_id,intended_use) "
        "VALUES (:release,:version,:population,:admission,'train')",
        "INSERT INTO atlas_ledger.backup_table_count (receipt_id,schema_name,table_name,row_count) "
        "VALUES (:receipt,'atlas_ledger','late',1)",
    ):
        with pytest.raises(DBAPIError, match="fact children are already sealed"):
            with atlas_engine.begin() as connection:
                connection.execute(text(statement), values)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_artifact").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.backup_table_count").scalar_one() == 1


@pytest.mark.parametrize(
    ("restriction", "destination", "has_payload", "reason"),
    [
        ("open", "incompatible", False, "evidence restriction blocks"),
        ("private_always", "private_hf", True, "private_always payload"),
    ],
)
def test_restrictions_block_backup_or_payload_without_exposing_release(
    atlas_engine: Engine, atlas_case: AtlasFixture, restriction, destination, has_payload, reason
):
    with atlas_engine.begin() as connection:
        _, admission = seed_admission(connection, atlas_case)
        decision = str(uuid4())
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.decision "
                "(id,kind,source_id,authority,policy_id,reason_code,reason_text) "
                "VALUES (:id,'privacy',:source,'service:privacy',:policy,'restricted','source restriction')"
            ),
            {"id": decision, "source": atlas_case.source, "policy": atlas_case.policy},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.privacy_decision "
                "(decision_id,restriction,evidence_destination,applies_to_history) VALUES "
                "(:id,:restriction,:destination,TRUE)"
            ),
            {"id": decision, "restriction": restriction, "destination": destination},
        )
    values = prepared_backup(atlas_engine, atlas_case, member=admission if has_payload else None)
    with pytest.raises(DBAPIError, match=reason):
        seal(atlas_engine, values)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_seal").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_publication").scalar_one() == 0
