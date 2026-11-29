# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from uuid import uuid4

import pytest
from finestore.testing.atlas import AtlasFixture
from finestore.testing.atlas_backup import prepared_backup, seal
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


def privacy_evidence(connection: Connection, case: AtlasFixture, destination: str) -> str:
    evidence = str(uuid4())
    connection.execute(
        text("INSERT INTO atlas_ledger.evidence (id,kind,run_id) VALUES (:id,'privacy',:run)"),
        {"id": evidence, "run": case.run},
    )
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.privacy_evidence "
            "(evidence_id,source_id,restriction,evidence_destination,restriction_basis,applies_to_history) "
            "VALUES (:id,:source,'open',:destination,'fixture placement assessment',TRUE)"
        ),
        {"id": evidence, "source": case.source, "destination": destination},
    )
    return evidence


def privacy_decision(
    connection: Connection,
    case: AtlasFixture,
    *,
    source: str,
    version: str | None,
    destination: str,
    history: bool,
    prior: str | None,
    citations: tuple[str, ...],
) -> str:
    decision = str(uuid4())
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.decision "
            "(id,kind,source_id,source_version_id,authority,policy_id,reason_code,reason_text,supersedes_id) "
            "VALUES (:id,'privacy',:source,:version,'service:privacy',:policy,'placement_assessed',"
            "'explicit evidence placement decision',:prior)"
        ),
        {"id": decision, "source": source, "version": version, "policy": case.policy, "prior": prior},
    )
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.privacy_decision "
            "(decision_id,restriction,evidence_destination,applies_to_history) "
            "VALUES (:id,'open',:destination,:history)"
        ),
        {"id": decision, "destination": destination, "history": history},
    )
    for evidence in citations:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.decision_evidence (decision_id,evidence_id,role) "
                "VALUES (:decision,:evidence,'placement resolution')"
            ),
            {"decision": decision, "evidence": evidence},
        )
    return decision


def publish(engine: Engine, backup: dict[str, str], seal_id: str) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.command_receipt (request_id,command,request_sha256,actor,policy_id) "
                "VALUES (:request,'publish_release',repeat('a',64),'service:release',:policy)"
            ),
            backup,
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.release_publication "
                "(release_id,seal_id,authority_revision,command_request_id,prepare_id,backup_receipt_id) "
                "VALUES (:release,:seal,:authority,:request,:prepare,:receipt)"
            ),
            backup | {"seal": seal_id},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.publish_release_result (request_id,release_id,revision) "
                "VALUES (:request,:release,2)"
            ),
            backup,
        )


def test_historical_uncertainty_can_be_resolved_without_losing_evidence(atlas_engine: Engine, atlas_case: AtlasFixture):
    with atlas_engine.begin() as connection:
        unresolved = privacy_evidence(connection, atlas_case, "unresolved")
        original = privacy_decision(
            connection,
            atlas_case,
            source=atlas_case.source,
            version=None,
            destination="unresolved",
            history=True,
            prior=None,
            citations=(unresolved,),
        )
    blocked = prepared_backup(atlas_engine, atlas_case)
    with pytest.raises(DBAPIError, match="evidence restriction blocks"):
        seal(atlas_engine, blocked)
    with atlas_engine.begin() as connection:
        resolved = privacy_evidence(connection, atlas_case, "private_hf")
        privacy_decision(
            connection,
            atlas_case,
            source=atlas_case.source,
            version=None,
            destination="private_hf",
            history=True,
            prior=original,
            citations=(unresolved, resolved),
        )
    ready = prepared_backup(atlas_engine, atlas_case, release_id=blocked["release"])
    seal(atlas_engine, ready)
    publication = prepared_backup(atlas_engine, atlas_case, release_id=ready["release"], operation="publish")
    publish(atlas_engine, publication, ready["seal"])
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql(
            "SELECT evidence_destination FROM atlas_ledger.privacy_evidence ORDER BY evidence_destination"
        ).scalars().all() == ["private_hf", "unresolved"]
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.privacy_decision").scalar_one() == 2
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_publication").scalar_one() == 1


@pytest.mark.parametrize(
    "limitation",
    [
        "uncited",
        "new_uncertainty",
        "nonhistorical",
        "version_scoped",
        "other_source",
        "incompatible",
        "current_unresolved",
        "current_incompatible",
    ],
)
def test_unresolved_or_incompatible_evidence_cannot_be_cleared_by_a_broad_permit(
    atlas_engine: Engine, atlas_case: AtlasFixture, limitation: str
):
    with atlas_engine.begin() as connection:
        destination = "incompatible" if limitation == "incompatible" else "unresolved"
        if limitation.startswith("current_"):
            destination = "private_hf"
        evidence = privacy_evidence(connection, atlas_case, destination)
        source = atlas_case.source
        if limitation == "other_source":
            source = str(uuid4())
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.source (id,canonical_id,display_name,upstream_url) "
                    "VALUES (:id,:id,'other source','https://example.invalid/other')"
                ),
                {"id": source},
            )
        privacy_decision(
            connection,
            atlas_case,
            source=source,
            version=atlas_case.version if limitation == "version_scoped" else None,
            destination=limitation.removeprefix("current_") if limitation.startswith("current_") else "private_hf",
            history=limitation != "nonhistorical",
            prior=None,
            citations=() if limitation == "uncited" else (evidence,),
        )
    if limitation == "new_uncertainty":
        with atlas_engine.begin() as connection:
            privacy_evidence(connection, atlas_case, "unresolved")
    backup = prepared_backup(atlas_engine, atlas_case)
    with pytest.raises(DBAPIError, match="evidence restriction blocks"):
        seal(atlas_engine, backup)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_seal").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_publication").scalar_one() == 0


@pytest.mark.parametrize("destination", ["unresolved", "incompatible", "private_hf"])
def test_privacy_evidence_serializes_with_finalize_only_when_it_changes_authority(
    atlas_engine: Engine, atlas_case: AtlasFixture, destination: str
):
    with atlas_engine.begin() as finalize:
        finalize.exec_driver_sql("SELECT revision FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE")
        if destination == "private_hf":
            with atlas_engine.begin() as writer:
                writer.exec_driver_sql("SET LOCAL lock_timeout='100ms'")
                privacy_evidence(writer, atlas_case, destination)
        else:
            with pytest.raises(DBAPIError) as failure:
                with atlas_engine.begin() as writer:
                    writer.exec_driver_sql("SET LOCAL lock_timeout='100ms'")
                    privacy_evidence(writer, atlas_case, destination)
            assert failure.value.orig.args[0]["C"] == "55P03"
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.privacy_evidence").scalar_one() == (
            1 if destination == "private_hf" else 0
        )
        assert connection.exec_driver_sql("SELECT revision FROM atlas_ledger.authority_head").scalar_one() == 0


@pytest.mark.parametrize("destination", ["unresolved", "incompatible"])
def test_new_blocking_privacy_evidence_invalidates_an_existing_prepare(
    atlas_engine: Engine, atlas_case: AtlasFixture, destination: str
):
    backup = prepared_backup(atlas_engine, atlas_case)
    with atlas_engine.begin() as connection:
        evidence = privacy_evidence(connection, atlas_case, destination)
    with pytest.raises(DBAPIError, match="stale prepare or missing verified private backup"):
        seal(atlas_engine, backup)
    with atlas_engine.connect() as connection:
        assert (
            str(connection.exec_driver_sql("SELECT privacy_evidence_id FROM atlas_ledger.authority_event").scalar_one())
            == evidence
        )
        assert connection.exec_driver_sql("SELECT revision FROM atlas_ledger.authority_head").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_seal").scalar_one() == 0


def test_uncertainty_after_seal_requires_a_new_publication_backup_even_after_resolution(
    atlas_engine: Engine, atlas_case: AtlasFixture
):
    sealed = prepared_backup(atlas_engine, atlas_case)
    seal(atlas_engine, sealed)
    stale = prepared_backup(atlas_engine, atlas_case, release_id=sealed["release"], operation="publish")
    with atlas_engine.begin() as connection:
        evidence = privacy_evidence(connection, atlas_case, "unresolved")
    with pytest.raises(DBAPIError, match="stale prepare or missing verified private backup"):
        publish(atlas_engine, stale, sealed["seal"])
    with atlas_engine.begin() as connection:
        privacy_decision(
            connection,
            atlas_case,
            source=atlas_case.source,
            version=None,
            destination="private_hf",
            history=True,
            prior=None,
            citations=(evidence,),
        )
    with pytest.raises(DBAPIError, match="stale prepare or missing verified private backup"):
        publish(atlas_engine, stale, sealed["seal"])
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_publication").scalar_one() == 0
    fresh = prepared_backup(atlas_engine, atlas_case, release_id=sealed["release"], operation="publish")
    publish(atlas_engine, fresh, sealed["seal"])
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_publication").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.privacy_evidence").scalar_one() == 1
