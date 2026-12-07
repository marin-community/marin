# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Relational backup and release fixtures; external dump/HF verification is phase 4."""

from uuid import uuid4

from sqlalchemy import Engine, text

from finestore.testing.atlas import AtlasFixture


def prepared_backup(
    engine: Engine,
    case: AtlasFixture,
    *,
    omit: frozenset[str] = frozenset(),
    operation: str = "seal",
    release_id: str | None = None,
    membership: str = "a" * 64,
    backup_revision: str = "a" * 40,
    member: str | None = None,
) -> dict[str, str]:
    values = {
        name: str(uuid4())
        for name in ("config", "release", "prepare", "intent", "receipt", "dump", "request", "seal", "dump_event")
    }
    values |= {
        "run": case.run,
        "contract": case.contract,
        "policy": case.policy,
        "operation": operation,
        "membership": membership,
        "backup_revision": backup_revision,
    }
    if release_id is not None:
        values["release"] = release_id
    with engine.connect() as connection:
        values["authority"] = str(
            connection.exec_driver_sql("SELECT revision FROM atlas_ledger.authority_head").scalar_one()
        )
    # These are synthetic restored-backup facts. Full HF upload/pg_restore gates are phase 4.
    statements = (
        "INSERT INTO atlas_ledger.definition (id,kind,name,version,digest) "
        "VALUES (:config,'config','fixture release','1',repeat('a',64))",
        "INSERT INTO atlas_ledger.config_definition (definition_id,workflow,cluster,region) "
        "VALUES (:config,'build','fixture','fixture')",
        "INSERT INTO atlas_ledger.release (id,name,plan_definition_id) VALUES (:release,:release,:config)",
        "INSERT INTO atlas_ledger.release_prepare "
        "(id,release_id,operation,command_request_id,request_sha256,authority_revision,membership_sha256,"
        "code_revision,code_tree_sha256) VALUES "
        "(:prepare,:release,:operation,:request,repeat('a',64),:authority,:membership,repeat('a',40),repeat('a',64))",
        "INSERT INTO atlas_ledger.backup_intent "
        "(id,prepare_id,schema_sha256,authority_revision,code_revision,code_tree_sha256,repository,private_only) "
        "VALUES "
        "(:intent,:prepare,repeat('a',64),:authority,:backup_revision,repeat('a',64),'open-athena/fixture-backups',TRUE)",
        "INSERT INTO atlas_ledger.artifact "
        "(id,kind,uri,object_version,region,sha256,bytes,produced_by_run_id,output_contract_id) "
        "VALUES "
        "(:dump,'database_backup','hf://fixture/'||:dump,'immutable','fixture',repeat('a',64),100,:run,:contract)",
        "INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) VALUES ('artifact',:dump)",
        "INSERT INTO atlas_ledger.transition "
        "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,to_state,"
        "fencing_token,actor,reason) VALUES (:dump_event,'artifact',:dump,1,0,'verified',"
        "'uninitialized','verified',0,'service:restore','dump bytes verified')",
        "INSERT INTO atlas_ledger.backup_receipt "
        "(id,intent_id,dump_artifact_id,dump_sha256,hf_commit,hf_manifest_path,manifest_sha256,"
        "snapshot_identity,restored_at,private_verified_at,verified_by) VALUES "
        "(:receipt,:intent,:dump,repeat('a',64),repeat('b',40),'manifest.json',repeat('a',64),"
        "'fixture snapshot',clock_timestamp(),clock_timestamp(),'service:restore')",
        "INSERT INTO atlas_ledger.backup_table_count (receipt_id,schema_name,table_name,row_count) "
        "VALUES (:receipt,'atlas_ledger','source',1)",
        "INSERT INTO atlas_ledger.backup_invariant (receipt_id,invariant,expected_sha256,restored_sha256) "
        "VALUES (:receipt,'selection heads',repeat('a',64),repeat('a',64))",
    )
    with engine.begin() as connection:
        for index, statement in enumerate(statements):
            table = statement.split("INSERT INTO atlas_ledger.", 1)[1].split(" ", 1)[0]
            if table in omit or (release_id is not None and index < 3):
                continue
            connection.execute(text(statement), values)
        if member is not None:
            values |= {"version": case.version, "population": case.population, "admission": member}
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.prepared_release_member "
                    "(prepare_id,source_version_id,population_id,admission_decision_id,intended_use) "
                    "VALUES (:prepare,:version,:population,:admission,'train')"
                ),
                values,
            )
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.release_member "
                    "(release_id,source_version_id,population_id,admission_decision_id,intended_use) "
                    "VALUES (:release,:version,:population,:admission,'train')"
                ),
                values,
            )
    return values


def seal(engine: Engine, values: dict[str, str]) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.command_receipt "
                "(request_id,command,request_sha256,actor,policy_id) VALUES "
                "(:request,'seal_release',repeat('a',64),'service:release',:policy)"
            ),
            values,
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.release_seal "
                "(id,release_id,membership_sha256,authority_revision,command_request_id,prepare_id,backup_receipt_id) "
                "VALUES (:seal,:release,:membership,:authority,:request,:prepare,:receipt)"
            ),
            values,
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.seal_release_result (request_id,seal_id,revision) " "VALUES (:request,:seal,1)"
            ),
            values,
        )
