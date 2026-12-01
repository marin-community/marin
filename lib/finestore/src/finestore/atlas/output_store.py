# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Register independently verified candidates without publishing stage outputs."""

from uuid import UUID, uuid4

from sqlalchemy import Connection, text

from finestore.atlas.commands import OutputRegistered, RegisterOutput
from finestore.atlas.dispatch_fencing import command_fencing_token
from finestore.atlas.execution_store import (
    ExecutionConflict,
    check_lease,
    check_run_fence,
    create_head,
    event,
    insert_row,
)
from finestore.atlas.inputs import PopulationInput, SourceVersionInput
from finestore.atlas.transactions import CommandTransaction


def register_output(transaction: CommandTransaction, command: RegisterOutput) -> OutputRegistered:
    connection = transaction.connection
    if not transaction.replayed:
        check_lease(connection, command.lease, command.context.actor)
        check_run_fence(connection, command.run_id, command.lease, command.context.policy_id)
        run = (
            connection.execute(
                text("SELECT * FROM atlas_ledger.run WHERE id=:id AND work_item_id=:work"),
                {"id": str(command.run_id), "work": str(command.lease.work_item_id)},
            )
            .mappings()
            .one()
        )
        if run["stage_key"] != command.stage_key or run["output_contract_id"] != command.object.output_contract_id:
            raise ExecutionConflict("output belongs to a different stage or output contract")
        current = connection.execute(
            text("SELECT state FROM atlas_ledger.aggregate_head WHERE aggregate_type='run' AND aggregate_id=:id"),
            {"id": str(command.run_id)},
        ).scalar_one()
        if current != "started":
            raise ExecutionConflict("output registration requires a running stage")
        values = command.object.model_dump(exclude={"artifact_id", "verified_at"})
        insert_row(
            connection,
            "artifact",
            values
            | {
                "id": command.object.artifact_id,
                "kind": command.role,
                "produced_by_run_id": command.run_id,
                "group_artifact_id": command.group_artifact_id,
            },
        )
        candidate = create_head(connection, "artifact", command.object.artifact_id)
        verification = event(
            connection,
            candidate,
            kind="artifact",
            action="verified",
            state="verified",
            actor=command.context.actor,
            request=command.context.request_id,
            reason="independent object digest, version, region and contract verification",
        )
        registration = uuid4()
        insert_row(
            connection,
            "output_registration",
            {
                "id": registration,
                "artifact_id": command.object.artifact_id,
                "run_id": command.run_id,
                "role": command.role,
                "verification_event_id": verification,
                "work_item_id": command.lease.work_item_id,
                "fencing_token": command_fencing_token(command),
                "owner": command.lease.owner,
            },
        )
        if command.source_version is not None:
            _source_version(connection, command.source_version, command.run_id)
        if command.population is not None:
            _population(connection, command.population, command.run_id)
        insert_row(
            connection,
            "register_output_result",
            {"request_id": command.context.request_id, "registration_id": registration},
        )
    row = connection.execute(
        text(
            "SELECT r.registration_id,o.artifact_id FROM atlas_ledger.register_output_result r "
            "JOIN atlas_ledger.output_registration o ON o.id=r.registration_id WHERE r.request_id=:request"
        ),
        {"request": str(command.context.request_id)},
    ).one()
    return OutputRegistered(
        receipt=transaction.receipt(), artifact_id=row.artifact_id, registration_id=row.registration_id
    )


def _source_version(connection: Connection, version: SourceVersionInput, run_id: UUID) -> None:
    subject = connection.execute(
        text(
            "SELECT e.source_id,e.intended_use FROM atlas_ledger.execution e "
            "JOIN atlas_ledger.run r ON r.execution_id=e.id WHERE r.id=:run"
        ),
        {"run": str(run_id)},
    ).one()
    if (subject.source_id, subject.intended_use) != (version.source_id, version.intended_use):
        raise ExecutionConflict("source version does not belong to the execution subject")
    original = connection.execute(
        text(
            "SELECT w.source_version_id,e.workflow,v.full_revision,v.upstream_repository FROM atlas_ledger.run r "
            "JOIN atlas_ledger.work_item w ON w.id=r.work_item_id JOIN atlas_ledger.execution e ON e.id=r.execution_id "
            "LEFT JOIN atlas_ledger.source_version v ON v.id=w.source_version_id WHERE r.id=:run"
        ),
        {"run": str(run_id)},
    ).one()
    if original.workflow == "repair" and (
        version.derived_from_version_id,
        version.full_revision,
        version.upstream_repository,
    ) != (original.source_version_id, original.full_revision, original.upstream_repository):
        raise ExecutionConflict("repair replacement must inherit the excluded version and its retained upstream pin")
    insert_row(connection, "source_version", version.model_dump(exclude={"files", "definitions"}))
    for file in version.files:
        insert_row(connection, "source_file", file.model_dump() | {"source_version_id": version.id})
    for binding in version.definitions:
        insert_row(connection, "version_definition", binding.model_dump() | {"source_version_id": version.id})


def _population(connection: Connection, population: PopulationInput, run_id: UUID) -> None:
    subject = connection.execute(
        text(
            "SELECT e.source_id,e.intended_use,v.source_id AS version_source,v.intended_use AS version_use "
            "FROM atlas_ledger.run r JOIN atlas_ledger.execution e ON e.id=r.execution_id "
            "JOIN atlas_ledger.source_version v ON v.id=:version WHERE r.id=:run"
        ),
        {"version": str(population.source_version_id), "run": str(run_id)},
    ).one()
    if (subject.source_id, subject.intended_use) != (subject.version_source, subject.version_use):
        raise ExecutionConflict("population belongs to a different execution subject")
    if len(population.tasks) != population.task_count:
        raise ExecutionConflict("population task count does not match its required index")
    insert_row(
        connection,
        "population",
        population.model_dump(exclude={"tasks", "occurrences"}) | {"produced_by_run_id": run_id},
    )
    for task in population.tasks:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.task_identity (task_id,identity_definition_id) VALUES (:task,:definition) "
                "ON CONFLICT DO NOTHING"
            ),
            {"task": task.task_id, "definition": str(task.identity_definition_id)},
        )
        insert_row(connection, "task_index", task.model_dump() | {"population_id": population.id})
    for occurrence in population.occurrences:
        insert_row(connection, "task_occurrence", occurrence.model_dump() | {"population_id": population.id})
