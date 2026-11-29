# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve sealed stage-input digests and eligibility before claiming a run."""

from hashlib import sha256
from uuid import UUID, uuid4

from pydantic_core import to_jsonable_python
from rigging.telemetry.serialization import json_bytes
from sqlalchemy import Connection, text

from finestore.atlas.execution_store import ExecutionConflict, insert_row
from finestore.atlas.inputs import RunBinding, StageInput

DIGEST_COLUMNS = {
    "source_version": "identity_sha256",
    "population": "membership_digest",
    "artifact": "sha256",
    "definition": "digest",
}


def stage_reuse_key(stage: StageInput, output_contract_sha256: str) -> str:
    """Hash behavior and immutable inputs without run IDs, attempts or output paths."""
    inputs = sorted(
        ({"role": item.role, "kind": item.kind, "digest": item.digest} for item in stage.bindings),
        key=lambda item: (item["role"], item["kind"], item["digest"]),
    )
    return sha256(
        json_bytes(
            {
                "version": 1,
                "stage_key": stage.stage_key,
                "inputs": inputs,
                "code": stage.code.model_dump(mode="json"),
                "output_contract_sha256": output_contract_sha256,
            }
        )
    ).hexdigest()


def input_digest(connection: Connection, kind: str, identity: UUID) -> str:
    """Use payload/definition identity or the canonical immutable evidence parent.

    Measurement and evidence UUIDs identify facts whose children were sealed in
    their creation transaction. Their parent digest includes that immutable identity
    and provenance; it is an input-binding digest, not a cross-database task ID.
    """
    if kind not in {*DIGEST_COLUMNS, "measurement", "evidence"}:
        raise ExecutionConflict("unsupported run input kind")
    row = (
        connection.execute(text(f"SELECT * FROM atlas_ledger.{kind} WHERE id=:id"), {"id": str(identity)})
        .mappings()
        .one()
    )
    if kind in DIGEST_COLUMNS:
        return row[DIGEST_COLUMNS[kind]]
    return sha256(json_bytes(to_jsonable_python(dict(row)))).hexdigest()


def bind_inputs(connection: Connection, run_id: UUID, bindings: tuple[RunBinding, ...]) -> None:
    for binding in bindings:
        check_binding(connection, binding)
        insert_row(
            connection,
            "run_binding",
            {
                "id": uuid4(),
                "run_id": run_id,
                "role": binding.role,
                f"{binding.kind}_id": binding.id,
                "digest": binding.digest,
            },
        )


def check_binding(connection: Connection, binding: RunBinding) -> None:
    """Reject ineligible qualifying inputs; diagnostic binding is not supported."""
    if input_digest(connection, binding.kind, binding.id) != binding.digest:
        raise ExecutionConflict("run input digest differs from its sealed ledger identity")
    if binding.kind == "definition":
        if connection.execute(
            text("SELECT 1 FROM atlas_ledger.definition_retirement WHERE definition_id=:id"), {"id": str(binding.id)}
        ).first():
            raise ExecutionConflict("run input definition is retired")
    if binding.kind in ("artifact", "measurement", "evidence"):
        check_verified_input(connection, binding.kind, binding.id)


def check_verified_input(connection: Connection, kind: str, identity: UUID) -> None:
    current = connection.execute(
        text(
            "SELECT state,event_id FROM atlas_ledger.aggregate_head "
            "WHERE aggregate_type=:kind AND aggregate_id=:id FOR UPDATE"
        ),
        {"kind": kind, "id": str(identity)},
    ).first()
    if current is None or current.state != "verified":
        raise ExecutionConflict("qualifying input is unverified or invalidated")
    if kind == "measurement":
        measured = connection.execute(
            text("SELECT verified,outcome,verification_event_id FROM atlas_ledger.measurement WHERE id=:id"),
            {"id": str(identity)},
        ).one()
        if not measured.verified or measured.outcome != "measured" or measured.verification_event_id != current.event_id:
            raise ExecutionConflict("qualifying measurement lacks matching verified measured evidence")
    if kind == "evidence":
        receipt = connection.execute(
            text("SELECT verified FROM atlas_ledger.receipt_evidence WHERE evidence_id=:id"), {"id": str(identity)}
        ).first()
        if receipt is not None and not receipt.verified:
            raise ExecutionConflict("qualifying receipt is not verified")


def revalidate_run_inputs(connection: Connection, run_id: UUID) -> None:
    """Recheck sealed inputs under the dispatch authority transaction."""
    bindings = []
    for row in connection.execute(
        text("SELECT * FROM atlas_ledger.run_binding WHERE run_id=:run"), {"run": str(run_id)}
    ).mappings():
        kind = next(kind for kind in (*DIGEST_COLUMNS, "measurement", "evidence") if row[f"{kind}_id"] is not None)
        bindings.append(
            RunBinding.model_validate(
                {"role": row["role"], "kind": kind, "id": row[f"{kind}_id"], "digest": row["digest"]}
            )
        )
    for binding in sorted(bindings, key=lambda value: (value.kind, str(value.id))):
        check_binding(connection, binding)
