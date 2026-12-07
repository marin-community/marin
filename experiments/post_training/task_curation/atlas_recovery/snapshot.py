# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Preserve a consistent scratch-ledger dump before its bounded server exits."""

import subprocess
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from finestore.atlas.types import CodeIdentity, Record
from rigging.telemetry.serialization import json_bytes
from sqlalchemy import Engine

from experiments.post_training.task_curation.atlas_recovery.manifest import GateManifest


class TableCount(Record):
    schema_name: str
    table_name: str
    rows: int


class ScratchSnapshot(Record):
    code: CodeIdentity
    manifest_id: str
    snapshot_identity: str
    dump_name: str
    dump_sha256: str
    dump_bytes: int
    tables: tuple[TableCount, ...]


def dump_database(
    engine: Engine,
    manifest: GateManifest,
    directory: Path,
    *,
    command: tuple[str, ...],
    environment: Mapping[str, str],
    timeout: float,
) -> ScratchSnapshot:
    """Export database facts and counts from one snapshot; never include role passwords.

    ``command`` names pg_dump with its connection arguments. A test may prefix
    the real executable with docker exec; this is still a real PostgreSQL dump.
    """
    if engine.url.database != manifest.database_name:
        raise ValueError("scratch snapshots cannot export another database")
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"scratch-{uuid4().hex}.dump"
    try:
        with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
            with connection.begin():
                connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                snapshot = connection.exec_driver_sql("SELECT pg_export_snapshot()").scalar_one()
                tables = connection.exec_driver_sql(
                    "SELECT schemaname,tablename FROM pg_tables "
                    "WHERE schemaname IN ('atlas_ledger','atlas_recovery') ORDER BY schemaname,tablename"
                ).all()
                quote = connection.dialect.identifier_preparer.quote
                counts = tuple(
                    TableCount(
                        schema_name=schema,
                        table_name=table,
                        rows=connection.exec_driver_sql(
                            f"SELECT count(*) FROM {quote(schema)}.{quote(table)}"
                        ).scalar_one(),
                    )
                    for schema, table in tables
                )
                with destination.open("xb") as output:
                    subprocess.run(
                        (*command, "--format=custom", "--no-owner", "--no-acl", f"--snapshot={snapshot}"),
                        env=dict(environment),
                        stdout=output,
                        stderr=subprocess.PIPE,
                        check=True,
                        timeout=timeout,
                    )
        data = destination.read_bytes()
        receipt = ScratchSnapshot(
            code=manifest.code,
            manifest_id=str(manifest.id),
            snapshot_identity=snapshot,
            dump_name=destination.name,
            dump_sha256=sha256(data).hexdigest(),
            dump_bytes=len(data),
            tables=counts,
        )
        destination.with_suffix(".json").write_bytes(json_bytes(receipt.model_dump(mode="json")))
        return receipt
    except BaseException:
        # An interrupted/truncated dump must not resemble a completed export.
        destination.unlink(missing_ok=True)
        raise
