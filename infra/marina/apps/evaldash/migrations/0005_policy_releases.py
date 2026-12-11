# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Store released eval policy manifests and ingest probe state."""

import sqlalchemy
from sqlalchemy.dialects.postgresql import JSONB


def _add_column_if_missing(conn: sqlalchemy.Connection, table_name: str, column_name: str) -> None:
    schema = conn.exec_driver_sql("SELECT current_schema()").scalar() if conn.dialect.name == "postgresql" else None
    existing = {column["name"] for column in sqlalchemy.inspect(conn).get_columns(table_name, schema=schema)}
    if column_name not in existing:
        conn.execute(sqlalchemy.text(f"ALTER TABLE {table_name} ADD COLUMN {column_name} TEXT"))


def upgrade(conn: sqlalchemy.Connection) -> None:
    metadata = sqlalchemy.MetaData()
    json_type = sqlalchemy.JSON(none_as_null=True).with_variant(JSONB(none_as_null=True), "postgresql")
    releases = sqlalchemy.Table(
        "policy_releases",
        metadata,
        sqlalchemy.Column("version", sqlalchemy.Text, primary_key=True),
        sqlalchemy.Column("manifest", json_type, nullable=False),
        sqlalchemy.Column("updated_at", sqlalchemy.DateTime(timezone=True), nullable=False),
    )
    state = sqlalchemy.Table(
        "policy_releases_state",
        metadata,
        sqlalchemy.Column("singleton", sqlalchemy.Boolean, primary_key=True),
        sqlalchemy.Column("last_probe_at", sqlalchemy.DateTime(timezone=True)),
        sqlalchemy.Column("last_success_at", sqlalchemy.DateTime(timezone=True)),
        sqlalchemy.Column("error", sqlalchemy.Text),
        sqlalchemy.CheckConstraint("singleton", name="policy_releases_state_singleton"),
    )
    metadata.create_all(conn, tables=[releases, state])
    _add_column_if_missing(conn, "eval_record_sources", "record_sha256")
    _add_column_if_missing(conn, "eval_catalog_runs", "source_prefix")
    _add_column_if_missing(conn, "eval_catalog_runs", "record_sha256")
