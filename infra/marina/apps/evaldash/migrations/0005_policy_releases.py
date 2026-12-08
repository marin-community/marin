# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Store released eval policy manifests and ingest probe state."""

import sqlalchemy
from sqlalchemy.dialects.postgresql import JSONB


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
