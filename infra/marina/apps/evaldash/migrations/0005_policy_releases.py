# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Store released eval policy manifests, one row per released version."""

import sqlalchemy
from sqlalchemy.dialects.postgresql import JSONB


def upgrade(conn: sqlalchemy.Connection) -> None:
    metadata = sqlalchemy.MetaData()
    json_type = sqlalchemy.JSON(none_as_null=True).with_variant(JSONB(none_as_null=True), "postgresql")
    table = sqlalchemy.Table(
        "policy_releases",
        metadata,
        sqlalchemy.Column("version", sqlalchemy.Text, primary_key=True),
        sqlalchemy.Column("manifest", json_type, nullable=False),
        sqlalchemy.Column("updated_at", sqlalchemy.DateTime(timezone=True), nullable=False),
    )
    metadata.create_all(conn, tables=[table])
