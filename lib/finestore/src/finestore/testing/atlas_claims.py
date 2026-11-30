# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Controlled database time for dispatch recovery in disposable Postgres."""

from datetime import datetime

from sqlalchemy import Connection


def set_dispatch_clock(connection: Connection, when: datetime) -> None:
    """Replace only the isolated test database's clock; runtime uses clock_timestamp."""
    value = when.isoformat()
    connection.exec_driver_sql(
        "CREATE OR REPLACE FUNCTION atlas_ledger.dispatch_clock() RETURNS TIMESTAMPTZ "
        f"LANGUAGE SQL VOLATILE AS $$ SELECT '{value}'::timestamptz $$"
    )
