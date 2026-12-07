# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run Atlas's packaged schema upgrades in Marina's app release transaction."""

from importlib import import_module
from pathlib import Path

from sqlalchemy import Connection, text

MIGRATIONS = Path(__file__).with_name("migrations")


def apply_migrations(connection: Connection) -> None:
    """Apply each numbered upgrade once in the app's schema."""
    connection.execute(
        text(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(name TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
        )
    )
    applied = set(connection.execute(text("SELECT name FROM schema_migrations")).scalars())
    names = sorted(path.stem for path in MIGRATIONS.glob("m[0-9][0-9][0-9][0-9]_*.py"))
    if unknown := applied.difference(names):
        raise RuntimeError(f"Atlas database has migrations unknown to this package: {sorted(unknown)}")
    for name in names:
        if name in applied:
            continue
        import_module(f"{__package__}.migrations.{name}").upgrade(connection)
        connection.execute(text("INSERT INTO schema_migrations (name) VALUES (:name)"), {"name": name})
