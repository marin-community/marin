# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export live Atlas v2 catalog state into a local SQLite DB (Option A worker base).

Reads the Marina app's read-only query endpoint and writes the registry, valid stage
receipts, and the current load into a ``LocalAtlasDb``-shaped SQLite file. Workers in the
cluster cannot reach Marina (no Cloudflare Access token), so the run's DB travels with the
job, and stage results are written back exactly as a Postgres run would write them.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

import click
from marina.client import DEFAULT_MARINA_URL, applet_query

from experiments.post_training.atlas_v2.db import LocalAtlasDb

DEFAULT_APP_ID = "c9742a15-fb46-4d56-bc88-aa916351ebd3"
PAGE_SIZE = 500

_TABLES = (
    "atlas_v2_source_registry",
    "atlas_v2_stage_receipts",
    "atlas_v2_loads",
    "atlas_v2_load_sources",
    "atlas_v2_current",
)
_ORDER_COLUMNS = {
    "atlas_v2_source_registry": "source_id",
    "atlas_v2_stage_receipts": "receipt_id",
    "atlas_v2_loads": "load_id",
    "atlas_v2_load_sources": "source_id",
    "atlas_v2_current": "singleton_id",
}
_WHERE_CLAUSES: dict[str, str] = {}


def _table_columns(path: Path, table: str) -> list[str]:
    with sqlite3.connect(path) as conn:
        return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]


def _coerce(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return value


@click.command()
@click.option("--app-id", default=DEFAULT_APP_ID, show_default=True)
@click.option("--out", "out_path", required=True, type=click.Path(dir_okay=False))
@click.option(
    "--include-revoked/--valid-only",
    default=False,
    show_default=True,
    help="Carry revoked receipts too, so a wave can restore an ingest-time receipt it must honour.",
)
def main(app_id: str, out_path: str, include_revoked: bool) -> None:
    """Export the live app's Atlas v2 tables into ``--out``."""
    query = applet_query(DEFAULT_MARINA_URL, app_id)

    def fetch(sql: str) -> list[dict[str, Any]]:
        result = query(sql, {})
        return result["rows"] if isinstance(result, dict) and "rows" in result else result

    load_id = fetch("SELECT load_id FROM atlas_v2_current WHERE singleton_id = 1")[0]["load_id"]
    export: dict[str, list[dict[str, Any]]] = {}
    for table in _TABLES:
        where = _WHERE_CLAUSES.get(table)
        if table == "atlas_v2_stage_receipts" and not include_revoked:
            where = "revoked_at IS NULL"
        if table in ("atlas_v2_loads", "atlas_v2_load_sources"):
            where = f"load_id = '{load_id}'"
        clause = f" WHERE {where}" if where else ""
        rows: list[dict[str, Any]] = []
        while True:
            page = fetch(
                f"SELECT * FROM {table}{clause} ORDER BY {_ORDER_COLUMNS[table]} LIMIT {PAGE_SIZE} OFFSET {len(rows)}"
            )
            rows.extend(page)
            if len(page) < PAGE_SIZE:
                break
        export[table] = rows
        click.echo(f"{table}: {len(rows)} rows", err=True)

    out = Path(out_path)
    out.unlink(missing_ok=True)
    LocalAtlasDb(out).close()

    columns_by_table = {table: _table_columns(out, table) for table in export}
    with sqlite3.connect(out) as conn:
        for table, rows in export.items():
            if not rows:
                continue
            columns = [name for name in columns_by_table[table] if name in rows[0]]
            placeholders = ", ".join(f":{name}" for name in columns)
            conn.executemany(
                f"INSERT OR REPLACE INTO {table} ({', '.join(columns)}) VALUES ({placeholders})",
                [{name: _coerce(row.get(name)) for name in columns} for row in rows],
            )
    click.echo(json.dumps({table: len(rows) for table, rows in export.items()}, sort_keys=True))


if __name__ == "__main__":
    main()
