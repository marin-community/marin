# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a SQaLe reply by executing its SQLite query against the row's seeded database.

``schema.zlib`` in ``/tests`` holds the schema's DDL and the rows of the question's relevant
tables. The gold query and the candidate query run on the same in-memory database. The candidate
passes the shipped text-to-SQL comparator's static single-SELECT guard and a SQLite read-only
connection, then its first 50 result rows are compared with the gold query's by the shipped
``results_equivalent`` helper (order-sensitive only for a top-level ORDER BY). A gold query that
cannot execute is infrastructure failure, not a zero.

As in the SQaLe release's own ``build_database`` loader, DDL statements SQLite rejects and rows
that violate a constraint are skipped while seeding the in-memory database.
"""

import json
import sqlite3
import sys
import zlib
from pathlib import Path

sys.path.insert(0, "/tests")

import text_to_sql_scoring as scoring

RESULT_ROWS = 50
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1
_FLOAT_MAX = 1.7976931348623157e308


def _coerce(value):
    if isinstance(value, dict | list):
        return json.dumps(value)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return max(_INT64_MIN, min(_INT64_MAX, value))
    if isinstance(value, float):
        return max(-_FLOAT_MAX, min(_FLOAT_MAX, value))
    return value


def _quote(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def build_database(schema: dict) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = OFF")
    for statement in scoring.split_statements(schema.get("full_schema") or ""):
        if not statement.strip():
            continue
        try:
            conn.execute(statement)
        except sqlite3.Error:
            pass
    for table, table_rows in (schema.get("rows") or {}).items():
        if not isinstance(table_rows, list):
            continue
        rows = [row for row in table_rows if isinstance(row, dict)]
        if not rows:
            continue
        columns = list(rows[0].keys())
        columns_sql = ", ".join(_quote(column) for column in columns)
        placeholders = ", ".join("?" for _ in columns)
        insert_sql = f"INSERT OR IGNORE INTO {_quote(table)} ({columns_sql}) VALUES ({placeholders})"
        for row in rows:
            try:
                conn.execute(insert_sql, [_coerce(row.get(column)) for column in columns])
            except (sqlite3.Error, OverflowError):
                pass
    conn.commit()
    return conn


def _run(conn: sqlite3.Connection, sql: str) -> tuple[int, list[tuple]]:
    cursor = conn.execute(sql)
    rows = [tuple(row) for row in cursor.fetchmany(RESULT_ROWS)]
    return len(cursor.description or ()), rows


def main() -> None:
    config = json.loads(Path("/tests/config.json").read_text())
    reply = Path("/app/answer.txt").read_text()
    allowed, sql = scoring.guard_candidate_sql(scoring.extract_sql(reply))
    if not allowed:
        print(0.0)
        return
    schema = json.loads(zlib.decompress(Path("/tests/schema.zlib").read_bytes()))
    conn = build_database(schema)
    conn.execute("PRAGMA query_only = ON")
    try:
        candidate = _run(conn, sql)
    except sqlite3.Error:
        print(0.0)
        return
    try:
        gold = _run(conn, config["gold_sql"])
    except sqlite3.Error as error:
        raise SystemExit(f"The gold query cannot execute: {error}") from error
    matched, _detail = scoring.results_equivalent(gold, candidate, order_significant=bool(config["order_significant"]))
    print(1.0 if matched else 0.0)


if __name__ == "__main__":
    main()
