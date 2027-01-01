# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a SQaLe reply by executing its SQLite query against the row's seeded database.

``schema.zlib`` in ``/tests`` holds the schema's DDL and the rows of the question's relevant
tables. The gold query and the candidate query run on the same in-memory database; the reward is
1 when their first 50 result rows match (order-sensitive only when the gold query has a top-level
ORDER BY), 0 when the candidate is not a single read-only SELECT/WITH query or its result differs.
A gold query that cannot execute is infrastructure failure, not a zero.
"""

import json
import re
import sqlite3
import zlib
from pathlib import Path

SOLUTION = re.compile(r"<solution>(.*?)</solution>", re.DOTALL | re.IGNORECASE)
FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
READ_QUERY = re.compile(r"(?is)^\s*(?:select|with)\b")
DDL_SPLIT = re.compile(r";\s*")
RESULT_ROWS = 50
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1
_FLOAT_MAX = 1.7976931348623157e308


def extract_sql(text: str) -> str:
    match = SOLUTION.search(text)
    if match:
        return match.group(1).strip()
    match = FENCE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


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
    for statement in DDL_SPLIT.split(schema.get("full_schema") or ""):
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


def _cell_key(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return f"int:{int(value)}"
    if isinstance(value, int):
        return f"int:{value}"
    if isinstance(value, float):
        return f"float:{round(value, 6):.6f}"
    if isinstance(value, bytes):
        return f"bytes:{value.hex()}"
    return f"str:{value}"


def _row_key(row) -> tuple[str, ...]:
    return tuple(_cell_key(value) for value in row)


def rows_match(expected: list, actual: list, *, ordered: bool) -> bool:
    expected_keys = [_row_key(row) for row in expected]
    actual_keys = [_row_key(row) for row in actual]
    if len(expected_keys) != len(actual_keys):
        return False
    if ordered:
        return expected_keys == actual_keys
    return sorted(expected_keys) == sorted(actual_keys)


def main() -> None:
    config = json.loads(Path("/tests/config.json").read_text())
    reply = Path("/app/answer.txt").read_text()
    sql = extract_sql(reply)
    if not READ_QUERY.match(sql):
        print(0.0)
        return
    schema = json.loads(zlib.decompress(Path("/tests/schema.zlib").read_bytes()))
    conn = build_database(schema)
    try:
        candidate = conn.execute(sql).fetchmany(RESULT_ROWS)
    except sqlite3.Error:
        print(0.0)
        return
    try:
        gold = conn.execute(config["gold_sql"]).fetchmany(RESULT_ROWS)
    except sqlite3.Error as error:
        raise SystemExit(f"The gold query cannot execute: {error}") from error
    matched = rows_match(gold, candidate, ordered=bool(config["order_significant"]))
    print(1.0 if matched else 0.0)


if __name__ == "__main__":
    main()
