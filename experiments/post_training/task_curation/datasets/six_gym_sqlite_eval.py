# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execute and compare repair SQL on isolated copies of a task's template database.

The pinned BIRD-Critic evaluator compares a prediction with the reference solution by running both
scripts on one mutable connection, so a reference solution that creates a table, index, or trigger
fails the second time it runs and every submission of that task scores 0. Grading therefore gives
each side its own fresh copy of the template, re-applies the setup SQL to it, and splits every
script with :func:`sqlite3.complete_statement` so trigger bodies and quoted semicolons stay whole.
"""

import re
import shutil
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path

BUSY_TIMEOUT_MS = 30000
"""How long a statement waits for another connection's lock."""

MAX_RESULT_ROWS = 10000
"""Result rows kept per side, matching the pinned evaluator's cap."""

_TRIVIA = re.compile(r"[\s;]+|--[^\n]*|/\*.*?(?:\*/|\Z)", re.DOTALL)

type Rows = list[tuple]
type Normalizer = Callable[[Rows], Rows]


def _has_sql(text: str) -> bool:
    position = 0
    while match := _TRIVIA.match(text, position):
        position = match.end()
    return position < len(text)


def split_statements(script: str) -> list[str]:
    """Split ``script`` at statement boundaries.

    A statement ends at a semicolon only where :func:`sqlite3.complete_statement` sees a whole
    statement, so a trigger body or a quoted semicolon stays inside its statement. A trailing
    statement without a terminating semicolon is kept as the script's last statement.
    """
    statements = []
    start = 0
    for delimiter in re.finditer(";", script):
        candidate = script[start : delimiter.end()]
        if sqlite3.complete_statement(candidate):
            if _has_sql(candidate):
                statements.append(candidate.strip())
            start = delimiter.end()
    tail = script[start:]
    if _has_sql(tail):
        statements.append(tail.strip())
    return statements


def statements_of(scripts: Sequence[str] | str) -> list[str]:
    """Every complete statement in ``scripts``, splitting multi-statement scripts.

    The evaluator hands a test case either the statement list it split from the incoming text or the
    text itself, so both shapes normalize here rather than at every caller.
    """
    if isinstance(scripts, str):
        return split_statements(scripts)
    return [statement for script in scripts for statement in split_statements(str(script))]


def _fetch(cursor: sqlite3.Cursor) -> Rows | None:
    if cursor.description is None:
        return None
    return cursor.fetchall()[:MAX_RESULT_ROWS]


def _apply(connection: sqlite3.Connection, setup: Sequence[str]) -> None:
    """Apply setup statements, stopping at the first failure as the pinned evaluator does."""
    for statement in setup:
        try:
            _fetch_result(connection, statement)
        except sqlite3.Error:
            break


def apply_setup(database: Path, setup: Sequence[str]) -> Path:
    """Apply a task's setup SQL to ``database`` and return it."""
    connection = sqlite3.connect(database)
    try:
        connection.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        _apply(connection, statements_of(setup))
    finally:
        connection.close()
    return database


def execute_script(database: Path, setup: Sequence[str], statements: Sequence[str]) -> Rows | None:
    """Run ``setup`` then ``statements`` on one connection to ``database``.

    Setup is the task's own SQL applied to the database before grading; like the pinned evaluator,
    a failing setup statement stops setup and leaves grading to run against the database as far as
    setup got. Returns the rows of the script's last result-producing statement, or ``None`` when no
    statement produced a result set or the script failed. A failure returns ``None`` rather than
    raising, so one side's error never escapes into the test case.
    """
    rows: Rows | None = None
    connection = sqlite3.connect(database)
    try:
        connection.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        _apply(connection, statements_of(setup))
        for statement in statements_of(statements):
            produced = _fetch_result(connection, statement)
            if produced is not None:
                rows = produced
        return rows
    except sqlite3.Error:
        return None
    finally:
        connection.close()


def _fetch_result(connection: sqlite3.Connection, statement: str) -> Rows | None:
    cursor = connection.execute(statement)
    produced = _fetch(cursor)
    cursor.close()
    connection.commit()
    return produced


def fresh_copy(template: Path, database: Path) -> Path:
    """Copy ``template`` to ``database``, discarding an earlier copy and its journal files."""
    database.parent.mkdir(parents=True, exist_ok=True)
    for path in (database, *database.parent.glob(f"{database.name}-*")):
        path.unlink(missing_ok=True)
    shutil.copy2(template, database)
    return database


def grade_side(template: Path, database: Path, setup: Sequence[str], scripts: Sequence[str]) -> Rows | None:
    """Grade one side on its own fresh copy of ``template`` after re-applying ``setup``."""
    return execute_script(fresh_copy(template, database), setup, scripts)


def fresh_setup_copy(template: Path, database: Path, setup: Sequence[str]) -> Path:
    """A fresh copy of ``template`` at ``database`` with the task's setup SQL applied."""
    return apply_setup(fresh_copy(template, database), setup)


def rows_match(predicted: Rows | None, ground: Rows | None, *, ordered: bool, normalize: Normalizer) -> bool:
    """Whether the prediction's rows equal the reference's, ordered when the task requires it.

    An answer with no rows, or one that failed to execute, never matches: two empty result sets do
    not make a task pass.
    """
    if not predicted or not ground:
        return False
    normalized_predicted = normalize(predicted)
    normalized_ground = normalize(ground)
    if ordered:
        return normalized_predicted == normalized_ground
    return set(normalized_predicted) == set(normalized_ground)
