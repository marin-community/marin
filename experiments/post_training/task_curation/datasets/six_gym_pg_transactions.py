# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one BIRD-Critic PostgreSQL evaluation inside a transaction that is rolled back.

The vendored evaluator commits after every statement it executes, so the setup DDL a task declares
would outlive the grading run and the next run would fail on ``relation ... already exists``. This
module keeps the run's statements visible to each other while leaving the database as it found it:
the connection's commits release a savepoint inside one open transaction instead of ending it, and
the evaluation closes that transaction with a rollback.

PostgreSQL refuses to use an enum value that the same transaction added (SQLSTATE 55P04), which
some tasks' setup SQL does (``ALTER TYPE ... ADD VALUE``) before a query that filters on it. The
guard answers that one rule by committing the open transaction and retrying the statement: the
setup SQL becomes durable for the rest of this run, and the pre-run template restore and the
evaluator's own reset at the end keep it from reaching any other run.

The guard wraps the evaluator's own connection rather than cloning the database template per run:
the evaluator already resets its database from the task's template when it finishes, and a second
clone would cost every grading run a full copy while the evaluator keeps using the declared name.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType
from typing import Any, Protocol

QUERY_FUNCTION = "perform_query_on_postgresql_databases"
CLOSE_FUNCTION = "close_postgresql_connection"
SAVEPOINT = "six_gym_pg_rollback_only"
UNSAFE_NEW_ENUM_VALUE = "55P04"
"""PostgreSQL's SQLSTATE for using an enum value added by the open transaction."""


class Connection(Protocol):
    """The psycopg2 connection surface the guard and the vendored evaluator use."""

    def cursor(self) -> Any: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
    def close(self) -> None: ...


class RollbackOnlyConnection:
    """One connection whose commits release and reopen a savepoint inside its open transaction.

    Releasing a savepoint keeps every statement's effect visible to the statements that follow,
    including the test cases, while the enclosing transaction stays open for the final rollback.
    A statement that fails rolls back to the savepoint, undoing only that statement.
    """

    def __init__(self, connection: Connection) -> None:
        self._connection = connection
        self._execute(f"SAVEPOINT {SAVEPOINT}")

    def _execute(self, statement: str) -> None:
        cursor = self._connection.cursor()
        try:
            cursor.execute(statement)
        finally:
            cursor.close()

    def commit(self) -> None:
        self._execute(f"RELEASE SAVEPOINT {SAVEPOINT}")
        self._execute(f"SAVEPOINT {SAVEPOINT}")

    def rollback(self) -> None:
        self._execute(f"ROLLBACK TO SAVEPOINT {SAVEPOINT}")
        self._execute(f"SAVEPOINT {SAVEPOINT}")

    def commit_transaction(self) -> None:
        """Commit the enclosing transaction and open a fresh one, for DDL that PostgreSQL cannot use in place."""
        self._connection.commit()
        self._execute(f"SAVEPOINT {SAVEPOINT}")

    def cursor(self) -> Any:
        return self._connection.cursor()

    def discard(self) -> None:
        """Roll the enclosing transaction back and close the connection."""
        self._connection.rollback()
        self._connection.close()

    def __getattr__(self, name: str) -> Any:
        try:
            connection = self.__dict__["_connection"]
        except KeyError as error:
            raise AttributeError(name) from error
        return getattr(connection, name)


@contextmanager
def rollback_only_transactions(postgresql: ModuleType, *importing_modules: ModuleType) -> Iterator[None]:
    """Execute the block's queries on guarded connections and roll every one of them back.

    ``postgresql`` is the vendored ``postgresql_utils`` module: its pool supplies the guarded
    connection and its own copies of the two patched functions are the originals. Each importing
    module that bound those functions by name is patched too, because the evaluator and its test
    cases call the names they imported rather than the defining module's.
    """
    original_query = getattr(postgresql, QUERY_FUNCTION)
    guards: dict[str, RollbackOnlyConnection] = {}

    def guard_for(db_name: str) -> RollbackOnlyConnection:
        guard = guards.get(db_name)
        if guard is None:
            guard = RollbackOnlyConnection(postgresql._get_or_init_pool(db_name).getconn())
            guards[db_name] = guard
        return guard

    def staged_query(query: str, db_name: str, conn: Connection | None = None) -> tuple[Any, RollbackOnlyConnection]:
        guard = conn if isinstance(conn, RollbackOnlyConnection) else guard_for(db_name)
        try:
            result, _ = original_query(query, db_name, conn=guard)
        except Exception as error:
            if getattr(error, "pgcode", None) != UNSAFE_NEW_ENUM_VALUE:
                raise
            guard.commit_transaction()
            result, _ = original_query(query, db_name, conn=guard)
        return result, guard

    def staged_close(db_name: str, conn: Connection | None = None) -> None:
        guard = conn if isinstance(conn, RollbackOnlyConnection) else guards.get(db_name)
        if guard is None:
            return
        guards.pop(db_name, None)
        guard.discard()

    patches: list[tuple[ModuleType, str, Any]] = [
        (postgresql, QUERY_FUNCTION, staged_query),
        (postgresql, CLOSE_FUNCTION, staged_close),
        *((module, QUERY_FUNCTION, staged_query) for module in importing_modules),
        *((module, CLOSE_FUNCTION, staged_close) for module in importing_modules if hasattr(module, CLOSE_FUNCTION)),
    ]
    originals = [(module, name, getattr(module, name)) for module, name, _ in patches]
    try:
        for module, name, replacement in patches:
            setattr(module, name, replacement)
        yield
    finally:
        for module, name, original in originals:
            setattr(module, name, original)
        for db_name in sorted(guards):
            guards[db_name].discard()
        guards.clear()
