# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from types import ModuleType

import pytest
from taskcompendium.models import ArtifactKind, FileReward, GraderMachine, MissingArtifactPolicy, ScriptGrader, Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import six_gym_pg, six_gym_pg_transactions
from experiments.post_training.task_curation.datasets.six_gym_pg import convert
from experiments.post_training.task_curation.datasets.six_gym_pg_transactions import (
    RollbackOnlyConnection,
    rollback_only_transactions,
)

SOLUTION_PATH = "/workspace/solution.sql"


def _row(**overrides) -> RawRow:
    data = {
        "instance_id": "TRAIN_198",
        "issue_sql": ["SELECT id FROM public_review_platform.review;"],
        "dialect": "PostgreSQL",
        "db_id": "public_review_platform",
        "clean_up_sql": [],
        "test_cases": ["def test_case(pred_sqls, sol_sqls, db_name, conn):\n    return 1\n"],
        "sol_sql": ["SELECT id FROM review;"],
        "query": "Fix the review lookup.",
        "preprocess_sql": ["CREATE TABLE review (id INTEGER);"],
        **overrides,
    }
    return RawRow("row-198", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def test_conversion_declares_the_solution_file_for_the_prompt_output_and_grader():
    task = convert(_row(), ConversionContext({}, None))
    assert task.output_paths == (SOLUTION_PATH,)
    assert SOLUTION_PATH in task.context.events[0].content
    assert isinstance(task.grader, ScriptGrader)
    assert task.grader.answer_path is None
    assert isinstance(task.grader.reward, FileReward)
    placement = task.grader.placement
    assert isinstance(placement, GraderMachine)
    # The grader collects the agent's file, and a run without it grades the empty submission instead of erroring.
    assert [(artifact.source, artifact.target, artifact.kind, artifact.missing) for artifact in placement.artifacts] == [
        (SOLUTION_PATH, SOLUTION_PATH, ArtifactKind.FILE, MissingArtifactPolicy.SKIP)
    ]
    verifier = {item.path: resource_bytes(item) for item in task.resources.verifier}
    assert {"grade.py", "meta.json", "six_gym_pg_transactions.py"} <= set(verifier)
    meta = json.loads(verifier["meta.json"])
    assert meta["db_id"] == "public_review_platform"
    assert meta["preprocess_sql"] == ["CREATE TABLE review (id INTEGER);"]
    assert "SELECT id FROM review;" not in task.context.events[0].content


@pytest.mark.parametrize("db_id", sorted(six_gym_pg.DATABASES))
def test_every_database_runs_on_a_digest_pinned_image(db_id: str):
    task = convert(_row(db_id=db_id), ConversionContext({}, None))
    environment = task.environment_requirements
    assert environment.docker_build is None
    assert environment.docker_image is not None
    assert environment.docker_image.startswith("cr.hf.co/open-athena/")
    assert "@sha256:" in environment.docker_image
    assert "psql" in environment.setup_commands[0]


def test_unknown_database_and_dialect_are_rejected():
    database_rejected = convert(_row(db_id="not_a_database"), ConversionContext({}, None))
    assert isinstance(database_rejected, ImportRejection) and database_rejected.reason == "unsupported_database"
    dialect_rejected = convert(_row(dialect="MySQL"), ConversionContext({}, None))
    assert isinstance(dialect_rejected, ImportRejection) and dialect_rejected.reason == "unsupported_dialect"


def test_setup_creates_the_task_database_its_role_owns():
    setup = convert(_row(), ConversionContext({}, None)).environment_requirements.setup_commands[0]
    assert "ALTER ROLE root WITH LOGIN CREATEDB PASSWORD '123123'" in setup
    assert "ALTER DATABASE public_review_platform_template OWNER TO root" in setup
    assert setup.index("ALTER DATABASE public_review_platform_template OWNER TO root") < setup.index(
        "createdb -h 127.0.0.1 -U root public_review_platform --template=public_review_platform_template"
    )


class FakeCursor:
    def __init__(self, connection: "FakeConnection") -> None:
        self._connection = connection

    def execute(self, statement: str) -> None:
        self._connection.executed.append(statement)

    def close(self) -> None:
        pass


class FakeConnection:
    """A connection that records the statements and the transaction calls the evaluator makes."""

    def __init__(self) -> None:
        self.executed: list[str] = []
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1

    def close(self) -> None:
        self.closed = True


class FakePool:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    def getconn(self) -> FakeConnection:
        return self.connection

    def putconn(self, connection: FakeConnection) -> None:
        raise AssertionError("a rollback-only connection is discarded, never returned to the pool")


def _fake_vendored_modules(connection: FakeConnection) -> tuple[ModuleType, ModuleType]:
    pool = FakePool(connection)

    def perform_query_on_postgresql_databases(query: str, db_name: str, conn=None):
        if conn is None:
            conn = pool.getconn()
        conn.cursor().execute(query)
        conn.commit()
        return ["row"], conn

    def close_postgresql_connection(db_name: str, conn) -> None:
        pool.putconn(conn)

    postgresql = ModuleType("postgresql_utils")
    postgresql.perform_query_on_postgresql_databases = perform_query_on_postgresql_databases
    postgresql.close_postgresql_connection = close_postgresql_connection
    postgresql._get_or_init_pool = lambda db_name: pool
    evaluator = ModuleType("single_instance_eval_postgresql")
    evaluator.perform_query_on_postgresql_databases = perform_query_on_postgresql_databases
    evaluator.close_postgresql_connection = close_postgresql_connection
    return postgresql, evaluator


def test_commits_release_a_savepoint_instead_of_ending_the_transaction():
    connection = FakeConnection()
    guard = RollbackOnlyConnection(connection)
    guard.commit()
    guard.rollback()
    savepoint = six_gym_pg_transactions.SAVEPOINT
    assert connection.executed == [
        f"SAVEPOINT {savepoint}",
        f"RELEASE SAVEPOINT {savepoint}",
        f"SAVEPOINT {savepoint}",
        f"ROLLBACK TO SAVEPOINT {savepoint}",
        f"SAVEPOINT {savepoint}",
    ]
    assert (connection.commits, connection.rollbacks) == (0, 0)


def test_evaluation_statements_run_on_one_guarded_connection_and_are_rolled_back():
    connection = FakeConnection()
    postgresql, evaluator = _fake_vendored_modules(connection)
    original_query = postgresql.perform_query_on_postgresql_databases
    original_close = evaluator.close_postgresql_connection
    with rollback_only_transactions(postgresql, evaluator):
        _, conn = evaluator.perform_query_on_postgresql_databases("SELECT 1", "public_review_platform")
        assert isinstance(conn, RollbackOnlyConnection)
        _, first = postgresql.perform_query_on_postgresql_databases(
            "CREATE TABLE review (id INTEGER)", "public_review_platform"
        )
        assert isinstance(first, RollbackOnlyConnection)
        _, second = evaluator.perform_query_on_postgresql_databases(
            "SELECT id FROM review", "public_review_platform", conn
        )
        assert second is first
        evaluator.close_postgresql_connection("public_review_platform", first)
        assert connection.closed
        assert connection.rollbacks == 1
    assert connection.commits == 0
    assert connection.executed.count(f"RELEASE SAVEPOINT {six_gym_pg_transactions.SAVEPOINT}") == 3
    assert postgresql.perform_query_on_postgresql_databases is original_query
    assert evaluator.close_postgresql_connection is original_close


def test_an_enum_value_added_by_the_open_transaction_commits_and_retries():
    connection = FakeConnection()
    postgresql, evaluator = _fake_vendored_modules(connection)
    calls: list[str] = []

    class UnsafeNewEnumValue(Exception):
        pgcode = six_gym_pg_transactions.UNSAFE_NEW_ENUM_VALUE

    def flaky(query: str, db_name: str, conn=None):
        calls.append(query)
        if len(calls) == 1:
            conn.cursor().execute(query)
            raise UnsafeNewEnumValue("unsafe use of new value")
        conn.cursor().execute(query)
        conn.commit()
        return ["row"], conn

    postgresql.perform_query_on_postgresql_databases = flaky
    evaluator.perform_query_on_postgresql_databases = flaky
    with rollback_only_transactions(postgresql, evaluator):
        rows, _ = evaluator.perform_query_on_postgresql_databases("SELECT season FROM games", "olympics")
    assert rows == ["row"]
    assert calls == ["SELECT season FROM games", "SELECT season FROM games"]
    assert connection.commits == 1
    savepoint = six_gym_pg_transactions.SAVEPOINT
    assert connection.executed.count(f"SAVEPOINT {savepoint}") == 3
    assert f"RELEASE SAVEPOINT {savepoint}" in connection.executed


def test_open_guarded_connections_are_discarded_when_the_block_raises():
    connection = FakeConnection()
    postgresql, evaluator = _fake_vendored_modules(connection)
    with pytest.raises(RuntimeError):
        with rollback_only_transactions(postgresql, evaluator):
            postgresql.perform_query_on_postgresql_databases("SELECT 1", "public_review_platform")
            raise RuntimeError("evaluation crashed")
    assert (connection.rollbacks, connection.closed) == (1, True)
