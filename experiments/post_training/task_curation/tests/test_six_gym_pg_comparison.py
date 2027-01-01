# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression cases for the BIRD PostgreSQL result comparator."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from experiments.post_training.task_curation.datasets.six_gym_pg import EVALUATOR_ROOT


def _load_evaluator_module(monkeypatch, name):
    path = Path(EVALUATOR_ROOT, f"{name}.py")
    module_spec = importlib.util.spec_from_file_location(name, path)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    monkeypatch.setitem(sys.modules, name, module)
    module_spec.loader.exec_module(module)
    return module


@pytest.fixture
def pg_driver(monkeypatch):
    driver = ModuleType("psycopg2")
    driver.Error = type("Error", (Exception,), {})
    driver.OperationalError = type("OperationalError", (Exception,), {})
    driver.ProgrammingError = type("ProgrammingError", (Exception,), {})
    driver.errors = SimpleNamespace(QueryCanceled=type("QueryCanceled", (Exception,), {}))
    pool = ModuleType("psycopg2.pool")
    pool.SimpleConnectionPool = object
    monkeypatch.setitem(sys.modules, "psycopg2", driver)
    monkeypatch.setitem(sys.modules, "psycopg2.pool", pool)


@pytest.fixture
def comparator(monkeypatch, pg_driver):
    backend = ModuleType("postgresql_utils")
    backend.EvaluationUnavailable = type("EvaluationUnavailable", (RuntimeError,), {})
    backend.execute_queries = lambda queries, *args: queries[0]
    backend.perform_query_on_postgresql_databases = lambda *args: None
    monkeypatch.setitem(sys.modules, "postgresql_utils", backend)
    return _load_evaluator_module(monkeypatch, "postgresql_test_utils")


@pytest.mark.parametrize(
    "candidate, reference, expected",
    [
        ([], [], 1),
        ([(1,), (2,), (1,)], [(1,), (1,), (2,)], 1),
        ([(1,), (2,)], [(1,), (1,), (2,)], 0),
        ([(True,)], [(1,)], 0),
        ([(None,)], [("",)], 0),
        ([(3, 5)], [(5, 3)], 0),
        ([([1, 2], {"count": 4})], [([1, 2], {"count": 4})], 1),
    ],
)
def test_result_comparison(comparator, candidate, reference, expected):
    assert comparator.ex_base([(candidate, False, False)], [(reference, False, False)], "test", None) == expected


@pytest.mark.parametrize("reference", [(None, True, False), (None, False, True), (None, False, False)])
def test_reference_execution_failure_is_not_a_candidate_score(comparator, reference):
    with pytest.raises(comparator.EvaluationUnavailable):
        comparator.ex_base([([(1,)], False, False)], [reference], "test", None)


def test_candidate_sql_error_is_a_negative_grade(comparator):
    assert comparator.ex_base([(None, True, False)], [([(1,)], False, False)], "test", None) == 0


def test_candidate_comparison_timeout_is_not_a_negative_grade(comparator):
    with pytest.raises(comparator.EvaluationUnavailable):
        comparator.ex_base([(None, False, True)], [([(1,)], False, False)], "test", None)


@pytest.mark.parametrize(
    "candidate_count, reference_count, expected",
    [(10_000, 10_000, "success"), (10_001, 10_000, "infra_error"), (10_000, 10_001, "infra_error")],
)
def test_evaluator_does_not_grade_a_truncated_result(monkeypatch, pg_driver, candidate_count, reference_count, expected):
    logger = _load_evaluator_module(monkeypatch, "logger")
    backend = _load_evaluator_module(monkeypatch, "postgresql_utils")
    _load_evaluator_module(monkeypatch, "postgresql_test_utils")
    evaluator = _load_evaluator_module(monkeypatch, "single_instance_eval_postgresql")
    query_results = {
        "SELECT candidate": [(index,) for index in range(candidate_count)],
        "SELECT reference": [(index,) for index in range(reference_count)],
    }

    class Cursor:
        def execute(self, query):
            self.rows = query_results.get(query, [])

        def fetchmany(self, limit):
            return self.rows[:limit]

        def close(self):
            pass

    connection = SimpleNamespace(cursor=Cursor, commit=lambda: None, rollback=lambda: None)
    monkeypatch.setattr(backend, "_get_or_init_pool", lambda db_name: None)
    monkeypatch.setattr(evaluator, "get_connection_for_phase", lambda db_name, log: connection)
    monkeypatch.setattr(evaluator, "reset_and_restore_database", lambda *args: None)
    case = {
        "db_id": "test",
        "issue_sql": "SELECT broken",
        "pred_sqls": "SELECT candidate",
        "sol_sql": "SELECT reference",
        "test_cases": ["def test_case(pred, gold, db, conn): return ex_base(pred, gold, db, conn) == 1"],
    }

    result = evaluator.evaluate_instance(case, SimpleNamespace(mode="pred"), logger.NullLogger())

    assert result["status"] == expected
    assert result["passed_test_cases"] == int(expected == "success")
    if expected == "infra_error":
        assert "ResultLimitExceeded" in result["error_message"]
