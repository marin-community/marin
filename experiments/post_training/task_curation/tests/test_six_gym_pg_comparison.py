# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression cases for the BIRD PostgreSQL result comparator."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from experiments.post_training.task_curation.datasets.six_gym_pg import EVALUATOR_ROOT


@pytest.fixture
def comparator(monkeypatch):
    driver = ModuleType("psycopg2")
    driver.OperationalError = type("OperationalError", (Exception,), {})
    backend = ModuleType("postgresql_utils")
    backend.execute_queries = lambda queries, *args: queries[0]
    backend.perform_query_on_postgresql_databases = lambda *args: None
    monkeypatch.setitem(sys.modules, "psycopg2", driver)
    monkeypatch.setitem(sys.modules, "postgresql_utils", backend)
    path = Path(EVALUATOR_ROOT, "postgresql_test_utils.py")
    module_spec = importlib.util.spec_from_file_location("bird_pg_comparator", path)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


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
    with pytest.raises(comparator.ReferenceExecutionError):
        comparator.ex_base([([(1,)], False, False)], [reference], "test", None)


def test_candidate_sql_error_is_a_negative_grade(comparator):
    assert comparator.ex_base([(None, True, False)], [([(1,)], False, False)], "test", None) == 0


def test_candidate_comparison_timeout_is_not_a_negative_grade(comparator):
    with pytest.raises(comparator.ReferenceExecutionError, match="candidate comparison exceeded"):
        comparator.ex_base([(None, False, True)], [([(1,)], False, False)], "test", None)
