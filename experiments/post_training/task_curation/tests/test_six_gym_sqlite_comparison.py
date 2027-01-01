# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SQLite grading preserves order policy and distinguishes unavailable reference runs."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from experiments.post_training.task_curation.datasets.six_gym_sqlite import GRADE_SCRIPT_PATH


@pytest.fixture
def grader(monkeypatch):
    evaluator = ModuleType("single_instance_eval_sqlite")
    evaluator.ex_base = object()
    evaluator.run_preprocessing = object()
    evaluator.TEST_CASE_DEFAULT = """
def test_case(pred_sqls, sol_sqls, db, conn, conditions):
    assert ex_base(remove_distinct(pred_sqls), remove_distinct(sol_sqls), db, conn, conditions) == 1
"""
    sqlite = ModuleType("sqlite_test_utils")
    sqlite.execute_queries = lambda query, *args: query
    sqlite.preprocess_results = lambda rows: rows
    logger = ModuleType("logger")
    logger.NullLogger = object
    monkeypatch.setitem(sys.modules, "single_instance_eval_sqlite", evaluator)
    monkeypatch.setitem(sys.modules, "sqlite_test_utils", sqlite)
    monkeypatch.setitem(sys.modules, "logger", logger)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec = importlib.util.spec_from_file_location("bird_sqlite_grader", GRADE_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "predicted, reference, requires_order, expected",
    [
        ([], [], False, 1),
        ([(1,), (1,)], [(1,)], False, 0),
        ([(1,), (2,)], [(2,), (1,)], False, 1),
        ([(1,), (2,)], [(2,), (1,)], True, 0),
        ([(None,)], [(0,)], False, 0),
    ],
)
def test_correct_result_order_and_multiplicity(grader, predicted, reference, requires_order, expected):
    candidate = (predicted, False, False)
    gold = (reference, False, False)
    assert grader.compare_query_results(candidate, gold, "test", None, {"order": requires_order}) == expected


def test_reference_errors_produce_no_verdict(grader):
    with pytest.raises(grader.EvaluationUnavailable):
        grader.compare_query_results(([(1,)], False, False), (None, True, False), "test", None)


def test_candidate_syntax_failure_remains_wrong(grader):
    assert grader.compare_query_results((None, True, False), ([(1,)], False, False), "test", None) == 0


def test_candidate_comparison_timeout_is_not_a_negative_grade(grader):
    with pytest.raises(grader.EvaluationUnavailable):
        grader.compare_query_results((None, False, True), ([(1,)], False, False), "test", None)


def test_reference_failure_prevents_candidate_verdict(grader, monkeypatch, tmp_path):
    modes = []

    def evaluate(data, args, logger):
        modes.append(args.mode)
        return {"status": "failed"}

    monkeypatch.setattr(grader.single_instance_eval_sqlite, "evaluate_instance", evaluate, raising=False)
    template = Path(tmp_path, "sample_template.sqlite")
    template.write_bytes(b"fixture")
    with pytest.raises(grader.EvaluationUnavailable):
        grader.grade_submission({"db_id": "sample"}, template)
    assert modes == ["gold"]


def test_candidate_runs_on_a_fresh_database_copy(grader, monkeypatch, tmp_path):
    modes = []

    def evaluate(data, args, logger):
        modes.append(args.mode)
        candidate = Path(grader.os.environ[grader.DATABASE_PATH_VARIABLE])
        assert candidate.read_bytes() == b"fixture"
        candidate.write_bytes(b"mutated")
        return {"status": "success"}

    monkeypatch.setattr(grader.single_instance_eval_sqlite, "evaluate_instance", evaluate, raising=False)
    template = Path(tmp_path, "sample_template.sqlite")
    template.write_bytes(b"fixture")
    assert grader.grade_submission({"db_id": "sample"}, template)
    assert modes == ["gold", "pred"]


def test_database_setup_failure_produces_no_verdict(grader):
    with pytest.raises(grader.EvaluationUnavailable):
        grader.preprocess_database((None, True, False), "test", None, None)


def test_default_grader_preserves_distinct_in_candidate(grader, monkeypatch, tmp_path):
    expected = [(1,), (1,), (2,)]
    gold_sql = "SELECT value FROM sample;"
    candidate_sql = "SELECT DISTINCT value FROM sample;"

    def execute(queries, *args):
        return ([(1,), (2,)] if "DISTINCT" in queries[0] else expected), False, False

    def evaluate(data, args, logger):
        if args.mode == "gold":
            return {"status": "success"}
        evaluator = grader.single_instance_eval_sqlite
        namespace = {
            "ex_base": evaluator.ex_base,
            "remove_distinct": lambda queries: [query.replace("DISTINCT ", "") for query in queries],
        }
        exec(evaluator.TEST_CASE_DEFAULT, namespace)
        try:
            namespace["test_case"]([data["pred_sqls"]], [data["sol_sql"]], "sample", None, {})
        except AssertionError:
            return {"status": "failed"}
        return {"status": "success"}

    (tmp_path / "sample_template.sqlite").write_bytes(b"fixture")
    metadata = tmp_path / "meta.json"
    metadata.write_text(json.dumps({"db_id": "sample", "instance_id": "one", "sol_sql": gold_sql}))
    solution = tmp_path / "solution.sql"
    solution.write_text(candidate_sql)
    reward = tmp_path / "reward.txt"
    monkeypatch.setattr(grader, "REWARD_PATH", reward)
    monkeypatch.setattr(grader, "SOLUTION_PATH", solution)
    monkeypatch.setattr(grader, "DATABASE_ROOT", tmp_path)
    monkeypatch.setattr(grader.single_instance_eval_sqlite, "evaluate_instance", evaluate, raising=False)
    monkeypatch.setattr(grader.sqlite_test_utils, "execute_queries", execute)
    original_test = grader.single_instance_eval_sqlite.TEST_CASE_DEFAULT
    grader.main(metadata)
    assert reward.read_text() == "0.0\n"
    assert grader.single_instance_eval_sqlite.TEST_CASE_DEFAULT == original_test
