# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade one SQLite repair answer with the pinned BIRD-Critic SQLite evaluator."""

import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, "/opt/birdcritic")

import single_instance_eval_sqlite
import sqlite_test_utils
from logger import NullLogger

REWARD_PATH = Path("/logs/verifier/reward.txt")
SOLUTION_PATH = Path("/workspace/solution.sql")
DATABASE_ROOT = Path("/opt/databases")
DATABASE_PATH_VARIABLE = "EPHEMERAL_DB_PATH"
REFERENCE_UNAVAILABLE = "SQLite reference execution is unavailable"
COMPARISON_TIMEOUT = "SQLite candidate comparison exceeded its SQL deadline"
DEFAULT_RESULT_TEST = """
def test_case(pred_sqls, sol_sqls, db_path, conn, conditions):
    assert ex_base(pred_sqls, sol_sqls, db_path, conn, conditions) == 1
"""
DATABASE_FAILURES = (
    "unable to open database file",
    "disk i/o error",
    "database or disk is full",
    "database disk image is malformed",
    "file is not a database",
    "failed to get database connection",
    "unexpected error:",
    "missing required fields:",
    REFERENCE_UNAVAILABLE.lower(),
    COMPARISON_TIMEOUT.lower(),
)


class EvaluationUnavailable(RuntimeError):
    """The SQLite verifier could not produce a valid verdict."""


def compare_query_results(predicted_sql, reference_sql, database, connection, conditions=None):
    """Compare normalized SQLite rows in order when the task requires order."""
    results, failed, timed_out = sqlite_test_utils.execute_queries(predicted_sql, database, connection)
    expected, expected_failed, expected_timed_out = sqlite_test_utils.execute_queries(
        reference_sql, database, connection
    )
    if expected_failed or expected_timed_out or expected is None:
        raise EvaluationUnavailable(REFERENCE_UNAVAILABLE)
    if timed_out:
        raise EvaluationUnavailable(COMPARISON_TIMEOUT)
    if failed or results is None:
        return 0
    candidate_rows = sqlite_test_utils.preprocess_results(results)
    reference_rows = sqlite_test_utils.preprocess_results(expected)
    if conditions and conditions.get("order"):
        return int(candidate_rows == reference_rows)
    return int(Counter(candidate_rows) == Counter(reference_rows))


def preprocess_database(statements, database, logger, connection) -> None:
    """Require successful task setup before executing either SQL submission."""
    if statements:
        _, failed, timed_out = sqlite_test_utils.execute_queries(statements, database, connection, logger)
        if failed or timed_out:
            raise EvaluationUnavailable(REFERENCE_UNAVAILABLE)


def evaluate_on_fresh_database(data, template: Path, directory: Path, mode: str) -> bool:
    """Stage the task template and run one verifier phase."""
    directory.mkdir()
    database = directory / f"{data['db_id']}.sqlite"
    shutil.copy2(template, directory / template.name)
    shutil.copy2(template, database)
    os.environ[DATABASE_PATH_VARIABLE] = str(database)
    verdict = single_instance_eval_sqlite.evaluate_instance(data, SimpleNamespace(mode=mode), NullLogger())
    errors = str(verdict.get("error_message", "")).lower()
    if verdict.get("evaluation_phase_timeout_error") or any(marker in errors for marker in DATABASE_FAILURES):
        raise EvaluationUnavailable("SQLite grading infrastructure failed")
    return verdict["status"] == "success"


def grade_submission(data, template: Path) -> bool:
    """Evaluate the reference and submission from separate copies of the task template."""
    prior = os.environ.get(DATABASE_PATH_VARIABLE)
    try:
        with TemporaryDirectory(prefix="birdcritic-sqlite-") as workspace:
            root = Path(workspace)
            if not evaluate_on_fresh_database(data, template, root / "gold", "gold"):
                raise EvaluationUnavailable("The SQLite reference did not pass its own tests")
            return evaluate_on_fresh_database(data, template, root / "pred", "pred")
    finally:
        if prior is None:
            os.environ.pop(DATABASE_PATH_VARIABLE, None)
        else:
            os.environ[DATABASE_PATH_VARIABLE] = prior


def main(metadata: Path = Path("/tests/meta.json")) -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.unlink(missing_ok=True)
    if not SOLUTION_PATH.is_file() or not (solution := SOLUTION_PATH.read_text(encoding="utf-8").strip()):
        REWARD_PATH.write_text("0.0\n", encoding="utf-8")
        return
    meta = json.loads(metadata.read_text(encoding="utf-8"))
    db_id = str(meta["db_id"])
    template = DATABASE_ROOT / f"{db_id}_template.sqlite"
    data = {
        **meta,
        "instance_id": str(meta["instance_id"]),
        "selected_database": db_id,
        "pred_sqls": solution,
    }
    # The pinned evaluator resolves its setup and comparison functions from module state.
    evaluator = single_instance_eval_sqlite
    original = evaluator.ex_base, evaluator.run_preprocessing, evaluator.TEST_CASE_DEFAULT
    try:
        evaluator.ex_base = compare_query_results
        evaluator.run_preprocessing = preprocess_database
        evaluator.TEST_CASE_DEFAULT = DEFAULT_RESULT_TEST
        passed = grade_submission(data, template)
    finally:
        evaluator.ex_base, evaluator.run_preprocessing, evaluator.TEST_CASE_DEFAULT = original
    REWARD_PATH.write_text("1.0\n" if passed else "0.0\n", encoding="utf-8")


if __name__ == "__main__":
    main()
