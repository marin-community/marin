# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade one SQLite repair answer with the pinned BIRD-Critic SQLite evaluator.

The evaluator's phase order (setup SQL, the problem-demonstration run of the buggy SQL, the task's own
test cases, clean up SQL) is used as pinned. What is replaced is where the prediction runs: the pinned
evaluator executes it on the database the task's test cases then read and compares it with the
reference solution on that same mutable connection, so a reference solution that creates schema or data
fails on its second run and every answer to that task scores 0. The replacements run each script on its
own fresh copy of the template database, re-apply the setup SQL to that copy, and split scripts by
:func:`sqlite3.complete_statement`.
"""

import json
import os
import shutil
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "/opt/birdcritic")
sys.path.insert(0, "/tests")

import single_instance_eval_sqlite
import sqlite_test_utils
from logger import NullLogger
from single_instance_eval_sqlite import evaluate_instance
from six_gym_sqlite_eval import fresh_setup_copy, grade_side, rows_match, statements_of
from sqlite_test_utils import preprocess_results

REWARD_PATH = Path("/logs/verifier/reward.txt")
SOLUTION_PATH = Path("/workspace/solution.sql")
META_PATH = Path("/tests/meta.json")
DATABASE_ROOT = Path("/opt/databases")
GRADE_ROOT = Path("/tmp/birdcritic-grade")


def isolated_ex_base(template: Path, setup: Sequence[str]):
    """Build the ``ex_base`` the evaluator's test cases call, graded on isolated database copies."""

    def ex_base(pred_sqls, sol_sqls, _db_path, _conn, conditions=None):
        ordered = bool((conditions or {}).get("order", False))
        predicted = grade_side(template, GRADE_ROOT / "prediction" / template.name, setup, statements_of(pred_sqls))
        ground = grade_side(template, GRADE_ROOT / "reference" / template.name, setup, statements_of(sol_sqls))
        return 1 if rows_match(predicted, ground, ordered=ordered, normalize=preprocess_results) else 0

    return ex_base


def isolated_evaluation_phase(template: Path, setup: Sequence[str]):
    """Build the evaluator's evaluation phase, running the prediction on its own fresh copy.

    The corpus's test cases grade a prediction in two ways: they inspect the database the prediction
    produced, or they execute the prediction themselves. The pinned phase executes the prediction on
    the one database both kinds of test case read, so the second kind fails on a duplicate table,
    column, or trigger. The replacement executes the prediction on its own fresh copy and grades the
    test cases against that copy first and, when they fail, against a fresh copy the prediction never
    touched.
    """

    # The pinned evaluator's phase signature; ``_db_path``, ``_conn``, and ``_efficiency`` belong to
    # the database it mutates, which this phase does not read.
    def run_evaluation_phase(pred_sqls, sol_sqls, _db_path, test_cases, logger, _conn, _efficiency, kwargs):
        scratch = fresh_setup_copy(template, GRADE_ROOT / "phase" / template.name, setup)
        result, execution_error, timeout_error, error_message = single_instance_eval_sqlite.execute_queries(
            pred_sqls, str(scratch), None, logger, section_title="LLM Generated SQL", return_error=True
        )
        assertion_error = False
        passed_count = 0
        failed_tests: list[str] = []

        def attempt(database: Path) -> tuple[int, list[str], str]:
            """Passed count, failed test names, and errors, as ``execute_test_cases`` returns them."""
            connection = sqlite3.connect(database)
            try:
                return single_instance_eval_sqlite.execute_test_cases(
                    test_cases, result, logger, connection, pred_sqls, sol_sqls, str(database), kwargs
                )
            finally:
                connection.close()

        if not execution_error and not timeout_error and test_cases:
            passed_count, failed_tests, test_errors = attempt(scratch)
            if failed_tests:
                pristine = fresh_setup_copy(template, GRADE_ROOT / "pristine" / template.name, setup)
                passed_count, failed_tests, test_errors = attempt(pristine)
            if test_errors:
                error_message += f"\nTest case errors: {test_errors}\n"
            assertion_error = bool(failed_tests)
        # The pinned phase returns this same six-field tuple.
        return execution_error, timeout_error, assertion_error, passed_count, failed_tests, error_message

    return run_evaluation_phase


def main() -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not SOLUTION_PATH.is_file():
        REWARD_PATH.write_text("0.0\n", encoding="utf-8")
        return
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    db_id = str(meta["db_id"])
    database_dir = GRADE_ROOT / db_id
    database_dir.mkdir(parents=True, exist_ok=True)
    template = database_dir / f"{db_id}_template.sqlite"
    shutil.copy2(DATABASE_ROOT / template.name, template)
    db_path = database_dir / f"{db_id}.sqlite"
    # The evaluator reads EPHEMERAL_DB_PATH only when that file exists, so seed it from the template.
    shutil.copy2(template, db_path)
    os.environ["EPHEMERAL_DB_PATH"] = str(db_path)
    setup = meta.get("preprocess_sql") or ()
    comparison = isolated_ex_base(template, setup)
    # Test cases and the evaluation phase resolve ``ex_base`` and ``run_evaluation_phase`` from
    # these modules when they run.
    single_instance_eval_sqlite.ex_base = comparison
    sqlite_test_utils.ex_base = comparison
    single_instance_eval_sqlite.run_evaluation_phase = isolated_evaluation_phase(template, setup)
    data = {
        **meta,
        "instance_id": str(meta["instance_id"]),
        "selected_database": db_id,
        "pred_sqls": SOLUTION_PATH.read_text(encoding="utf-8"),
    }
    result = evaluate_instance(data, SimpleNamespace(mode="pred"), NullLogger())
    passed = result.get("status") == "success"
    REWARD_PATH.write_text("1.0\n" if passed else "0.0\n", encoding="utf-8")


if __name__ == "__main__":
    main()
