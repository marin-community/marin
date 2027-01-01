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
DATABASE_FAILURES = (
    "unable to open database file",
    "disk i/o error",
    "database or disk is full",
    "database disk image is malformed",
    "file is not a database",
    "failed to get database connection",
    "unexpected error:",
    "missing required fields:",
)


class ReferenceExecutionError(RuntimeError):
    """The SQLite reference could not produce a valid verdict."""


def compare_query_results(predicted_sql, reference_sql, database, connection, conditions=None):
    """Compare normalized SQLite rows in order when the task requires order."""
    results, failed, timed_out = sqlite_test_utils.execute_queries(predicted_sql, database, connection)
    expected, expected_failed, expected_timed_out = sqlite_test_utils.execute_queries(
        reference_sql, database, connection
    )
    if expected_failed or expected_timed_out or expected is None:
        raise ReferenceExecutionError("SQLite reference execution is unavailable")
    if failed or timed_out or results is None:
        return 0
    candidate_rows = sqlite_test_utils.preprocess_results(results)
    reference_rows = sqlite_test_utils.preprocess_results(expected)
    if conditions and conditions.get("order"):
        return int(candidate_rows == reference_rows)
    return int(Counter(candidate_rows) == Counter(reference_rows))


def grade_submission(data, template: Path) -> bool:
    """Evaluate the reference and submission from separate copies of the task template."""
    # The pinned evaluator binds this comparator directly in its authored test scope.
    original = single_instance_eval_sqlite.ex_base
    unavailable = False

    def compare(*args, **kwargs):
        nonlocal unavailable
        try:
            return compare_query_results(*args, **kwargs)
        except ReferenceExecutionError:
            unavailable = True
            raise

    def evaluate(mode, workspace):
        directory = Path(workspace, mode)
        directory.mkdir()
        database = directory / f"{data['db_id']}.sqlite"
        shutil.copy2(template, directory / template.name)
        shutil.copy2(template, database)
        os.environ["EPHEMERAL_DB_PATH"] = str(database)
        verdict = single_instance_eval_sqlite.evaluate_instance(data, SimpleNamespace(mode=mode), NullLogger())
        errors = str(verdict.get("error_message", "")).lower()
        if (
            unavailable
            or verdict.get("evaluation_phase_timeout_error")
            or any(marker in errors for marker in DATABASE_FAILURES)
        ):
            raise ReferenceExecutionError("SQLite grading infrastructure failed")
        return verdict["status"] == "success"

    prior = os.environ.get("EPHEMERAL_DB_PATH")
    single_instance_eval_sqlite.ex_base = compare
    try:
        with TemporaryDirectory(prefix="birdcritic-sqlite-") as workspace:
            if not evaluate("gold", workspace):
                raise ReferenceExecutionError("The SQLite reference did not pass its own tests")
            return evaluate("pred", workspace)
    finally:
        single_instance_eval_sqlite.ex_base = original
        if prior is None:
            os.environ.pop("EPHEMERAL_DB_PATH", None)
        else:
            os.environ["EPHEMERAL_DB_PATH"] = prior


def main() -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.unlink(missing_ok=True)
    if not SOLUTION_PATH.is_file() or not (solution := SOLUTION_PATH.read_text(encoding="utf-8").strip()):
        REWARD_PATH.write_text("0.0\n", encoding="utf-8")
        return
    meta = json.loads(Path("/tests/meta.json").read_text(encoding="utf-8"))
    db_id = str(meta["db_id"])
    template = DATABASE_ROOT / f"{db_id}_template.sqlite"
    data = {
        **meta,
        "instance_id": str(meta["instance_id"]),
        "selected_database": db_id,
        "pred_sqls": solution,
    }
    passed = grade_submission(data, template)
    REWARD_PATH.write_text("1.0\n" if passed else "0.0\n", encoding="utf-8")


if __name__ == "__main__":
    main()
