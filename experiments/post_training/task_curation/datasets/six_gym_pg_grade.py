# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade one PostgreSQL repair answer with the pinned BIRD-Critic PostgreSQL evaluator."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "/tests")

import postgresql_test_utils
import postgresql_utils
import single_instance_eval_postgresql
from logger import NullLogger
from single_instance_eval_postgresql import INFRASTRUCTURE_STATUS, evaluate_instance
from six_gym_pg_transactions import rollback_only_transactions

REWARD_PATH = Path("/logs/verifier/reward.txt")
SOLUTION_PATH = Path("/workspace/solution.sql")
TESTS_ROOT = Path("/tests")
RESTORE_TIMEOUT = 300.0
QUERY_MODULES = (postgresql_test_utils, single_instance_eval_postgresql)


def _seal_verifier_files() -> None:
    """Deny the database server's OS user the staged oracle and hidden test cases.

    Submitted SQL runs as a restricted role, and this keeps a future privilege change from turning
    the staged files into readable evidence: the postgres user is not root and so sees only these modes.
    """
    if os.geteuid() != 0:
        return
    for path in (TESTS_ROOT, *TESTS_ROOT.rglob("*")):
        path.chmod(0o700 if path.is_dir() else 0o600)


def _restore_template_database(db_name: str) -> None:
    """Recreate the task database from its template so this run starts from the declared dumps.

    A grading machine can carry the database an earlier attempt or the agent left behind, and setup SQL
    that creates a relation would then fail with ``relation ... already exists``. The run starts from
    the template instead, and the evaluator restores it again when it finishes.
    """
    config = postgresql_utils.DEFAULT_DB_CONFIG
    environment = {**os.environ, "PGPASSWORD": str(config["password"])}
    connection = ("-h", str(config["host"]), "-p", str(config["port"]), "-U", str(config["user"]))
    template = f"{db_name}_template"
    statements = (
        [
            "psql",
            *connection,
            "-d",
            "postgres",
            "-c",
            f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            f"WHERE datname = '{db_name}' AND pid <> pg_backend_pid()",
        ],
        ["dropdb", "--if-exists", *connection, db_name],
        ["createdb", *connection, db_name, "--template", template],
    )
    for argv in statements:
        result = subprocess.run(
            argv, check=False, env=environment, timeout=RESTORE_TIMEOUT, capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(f"{argv[0]} failed for {db_name}: {(result.stderr or result.stdout).strip()[:500]}")


def main() -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.unlink(missing_ok=True)
    _seal_verifier_files()
    if not SOLUTION_PATH.is_file():
        REWARD_PATH.write_text("0.0\n", encoding="utf-8")
        return
    meta = json.loads(Path("/tests/meta.json").read_text(encoding="utf-8"))
    solution = SOLUTION_PATH.read_text(encoding="utf-8")
    data = {
        **meta,
        "instance_id": str(meta["instance_id"]),
        "pred_sqls": [solution],
    }
    _restore_template_database(str(meta["db_id"]))
    # The evaluation's setup DDL and solution stay inside one rolled-back transaction, so a second
    # grading run on the same server starts from the template instead of an already-created relation.
    with rollback_only_transactions(postgresql_utils, *QUERY_MODULES):
        result = evaluate_instance(data, SimpleNamespace(mode="pred"), NullLogger())
    if result["status"] == INFRASTRUCTURE_STATUS or result.get("evaluation_phase_timeout_error"):
        raise RuntimeError("PostgreSQL grading did not produce a valid verdict")
    passed = result.get("status") == "success"
    REWARD_PATH.write_text("1.0\n" if passed else "0.0\n", encoding="utf-8")


if __name__ == "__main__":
    main()
