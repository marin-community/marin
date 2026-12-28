# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade one PostgreSQL repair answer with the pinned BIRD-Critic PostgreSQL evaluator."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "/tests")

import postgresql_test_utils
import postgresql_utils
import single_instance_eval_postgresql
from logger import NullLogger
from single_instance_eval_postgresql import evaluate_instance
from six_gym_pg_transactions import rollback_only_transactions

REWARD_PATH = Path("/logs/verifier/reward.txt")
SOLUTION_PATH = Path("/workspace/solution.sql")
TESTS_ROOT = Path("/tests")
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


def main() -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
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
    # The evaluation's setup DDL and solution stay inside one rolled-back transaction, so a second
    # grading run on the same server starts from the template instead of an already-created relation.
    with rollback_only_transactions(postgresql_utils, *QUERY_MODULES):
        result = evaluate_instance(data, SimpleNamespace(mode="pred"), NullLogger())
    passed = result.get("status") == "success"
    REWARD_PATH.write_text("1.0\n" if passed else "0.0\n", encoding="utf-8")


if __name__ == "__main__":
    main()
