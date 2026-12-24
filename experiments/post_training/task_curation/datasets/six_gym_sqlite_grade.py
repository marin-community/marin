# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade one SQLite repair answer with the pinned BIRD-Critic SQLite evaluator."""

import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "/opt/birdcritic")

from logger import NullLogger
from single_instance_eval_sqlite import evaluate_instance

REWARD_PATH = Path("/logs/verifier/reward.txt")
SOLUTION_PATH = Path("/workspace/solution.sql")
DATABASE_ROOT = Path("/opt/databases")
GRADE_ROOT = Path("/tmp/birdcritic-grade")


def main() -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not SOLUTION_PATH.is_file():
        REWARD_PATH.write_text("0.0\n", encoding="utf-8")
        return
    meta = json.loads(Path("/tests/meta.json").read_text(encoding="utf-8"))
    db_id = str(meta["db_id"])
    database_dir = GRADE_ROOT / db_id
    database_dir.mkdir(parents=True, exist_ok=True)
    template = DATABASE_ROOT / f"{db_id}_template.sqlite"
    shutil.copy2(template, database_dir / f"{db_id}_template.sqlite")
    db_path = database_dir / f"{db_id}.sqlite"
    # The evaluator reads EPHEMERAL_DB_PATH only when that file exists, so seed it from the template.
    shutil.copy2(template, db_path)
    os.environ["EPHEMERAL_DB_PATH"] = str(db_path)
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
