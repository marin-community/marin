# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade one PostgreSQL repair answer with the pinned BIRD-Critic PostgreSQL evaluator."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "/tests")

from logger import NullLogger
from single_instance_eval_postgresql import evaluate_instance

REWARD_PATH = Path("/logs/verifier/reward.txt")
SOLUTION_PATH = Path("/workspace/solution.sql")


def main() -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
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
    result = evaluate_instance(data, SimpleNamespace(mode="pred"), NullLogger())
    passed = result.get("status") == "success"
    REWARD_PATH.write_text("1.0\n" if passed else "0.0\n", encoding="utf-8")


if __name__ == "__main__":
    main()
