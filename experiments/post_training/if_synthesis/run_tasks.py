# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Answer a task packet on the open-weight relays and write kept rows, drops and a summary.

    GLM_BULK_TOKEN=... uv run python -m experiments.post_training.if_synthesis.run_tasks \\
        --tasks PACKET/tasks.jsonl --endpoints-file ENDPOINTS.json --out OUT_DIR --workers 8 --slots 2

``ENDPOINTS.json`` is a JSON list of relay base URLs. The URLs and the token are secrets: they are read
from the file and the environment and never printed or written to outputs. Output files:
``rows.jsonl`` (kept rows), ``drops.jsonl`` and ``summary.json``. A finished task id is skipped on rerun.
"""

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.post_training.if_synthesis.compose import Task, UserTurn
from experiments.post_training.if_synthesis.constraints import Constraint
from experiments.post_training.if_synthesis.generate import generate, summarize
from experiments.post_training.if_synthesis.relay import Relay


def load_task(row: dict) -> Task:
    turns = [
        UserTurn(t["text"], [Constraint(c["family"], c["kwargs"], c["text"]) for c in t["constraints"]], t["update"])
        for t in row["turns"]
    ]
    return Task(row["id"], row["base_prompts"], turns)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--endpoints-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()

    relay = Relay(json.loads(args.endpoints_file.read_text()), os.environ.get("GLM_BULK_TOKEN", "").strip(), args.slots)
    args.out.mkdir(parents=True, exist_ok=True)
    rows_path, drops_path = args.out / "rows.jsonl", args.out / "drops.jsonl"
    done = set()
    for path in (rows_path, drops_path):
        if path.exists():
            done |= {json.loads(line)["id"] for line in path.open()}
    tasks = [load_task(json.loads(line)) for line in args.tasks.open()]
    todo = [t for t in tasks if t.id not in done]
    lock = threading.Lock()

    def work(task: Task) -> None:
        rec = generate(task, relay, k=args.k)
        with lock, (drops_path if "drop" in rec else rows_path).open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, todo))

    records = [json.loads(line) for path in (rows_path, drops_path) if path.exists() for line in path.open()]
    summary = summarize(records)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("tasks", "kept", "calls")}))


if __name__ == "__main__":
    main()
