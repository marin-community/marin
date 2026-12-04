# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a packet of constrained tasks from OASST2 prompts (CPU only, no model calls).

    uv run python -m experiments.post_training.if_synthesis.build_tasks --ext EXT_DIR --out OUT_DIR --n 300 \
        --seed SEED --id-prefix PREFIX --exclude-tasks EARLIER/tasks.jsonl

``EXT_DIR`` holds the downloaded IFBench test parquet, IFEval jsonl, MultiChallenge parquet and the
OASST2 prompts file. Every user turn is checked against the eval n-gram index; a task with a hit is
rebuilt from other prompts. Base prompts used by earlier packets (``--exclude-tasks``) are never reused, and
``TOPIC_FILTERS`` topics are left out; the stats report how many pool prompts each topic removed.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from experiments.post_training.if_synthesis.compose import load_oasst_prompts, make_task
from experiments.post_training.if_synthesis.decon import build_eval_index

SEED = "if694-pilot-20261204"
MULTI_TURN_SHARE = 0.35


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", default=SEED)
    ap.add_argument("--id-prefix", default="if694")
    ap.add_argument("--exclude-tasks", type=Path, action="append", default=[])
    args = ap.parse_args()

    index = build_eval_index(args.ext)
    exclude = frozenset(
        p for path in args.exclude_tasks for line in path.open() for p in json.loads(line)["base_prompts"]
    )
    removed: Counter = Counter()
    prompts = load_oasst_prompts(
        args.ext / "oasst2/2023-11-05_oasst2_prompts.messages.jsonl.gz",
        eval_index=index,
        exclude=exclude,
        removed=removed,
    )
    rng = random.Random(args.seed)
    rng.shuffle(prompts)
    args.out.mkdir(parents=True, exist_ok=True)

    tasks, used, decon_rejects = [], 0, 0
    while len(tasks) < args.n:
        multi = rng.random() < MULTI_TURN_SHARE
        pair = prompts[used : used + 2]
        used += 2
        task = make_task(f"{args.id_prefix}-{len(tasks):05d}", pair, rng, multi_turn=multi)
        if any(index.hits(t.text) for t in task.turns):
            decon_rejects += 1
            continue
        tasks.append(task)

    with (args.out / "tasks.jsonl").open("w") as f:
        for t in tasks:
            f.write(json.dumps(t.to_json(), ensure_ascii=False) + "\n")
    fam = Counter(c.family for t in tasks for turn in t.turns for c in turn.constraints)
    stats = {
        "seed": args.seed,
        "tasks": len(tasks),
        "multi_turn": sum(len(t.turns) > 1 for t in tasks),
        "updates": dict(Counter(t.turns[-1].update for t in tasks if len(t.turns) > 1)),
        "constraints_per_turn": dict(sorted(Counter(len(turn.constraints) for t in tasks for turn in t.turns).items())),
        "families": dict(fam.most_common()),
        "oasst_prompts_available": len(prompts),
        "excluded_earlier_prompts": len(exclude),
        "topic_removed": dict(removed.most_common()),
        "topic_removed_share": round(sum(removed.values()) / (sum(removed.values()) + len(prompts)), 4),
        "prompts_used": used,
        "decon_rejects": decon_rejects,
        "eval_index_sources": index.sources,
        "tasks_sha256": hashlib.sha256((args.out / "tasks.jsonl").read_bytes()).hexdigest(),
    }
    (args.out / "tasks_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
