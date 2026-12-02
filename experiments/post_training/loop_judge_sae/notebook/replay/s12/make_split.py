"""§12 stage 1: DEV/TEST split of the 595 §11 rows (DESIGN §12.1).

Task-group level ((data_source, uid)) so a task's occurrences never straddle
the split; stratified by the group's plurality stratum; seeded 20261130.
Writes s12/split.jsonl (row-level: dump, uid, stratum, split) and prints the
achieved per-stratum counts.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import random

HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parent / "s11" / "sample.jsonl"
OUT = HERE / "split.jsonl"
SEED = 20261130


def main():
    rows = [json.loads(l) for l in SAMPLE.read_text().splitlines()]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["data_source"], str(r["uid"]))].append(r)

    # Group plurality stratum.
    group_stratum = {}
    for key, grows in groups.items():
        counts = Counter(g["stratum"] for g in grows)
        group_stratum[key] = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    by_stratum = defaultdict(list)
    for key in groups:
        by_stratum[group_stratum[key]].append(key)

    rng = random.Random(SEED)
    assignment = {}
    for stratum in sorted(by_stratum):
        keys = sorted(by_stratum[stratum])
        rng.shuffle(keys)
        target_dev_rows = 0.6 * sum(len(groups[k]) for k in keys)
        dev_rows = 0
        for key in keys:
            if dev_rows + len(groups[key]) <= target_dev_rows + len(groups[key]) * 0.5:
                # greedy: take group if it doesn't overshoot the 60% target badly
                side = "DEV" if dev_rows < target_dev_rows else "TEST"
            else:
                side = "TEST"
            if side == "DEV":
                dev_rows += len(groups[key])
            assignment[key] = side

    out_rows = []
    for r in rows:
        key = (r["data_source"], str(r["uid"]))
        out_rows.append({
            "dump": r["dump"], "uid": r["uid"], "stratum": r["stratum"],
            "cls": r["cls"], "task_group": f"{r['data_source']}|{r['uid']}",
            "split": assignment[key],
        })
    OUT.write_text("\n".join(json.dumps(r) for r in out_rows))

    dev = Counter(r["split"] for r in out_rows)
    per = defaultdict(Counter)
    for r in out_rows:
        per[r["stratum"]][r["split"]] += 1
    print(f"groups: {len(groups)} | rows: DEV={dev['DEV']} TEST={dev['TEST']}")
    for s in sorted(per):
        print(f"  {s}: DEV={per[s]['DEV']} TEST={per[s]['TEST']}")
    # integrity: no task straddles
    straddle = defaultdict(set)
    for r in out_rows:
        straddle[r["task_group"]].add(r["split"])
    print("task groups straddling the split:", sum(1 for v in straddle.values() if len(v) > 1))


if __name__ == "__main__":
    main()
