"""Final consolidated tables for REPORT.md + the non-anchored periodicity variant (E4b)."""

import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent / "pkg"))
from rolloutengine.repetition import detect_tail_loop  # noqa: E402

DATA = Path(__file__).parent / "data"
PER_TURN_CAP = 24_576
MAX_TURNS = 128
CURRENT = dict(max_period_tokens=64, tail_tokens=256, minimum_occurrences=4)
WIDENED = dict(max_period_tokens=512, tail_tokens=4096, minimum_occurrences=4)
SOURCE_SHORT = {
    "POLARIS-Project/Polaris-Dataset-53K": "POLARIS",
    "nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1": "Terminal-Pivot",
    "nvidia/Nemotron-RL-Ultra-Training-Blends": "Ultra-Blends",
    "pafitis/HARDMath_processed_training": "HARDMath",
}
INFRA_EXCEPTIONS = {"TaskMachineError", "VerifierRuntimeError"}


def outcome_class(row):
    if row["error_treatment"] == "mask" or (row["exception_type"] or "") in INFRA_EXCEPTIONS:
        return "infra"
    if (row["score"] or 0.0) > 0:
        return "pass"
    return "fail"


def non_anchored_periodic(ids, tail=4096, max_period=512, min_occ=4):
    """A >=min_occ periodic run inside the tail window, not required to end at the last token."""
    arr = np.asarray(ids[-tail:], dtype=np.int64)
    n = len(arr)
    if n < min_occ:
        return False
    for period in range(1, max_period + 1):
        if period * min_occ > n:
            break
        equal = arr[:-period] == arr[period:]
        # find runs of True with length >= period*(min_occ-1)
        needed = period * (min_occ - 1)
        if needed > len(equal):
            continue
        # run-length encode
        padded = np.concatenate(([False], equal, [False]))
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        if len(starts) and (ends - starts).max() >= needed:
            return True
    return False


def ngram_ratio(ids, n=8):
    if len(ids) < 64:
        return None
    total = len(ids) - n + 1
    grams = {tuple(ids[i : i + n]) for i in range(total)}
    return len(grams) / total


def main():
    rows = []
    for path in sorted(glob.glob(str(DATA / "*.parquet"))):
        rows.extend(pq.read_table(path).to_pylist())

    recs = []
    for row in rows:
        cls = outcome_class(row)
        source = SOURCE_SHORT[row["data_source"]]
        ids = list(row["response_token_ids"])
        mask = [1] * len(ids)
        recs.append(
            {
                "source": source,
                "cls": cls,
                "stop": row["stop_reason"],
                "cur": detect_tail_loop(ids, mask, **CURRENT) is not None,
                "wid": detect_tail_loop(ids, mask, **WIDENED) is not None,
                "wid_na": non_anchored_periodic(ids),
                "ng": (ngram_ratio(ids) or 1.0) < 0.5,
                "timeout": row["stop_reason"] == "total_turn_timeout",
                "long": len(ids) >= PER_TURN_CAP,
                "turns": len([m for m in json.loads(row["messages_json"]) if m["role"] == "assistant"]),
            }
        )

    groups = Counter((r["source"], r["cls"]) for r in recs)
    order = ["POLARIS", "Terminal-Pivot", "Ultra-Blends", "HARDMath"]

    def agg(sub, key):
        n = len(sub)
        if not n:
            return "—"
        return f"{sum(1 for r in sub if r[key])} ({sum(1 for r in sub if r[key]) / n:.1%})"

    print("| source | outcome | n | current final | widened final | widened non-anchored | 8-gram<0.5 | timeout | ≥24,576 tok | turn-cap |")
    print("|---|---|---:|---|---|---|---|---|---|---|")
    for src in order + ["ALL"]:
        for cls in ["pass", "fail", "infra"]:
            sub = [r for r in recs if r["source"] == src and r["cls"] == cls] if src != "ALL" else [r for r in recs if r["cls"] == cls]
            if not sub:
                continue
            print(
                f"| {src} | {cls} | {len(sub)} | {agg(sub,'cur')} | {agg(sub,'wid')} | {agg(sub,'wid_na')} | "
                f"{agg(sub,'ng')} | {agg(sub,'timeout')} | {agg(sub,'long')} | {agg(sub,'turncap' if False else 'long') if False else sum(1 for r in sub if r['turns'] >= MAX_TURNS)} |"
            )

    # family unions
    fails = [r for r in recs if r["cls"] == "fail"]
    passes = [r for r in recs if r["cls"] == "pass"]
    print("\n=== unions (fail hits / pass FP) ===")
    fams = {
        "widened anchored": lambda r: r["wid"],
        "widened non-anchored (E4b)": lambda r: r["wid_na"],
        "E4b | ngram<0.5": lambda r: r["wid_na"] or r["ng"],
        "timeout -1": lambda r: r["timeout"],
        "timeout | E4b | ngram": lambda r: r["timeout"] or r["wid_na"] or r["ng"],
    }
    for name, pred in fams.items():
        print(
            f"  {name:<28} fails {sum(1 for r in fails if pred(r))}/{len(fails)} ({sum(1 for r in fails if pred(r))/len(fails):.1%})"
            f" | pass FP {sum(1 for r in passes if pred(r))}/{len(passes)} ({sum(1 for r in passes if pred(r))/len(passes):.2%})"
        )
        print("     fail hits by source:", dict(Counter(r["source"] for r in fails if pred(r))))
        if sum(1 for r in passes if pred(r)):
            print("     pass FPs by source:", dict(Counter(r["source"] for r in passes if pred(r))))


if __name__ == "__main__":
    main()
