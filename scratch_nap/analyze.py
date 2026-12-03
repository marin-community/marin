"""Breakdowns for the next-action probe: exact match by target length and by trajectory position, and the targets
the model gets exactly right at H=0 (scratch).

Usage: python -m scratch_nap.analyze <items.jsonl> <csv> [<csv> ...]
"""

import json
import sys

import pandas as pd


def main() -> None:
    items = pd.DataFrame([json.loads(line) for line in open(sys.argv[1])])
    items["chars"] = items["target"].str.len()
    items["length"] = pd.qcut(items["chars"], 3, labels=["short", "medium", "long"])
    t = pd.concat([pd.read_csv(p, dtype={"passed": str}) for p in sys.argv[2:]])
    t["exact"] = t["passed"].map(lambda b: b.count("1") / len(b))
    t = t.merge(items[["item_id", "length", "chars", "target"]], on="item_id")
    t["hint"] = t["hint"].round(2)
    print("target chars by tertile:", items.groupby("length", observed=True)["chars"].agg(["min", "median", "max"]).to_dict())
    for model, frame in t.groupby("model"):
        print(f"\n== {model}: exact match by target length (rows) and method/H (columns)")
        pivot = frame.pivot_table(index="length", columns=["method", "hint"], values="exact", observed=True)
        print(pivot.round(3).to_string())
        print(f"-- {model}: F1 by target length")
        print(frame.pivot_table(index="length", columns=["method", "hint"], values="f1", observed=True).round(3).to_string())
        print(f"-- {model}: exact by trajectory position bin (none / masking 0.75 / truncation 1.0)")
        sub = frame[((frame.method == "none")) | ((frame.method == "masking") & (frame.hint == 0.75)) | ((frame.method == "truncation") & (frame.hint == 1.0))]
        print(sub.pivot_table(index="position", columns=["method", "hint"], values="exact").round(3).to_string())
        hits = frame[(frame.method == "none") & (frame.exact > 0)].sort_values("exact", ascending=False)
        print(f"-- {model}: H=0 exact hits ({len(hits)} items)")
        for _, row in hits.head(8).iterrows():
            print(f"   {row['exact']:.3f}  {row['target'][:110]!r}")


if __name__ == "__main__":
    main()
