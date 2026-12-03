"""Summarize next-action probe CSVs: per model × method × H, exact match, any-of-n, F1 and tool-call rate, with 95%
bootstrap CIs over episodes (items are clustered within episodes, so episodes are the resampling unit).

Usage: python -m scratch_nap.summary [--items subset.json] <csv> [<csv> ...]
"""

import argparse
import json

import numpy as np
import pandas as pd

RESAMPLES = 2000


def load(paths: list[str]) -> pd.DataFrame:
    t = pd.concat([pd.read_csv(p, dtype={"passed": str}) for p in paths]).dropna(subset=["passed"])
    t["exact"] = t["passed"].str.strip().map(lambda b: b.count("1") / len(b))
    t["any"] = t["passed"].str.contains("1").astype(float)
    t["hint"] = t["hint"].astype(float).round(2)
    return t.drop_duplicates(["model", "method", "hint", "item_id"], keep="last")


def ci(frame: pd.DataFrame, column: str, rng: np.random.Generator) -> tuple[float, float, float]:
    per_episode = frame.groupby("episode")[column].agg(["sum", "count"])
    sums, counts = per_episode["sum"].to_numpy(), per_episode["count"].to_numpy()
    picks = rng.integers(0, len(sums), size=(RESAMPLES, len(sums)))
    boots = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return frame[column].mean(), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def rates(frame: pd.DataFrame, rng: np.random.Generator) -> dict[str, str]:
    if "parsed" not in frame or frame["parsed"].isna().any():
        return {}
    out = {}
    parsed = frame["parsed"].sum()
    out["f1_parsed"] = f"{frame['f1'].sum() / parsed:.3f}" if parsed else "-"
    for column, name in (("name_ok", "tool_name"), ("parsed", "parseable")):
        m, lo, hi = ci(frame, column, rng)
        out[name] = f"{m:.3f} [{lo:.3f},{hi:.3f}]"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", help="subset.json from scratch_nap.subset; keep only its items")
    ap.add_argument("csvs", nargs="+")
    args = ap.parse_args()
    t = load(args.csvs)
    if args.items:
        t = t[t["item_id"].isin(set(json.load(open(args.items))["keep"]))]
    rng = np.random.default_rng(0)
    rows = []
    for (model, method, hint), frame in t.groupby(["model", "method", "hint"]):
        e, elo, ehi = ci(frame, "exact", rng)
        f, flo, fhi = ci(frame, "f1", rng)
        rows.append({"model": model, "method": method, "H": hint, "items": len(frame), "exact": f"{e:.3f} [{elo:.3f},{ehi:.3f}]",
                     "any_of_n": f"{frame['any'].mean():.3f}", "f1": f"{f:.3f} [{flo:.3f},{fhi:.3f}]",
                     "tool_ok": f"{frame['tool_ok'].mean():.3f}", **rates(frame, rng), "cap_hit": f"{frame['truncated'].sum() / (8 * len(frame)):.3f}"})
    out = pd.DataFrame(rows).sort_values(["model", "method", "H"])
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 200):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
