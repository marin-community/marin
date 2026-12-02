"""Follow-up measurements: cross-turn repetition, final-turn n-gram, FP/hit inspection."""

import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "pkg"))

from rolloutengine.repetition import parse_commands, action_identity  # noqa: E402

import pyarrow.parquet as pq  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

DATA = Path(__file__).parent / "data"
TOK_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
EOT = 128009
NGRAM = 8
NGRAM_MIN = 64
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


def main():
    tokenizer = AutoTokenizer.from_pretrained(
        "marin-community/marin-tokenizer-tools", revision=TOK_REVISION, clean_up_tokenization_spaces=False
    )
    rows = []
    for path in sorted(glob.glob(str(DATA / "*.parquet"))):
        rows.extend(pq.read_table(path).to_pylist())

    cross = []
    for row in rows:
        cls = outcome_class(row)
        source = SOURCE_SHORT[row["data_source"]]
        if source != "Terminal-Pivot":
            continue
        messages = json.loads(row["messages_json"])
        assistants = [m for m in messages if m["role"] == "assistant"]
        ids = [action_identity(m) for m in assistants]
        counts = Counter(ids)
        repeats = sum(c - 1 for c in counts.values() if c > 1)
        max_mult = max(counts.values()) if counts else 0
        # command-level: keystrokes only, ignoring analysis/plan churn
        keystrokes = []
        for m in assistants:
            batch = parse_commands(m.get("content"))
            keystrokes.append(tuple(batch.keystrokes) if batch is not None else None)
        kcounts = Counter(k for k in keystrokes if k is not None and k)
        kmax = max(kcounts.values()) if kcounts else 0
        krepeats = sum(c - 1 for c in kcounts.values() if c > 1)
        cross.append(
            {
                "uid": row["uid"],
                "dump": row["run_id"],
                "cls": cls,
                "turns": len(assistants),
                "distinct_actions": len(counts),
                "repeated_turns": repeats,
                "max_action_mult": max_mult,
                "max_cmd_mult": kmax,
                "repeated_cmd_turns": krepeats,
                "top_action": counts.most_common(1)[0][0][:120] if counts else "",
                "top_cmd": kcounts.most_common(1)[0][0][:120] if kcounts else "",
            }
        )

    fails = [c for c in cross if c["cls"] == "fail"]
    passes = [c for c in cross if c["cls"] == "pass"]
    print(f"Terminal-Pivot episodes: {len(cross)} (fail {len(fails)}, pass {len(passes)})")
    for k in (2, 3, 4, 6):
        hit = sum(1 for c in fails if c["max_action_mult"] >= k)
        fp = sum(1 for c in passes if c["max_action_mult"] >= k)
        print(f"  identical action x>={k}: fail hit {hit}/{len(fails)} ({hit/len(fails):.1%}), pass FP {fp}/{len(passes)} ({fp/len(passes):.1%})")
    for k in (2, 3, 4, 6):
        hit = sum(1 for c in fails if c["max_cmd_mult"] >= k)
        fp = sum(1 for c in passes if c["max_cmd_mult"] >= k)
        print(f"  identical cmd-batch x>={k}: fail hit {hit}/{len(fails)} ({hit/len(fails):.1%}), pass FP {fp}/{len(passes)} ({fp/len(passes):.1%})")
    import statistics

    print(
        "  fail repeated-turns med/max:",
        statistics.median([c["repeated_turns"] for c in fails]),
        max(c["repeated_turns"] for c in fails),
        "| pass med/max:",
        statistics.median([c["repeated_turns"] for c in passes]),
        max(c["repeated_turns"] for c in passes),
    )
    print("  top repeated cmd batches among fails (mult>=3):")
    for c in fails:
        if c["max_cmd_mult"] >= 3:
            print(f"   uid {c['uid']} x{c['max_cmd_mult']} {c['top_cmd'][:100]!r}")

    # ---- final-turn-only n-gram rates + combined coverage across ALL sources ----
    print("\n=== final-turn-only n-gram (8-gram ratio) thresholds ===")
    recs = []
    for row in rows:
        cls = outcome_class(row)
        source = SOURCE_SHORT[row["data_source"]]
        final_ids = list(row["response_token_ids"])
        if len(final_ids) >= NGRAM_MIN:
            total = len(final_ids) - NGRAM + 1
            grams = {tuple(final_ids[i : i + NGRAM]) for i in range(total)}
            ratio = len(grams) / total
        else:
            ratio = None
        recs.append({"source": source, "cls": cls, "ratio": ratio, "uid": row["uid"], "dump": row["run_id"], "stop": row["stop_reason"]})
    fails = [r for r in recs if r["cls"] == "fail"]
    passes = [r for r in recs if r["cls"] == "pass"]
    for thr in (0.4, 0.5, 0.6):
        hit = sum(1 for r in fails if r["ratio"] is not None and r["ratio"] < thr)
        fp = sum(1 for r in passes if r["ratio"] is not None and r["ratio"] < thr)
        print(f"  thr<{thr}: fail hits {hit}/{len(fails)} ({hit/len(fails):.1%}), pass FP {fp}/{len(passes)} ({fp/len(passes):.2%})")
        print("    fail hits by source:", Counter(r["source"] for r in fails if r["ratio"] is not None and r["ratio"] < thr))
        print("    pass FPs:", [(r["source"], r["uid"], round(r["ratio"], 3)) for r in passes if r["ratio"] is not None and r["ratio"] < thr])

    # pass-FP details at 0.4: what do they look like
    print("\n=== pass FP inspection (ratio<0.4) ===")
    for r in passes:
        if r["ratio"] is not None and r["ratio"] < 0.4:
            print(f"  {r['source']} uid {r['uid']} {r['dump']} ratio={r['ratio']:.3f} stop={r['stop']}")

    # distribution of TP final-turn ngram ratios
    tp_fail = [r for r in recs if r["source"] == "Terminal-Pivot" and r["cls"] == "fail" and r["ratio"] is not None]
    tp_pass = [r for r in recs if r["source"] == "Terminal-Pivot" and r["cls"] == "pass" and r["ratio"] is not None]
    if tp_fail:
        vals = sorted(r["ratio"] for r in tp_fail)
        print(f"\nTP fail final-turn ratio: min={vals[0]:.3f} p5={vals[len(vals)//20]:.3f} med={vals[len(vals)//2]:.3f} max={vals[-1]:.3f}")
        vals = sorted(r["ratio"] for r in tp_pass)
        print(f"TP pass final-turn ratio: min={vals[0]:.3f} med={vals[len(vals)//2]:.3f} max={vals[-1]:.3f}")


if __name__ == "__main__":
    main()
