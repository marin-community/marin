"""Phase-2 extension measurements on the 970 archived samples + TP near-miss analysis.

Extensions (measurement only):
  E1 near-duplicate actions  (char 3-gram Jaccard chain within a turn window)
  E2 cycles period>1         (A,B,A,B similarity pattern)
  E3 no-progress             (observation signature unchanged across N turns, differing actions)
  E4 single-turn degeneration (widened tail loop + 8-gram ratio; from phase 1)
  E5 budget overrun          (final turn at/over the per-turn token cap, or wall-clock timeout)
Plus S1 near-miss stats for Terminal-Pivot (addendum item 3).
"""

import glob
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "pkg"))

from rolloutengine.repetition import ActionPair, action_identity, observation_identity, parse_commands  # noqa: E402

import pyarrow.parquet as pq  # noqa: E402

DATA = Path(__file__).parent / "data"
NGRAM = 8
NGRAM_MIN = 64
NGRAM_THR = 0.5
PER_TURN_CAP = 24_576
WINDOW = 8  # turns considered by E1/E2
CHAIN = 3  # near-duplicate chain length to fire E1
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


def char_ngrams(text, n=3):
    text = " ".join(text.split()).lower()
    return {text[i : i + n] for i in range(len(text) - n + 1)} if len(text) >= n else {text}


def jaccard(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def episode_pairs(messages):
    """Completed (action, observation) pairs as the recorder builds them."""
    assistants = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    pairs = []
    for k, idx in enumerate(assistants):
        end = assistants[k + 1] if k + 1 < len(assistants) else len(messages)
        observations = messages[idx + 1 : end]
        if not observations:
            continue
        batch = parse_commands(messages[idx].get("content"))
        wait = batch is not None and batch.wait_only
        pairs.append(
            {
                "action_text": action_identity(messages[idx]),
                "action_grams": char_ngrams(action_identity(messages[idx])),
                "obs": observation_identity(observations),
                "obs_grams": char_ngrams(observation_identity(observations)),
                "wait": wait,
                "obs_text": observation_identity(observations)[:4000],
            }
        )
    return pairs


def e1_near_duplicate(pairs, theta):
    """Fire when CHAIN actions within the last WINDOW are mutually near-duplicates (>= theta)."""
    acts = pairs[-WINDOW:]
    n = len(acts)
    if n < CHAIN:
        return False
    sim = [[jaccard(a["action_grams"], b["action_grams"]) for b in acts] for a in acts]
    for i in range(n):
        similar = [j for j in range(n) if j != i and sim[i][j] >= theta]
        if len(similar) >= CHAIN - 1:
            return True
    return False


def e2_cycle(pairs, theta):
    """Fire on A,B,A,B in the last four completed turns (near-duplicate across, distinct within)."""
    w = pairs[-4:]
    if len(w) < 4:
        return False
    s_across = jaccard(w[0]["action_grams"], w[2]["action_grams"])
    s_across2 = jaccard(w[1]["action_grams"], w[3]["action_grams"])
    s_within1 = jaccard(w[0]["action_grams"], w[1]["action_grams"])
    s_within2 = jaccard(w[2]["action_grams"], w[3]["action_grams"])
    return s_across >= theta and s_across2 >= theta and s_within1 < theta and s_within2 < theta


def e3_no_progress(pairs, near_theta=None):
    """Fire when the last 3 observations are unchanged while actions differ; ignores wait-only turns."""
    recent = [p for p in pairs[-6:] if not p["wait"]]
    if len(recent) < 3:
        return False
    last3 = recent[-3:]
    same_action = len({p["action_text"] for p in last3}) == 1
    if same_action:
        return False  # exact stall territory (S1), not no-progress
    if near_theta is None:
        return len({p["obs"] for p in last3}) == 1
    return all(jaccard(last3[i]["obs_grams"], last3[i + 1]["obs_grams"]) >= near_theta for i in range(2))


def main():
    rows = []
    for path in sorted(glob.glob(str(DATA / "*.parquet"))):
        rows.extend(pq.read_table(path).to_pylist())

    thetas = (0.6, 0.7, 0.8, 0.9)
    out = open(Path(__file__).parent / "extensions.jsonl", "w")
    tp_near = []
    for row in rows:
        cls = outcome_class(row)
        source = SOURCE_SHORT[row["data_source"]]
        messages = json.loads(row["messages_json"])
        pairs = episode_pairs(messages)
        final_ids = list(row["response_token_ids"])

        ratio = None
        if len(final_ids) >= NGRAM_MIN:
            total = len(final_ids) - NGRAM + 1
            grams = {tuple(final_ids[i : i + NGRAM]) for i in range(total)}
            ratio = len(grams) / total

        rec = {
            "source": source,
            "cls": cls,
            "uid": row["uid"],
            "dump": row["run_id"],
            "stop": row["stop_reason"],
            "pairs": len(pairs),
            "e1": {str(t): e1_near_duplicate(pairs, t) for t in thetas},
            "e2": {str(t): e2_cycle(pairs, t) for t in thetas},
            "e3_exact": e3_no_progress(pairs),
            "e3_near": e3_no_progress(pairs, near_theta=0.9),
            "e4_widened_ngram": ratio is not None and ratio < NGRAM_THR,
            "e5_cap": len(final_ids) >= PER_TURN_CAP or row["stop_reason"] == "total_turn_timeout",
        }
        out.write(json.dumps(rec) + "\n")

        if source == "Terminal-Pivot":
            # S1 near-miss: longest identical (action, observation) run, longest wait-only run
            longest_ident = 0
            run = 1
            for i in range(1, len(pairs)):
                if pairs[i]["action_text"] == pairs[i - 1]["action_text"] and pairs[i]["obs"] == pairs[i - 1]["obs"]:
                    run += 1
                else:
                    run = 1
                longest_ident = max(longest_ident, run)
            longest_wait = 0
            wrun = 0
            for p in pairs:
                wrun = wrun + 1 if p["wait"] else 0
                longest_wait = max(longest_wait, wrun)
            # near-duplicate variant of the same stat
            longest_near = 0
            nrun = 1
            for i in range(1, len(pairs)):
                if jaccard(pairs[i]["action_grams"], pairs[i - 1]["action_grams"]) >= 0.8 and jaccard(
                    pairs[i]["obs_grams"], pairs[i - 1]["obs_grams"]
                ) >= 0.8:
                    nrun += 1
                else:
                    nrun = 1
                longest_near = max(longest_near, nrun)
            # no-progress near-miss: longest run of identical observations (any actions)
            longest_obsrun = 0
            orun = 1
            for i in range(1, len(pairs)):
                if pairs[i]["obs"] == pairs[i - 1]["obs"]:
                    orun += 1
                else:
                    orun = 1
                longest_obsrun = max(longest_obsrun, orun)
            tp_near.append(
                {
                    "cls": cls,
                    "uid": row["uid"],
                    "dump": row["run_id"],
                    "pairs": len(pairs),
                    "longest_identical_pair_run": longest_ident,
                    "longest_near_pair_run": longest_near,
                    "longest_wait_run": longest_wait,
                    "longest_identical_obs_run": longest_obsrun,
                }
            )
    out.close()

    recs = [json.loads(line) for line in open(Path(__file__).parent / "extensions.jsonl")]

    def rate(sub, pred):
        return (sum(1 for r in sub if pred(r)) / len(sub)) if sub else 0.0

    fails = [r for r in recs if r["cls"] == "fail"]
    passes = [r for r in recs if r["cls"] == "pass"]

    print("=== extension operating points (episode-level, all sources) ===")
    rules = {
        "E1 t0.8": lambda r: r["e1"]["0.8"],
        "E1 t0.7": lambda r: r["e1"]["0.7"],
        "E2 t0.8": lambda r: r["e2"]["0.8"],
        "E2 t0.7": lambda r: r["e2"]["0.7"],
        "E3 exact": lambda r: r["e3_exact"],
        "E3 near": lambda r: r["e3_near"],
        "E4 degener": lambda r: r["e4_widened_ngram"],
        "E5 overrun": lambda r: r["e5_cap"],
    }
    for name, pred in rules.items():
        hit = rate(fails, pred)
        fp = rate(passes, pred)
        print(f"  {name:<12} fail hits {sum(1 for r in fails if pred(r))}/{len(fails)} ({hit:.1%})  pass FP {sum(1 for r in passes if pred(r))}/{len(passes)} ({fp:.2%})")

    agent_fails = [r for r in fails if r["source"] == "Terminal-Pivot"]
    agent_passes = [r for r in passes if r["source"] == "Terminal-Pivot"]
    print("\n=== Terminal-Pivot only ===")
    for name, pred in rules.items():
        print(
            f"  {name:<12} fail hits {sum(1 for r in agent_fails if pred(r))}/{len(agent_fails)} "
            f"({rate(agent_fails, pred):.1%})  pass FP {sum(1 for r in agent_passes if pred(r))}/{len(agent_passes)} "
            f"({rate(agent_passes, pred):.2%})"
        )

    # union family: E1-3 (agent loop family) + E4 + E5, FP-gated E4/E5? report raw unions
    def union(r):
        return r["e1"]["0.8"] or r["e2"]["0.8"] or r["e3_near"] or r["e4_widened_ngram"] or r["e5_cap"]

    def union_no_e5(r):
        return r["e1"]["0.8"] or r["e2"]["0.8"] or r["e3_near"] or r["e4_widened_ngram"]

    def family_timeout_or(r):
        # proposal shape: S1-extension fires => -1; separately non_termination on timeout
        return union_no_e5(r) or r["stop"] == "total_turn_timeout"

    print("\n=== unions ===")
    for name, pred in (("E1|E2|E3|E4", union_no_e5), ("E1|E2|E3|E4|E5", union), ("family + timeout -1", family_timeout_or)):
        print(
            f"  {name:<22} fail {sum(1 for r in fails if pred(r))}/{len(fails)} ({rate(fails, pred):.1%})  "
            f"pass FP {sum(1 for r in passes if pred(r))}/{len(passes)} ({rate(passes, pred):.2%})"
        )
        print("    pass FPs by source:", Counter(r["source"] for r in passes if pred(r)))
        print("    fail hits by source:", Counter(r["source"] for r in fails if pred(r)))

    print("\n=== TP S1 near-miss (addendum 3) ===")
    for cls in ("fail", "pass"):
        sub = [t for t in tp_near if t["cls"] == cls]
        if not sub:
            continue
        ident = Counter(t["longest_identical_pair_run"] for t in sub)
        near = Counter(t["longest_near_pair_run"] for t in sub)
        wait = Counter(t["longest_wait_run"] for t in sub)
        obsr = Counter(t["longest_identical_obs_run"] for t in sub)
        print(f"  TP {cls} (n={len(sub)}):")
        print(f"    longest identical (action,obs) run: {dict(sorted(ident.items()))}")
        print(f"    longest near-dup (a,obs)>=0.8 run:  {dict(sorted(near.items()))}")
        print(f"    longest wait-only run:              {dict(sorted(wait.items()))}")
        print(f"    longest identical-observation run:  {dict(sorted(obsr.items()))}")


if __name__ == "__main__":
    main()
