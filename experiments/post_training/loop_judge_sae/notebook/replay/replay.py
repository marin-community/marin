"""Replay loop/stall detectors on archived Mochi LR-study validation traces.

Offline CPU replay. Uses the LIVE detector code from origin/benfeuer/long-loop-prototype
(byte-identical copy in pkg/rolloutengine/repetition.py, sha-verified) unchanged.
"""

import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "pkg"))

from rolloutengine.repetition import ActionPair, detect_stall, detect_tail_loop  # noqa: E402

import pyarrow.parquet as pq  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

LANE = Path(__file__).parent.parent
DATA = Path(__file__).parent / "data"
TOK_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
EOT = 128009

# Caps from control715.yaml (context_budget / task_spec.session)
PER_TURN_CAP = 24_576
TRAJECTORY_CAP = 98_304
MAX_TURNS = 128
STALL_BATCHES = 3  # task_spec.session.repeat_stall_batches in control715.yaml

CURRENT = dict(max_period_tokens=64, tail_tokens=256, minimum_occurrences=4)
WIDENED = dict(max_period_tokens=512, tail_tokens=4096, minimum_occurrences=4)
NGRAM = 8
NGRAM_MIN_TURN_TOKENS = 64

SOURCE_SHORT = {
    "POLARIS-Project/Polaris-Dataset-53K": "POLARIS",
    "nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1": "Terminal-Pivot",
    "nvidia/Nemotron-RL-Ultra-Training-Blends": "Ultra-Blends",
    "pafitis/HARDMath_processed_training": "HARDMath",
}

INFRA_EXCEPTIONS = {"TaskMachineError", "VerifierRuntimeError"}


def load_tokenizer():
    return AutoTokenizer.from_pretrained(
        "marin-community/marin-tokenizer-tools", revision=TOK_REVISION, clean_up_tokenization_spaces=False
    )


def outcome_class(row):
    """pass / fail / infra. Infra = masked machine errors and verifier crashes (audit class c)."""
    if row["error_treatment"] == "mask" or (row["exception_type"] or "") in INFRA_EXCEPTIONS:
        return "infra"
    if (row["score"] or 0.0) > 0:
        return "pass"
    return "fail"


def turn_records(row, tokenizer):
    """Per-assistant-turn token id lists; the final turn uses the dump's exact ids."""
    messages = json.loads(row["messages_json"])
    assistants = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    final_ids = list(row["response_token_ids"])
    turns = []
    for k, idx in enumerate(assistants):
        if k == len(assistants) - 1:
            ids = final_ids  # exact dumped generation of the final turn
            exact = True
        else:
            content = messages[idx].get("content")
            text = content if isinstance(content, str) else json.dumps(content, sort_keys=True, default=str)
            ids = tokenizer.encode(text, add_special_tokens=False) + [EOT]
            exact = False
        turns.append({"index": idx, "ids": ids, "exact": exact})
    # observations following each assistant turn (until the next assistant message)
    obs = {}
    for k, idx in enumerate(assistants):
        end = assistants[k + 1] if k + 1 < len(assistants) else len(messages)
        obs[idx] = messages[idx + 1 : end]
    return turns, obs, messages


def ngram_ratio(ids, n=NGRAM):
    if len(ids) < n:
        return 1.0, 0
    total = len(ids) - n + 1
    grams = {tuple(ids[i : i + n]) for i in range(total)}
    return len(grams) / total, total


def stall_replay(turns, obs, messages):
    """Replay the recorder's action/observation stall detection on recorded messages."""
    pairs = []
    for t in turns:
        msg = messages[t["index"]]
        observations = obs[t["index"]]
        if not observations:
            continue  # recorder only records completed pairs (with observations)
        pairs.append(ActionPair.of(msg, observations))
    fired_final = detect_stall(pairs, STALL_BATCHES)
    # longest run of identical consecutive pairs anywhere (deployed recorder checks every turn)
    longest = 0
    run = 0
    prev = None
    for pair in pairs:
        if prev is not None and pair.action == prev.action and pair.observation == prev.observation and not pair.wait:
            run += 1
        else:
            run = 1
        longest = max(longest, run)
        prev = pair
    return fired_final, longest, len(pairs)


def main():
    tokenizer = load_tokenizer()
    rows = []
    for path in sorted(glob.glob(str(DATA / "*.parquet"))):
        rows.extend(pq.read_table(path).to_pylist())
    print(f"loaded {len(rows)} rows")

    out = open(Path(__file__).parent / "records.jsonl", "w")
    summary_events = []
    for row in rows:
        cls = outcome_class(row)
        source = SOURCE_SHORT[row["data_source"]]
        turns, obs, messages = turn_records(row, tokenizer)
        final_ids = list(row["response_token_ids"])

        # response length vs cap: final turn is exact; earlier turns re-tokenized (approximate)
        earlier = sum(len(t["ids"]) for t in turns[:-1])
        est_trajectory_tokens = earlier + len(final_ids)
        turns_used = len(turns)

        mask_final = [1] * len(final_ids)
        current_final = detect_tail_loop(final_ids, mask_final, **CURRENT) is not None
        widened_final = detect_tail_loop(final_ids, mask_final, **WIDENED) is not None

        current_any = current_final
        widened_any = widened_final
        ngram_final_ratio, ngram_final_total = ngram_ratio(final_ids)
        ngram_min_ratio = ngram_final_ratio if len(final_ids) >= NGRAM_MIN_TURN_TOKENS else None
        for t in turns[:-1]:
            m = [1] * len(t["ids"])
            if detect_tail_loop(t["ids"], m, **CURRENT):
                current_any = True
            if detect_tail_loop(t["ids"], m, **WIDENED):
                widened_any = True
            ratio, total = ngram_ratio(t["ids"])
            if len(t["ids"]) >= NGRAM_MIN_TURN_TOKENS:
                ngram_min_ratio = min(ngram_min_ratio, ratio) if ngram_min_ratio is not None else ratio

        stall_final, stall_longest_run, stall_pairs = stall_replay(turns, obs, messages)

        rec = {
            "dump": row["run_id"],
            "split": row["split"],
            "uid": row["uid"],
            "source": source,
            "cls": cls,
            "score": row["score"],
            "stop_reason": row["stop_reason"],
            "exception": row["exception_type"],
            "turns_used": turns_used,
            "n_messages": len(messages),
            "final_turn_tokens": len(final_ids),
            "est_trajectory_tokens": est_trajectory_tokens,
            "current_final": current_final,
            "widened_final": widened_final,
            "current_any": current_any,
            "widened_any": widened_any,
            "ngram_min_ratio": ngram_min_ratio,
            "ngram_final_ratio": ngram_final_ratio if len(final_ids) >= NGRAM_MIN_TURN_TOKENS else None,
            "stall_final": stall_final,
            "stall_longest_run": stall_longest_run,
            "stall_pairs": stall_pairs,
        }
        out.write(json.dumps(rec) + "\n")
        summary_events.append(rec)
    out.close()

    # ---- aggregates ----
    def rate(recs, key):
        n = len(recs)
        return (sum(1 for r in recs if r[key]) / n) if n else 0.0

    groups = defaultdict(list)
    for r in summary_events:
        groups[(r["source"], r["cls"])].append(r)

    print("\n=== per source x outcome ===")
    header = (
        f"{'source':<15}{'cls':<6}{'n':>5} {'cur_fin':>8} {'cur_any':>8} {'wid_fin':>8} {'wid_any':>8} "
        f"{'len_cap':>8} {'timeout':>8} {'turncap':>8} {'stall':>7}"
    )
    print(header)
    for key in sorted(groups):
        recs = groups[key]
        source, cls = key
        print(
            f"{source:<15}{cls:<6}{len(recs):>5} "
            f"{rate(recs, 'current_final'):>8.1%} {rate(recs, 'current_any'):>8.1%} "
            f"{rate(recs, 'widened_final'):>8.1%} {rate(recs, 'widened_any'):>8.1%} "
            f"{sum(1 for r in recs if r['final_turn_tokens'] >= PER_TURN_CAP) / len(recs):>8.1%} "
            f"{sum(1 for r in recs if r['stop_reason'] == 'total_turn_timeout') / len(recs):>8.1%} "
            f"{sum(1 for r in recs if r['turns_used'] >= MAX_TURNS) / len(recs):>8.1%} "
            f"{rate(recs, 'stall_final'):>7.1%}"
        )

    print("\n=== stop reasons by class ===")
    for cls in ("pass", "fail", "infra"):
        recs = [r for r in summary_events if r["cls"] == cls]
        print(cls, len(recs), Counter(r["stop_reason"] for r in recs))

    print("\n=== n-gram ratio distributions (per-episode min over turns >=64 tok) ===")
    for cls in ("pass", "fail"):
        vals = sorted(r["ngram_min_ratio"] for r in summary_events if r["cls"] == cls and r["ngram_min_ratio"] is not None)
        if not vals:
            continue
        import statistics

        print(
            f"{cls}: n={len(vals)} min={vals[0]:.3f} p1={vals[len(vals)//100]:.3f} "
            f"p5={vals[len(vals)//20]:.3f} p25={vals[len(vals)//4]:.3f} med={statistics.median(vals):.3f} max={vals[-1]:.3f}"
        )
    for thr in (0.4, 0.5, 0.6, 0.7, 0.8):
        passes = [r for r in summary_events if r["cls"] == "pass" and r["ngram_min_ratio"] is not None]
        fails = [r for r in summary_events if r["cls"] == "fail"]
        fp = sum(1 for r in passes if r["ngram_min_ratio"] < thr)
        tp = sum(1 for r in fails if r["ngram_min_ratio"] < thr)
        print(f"ngram thr<{thr}: fail hits {tp}/{len(fails)} ({tp/len(fails):.1%}), pass FP {fp}/{len(passes)} ({fp/len(passes):.2%})")

    import statistics

    print("\n=== misc ===")
    print("max turns used:", max(r["turns_used"] for r in summary_events))
    print("max final-turn tokens:", max(r["final_turn_tokens"] for r in summary_events))
    print("max est trajectory tokens:", max(r["est_trajectory_tokens"] for r in summary_events))
    print("rows with final turn >= per-turn cap:", sum(1 for r in summary_events if r["final_turn_tokens"] >= PER_TURN_CAP))
    print(
        "rows with est trajectory >= trajectory cap:",
        sum(1 for r in summary_events if r["est_trajectory_tokens"] >= TRAJECTORY_CAP),
    )
    print("stall longest-run distribution:", Counter(r["stall_longest_run"] for r in summary_events))
    timeouts = [r for r in summary_events if r["stop_reason"] == "total_turn_timeout"]
    print(
        "timeout episodes: n=", len(timeouts),
        "passes among them:", sum(1 for r in timeouts if r["cls"] == "pass"),
        "widened_final fires:", sum(1 for r in timeouts if r["widened_final"]),
        "current_final fires:", sum(1 for r in timeouts if r["current_final"]),
    )


if __name__ == "__main__":
    main()
