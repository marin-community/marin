"""Inspect hit/FP samples: Ultra fails, uid 16 pass, POLARIS hits, TP endings."""

import glob
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "pkg"))
from rolloutengine.repetition import parse_commands  # noqa: E402

import pyarrow.parquet as pq  # noqa: E402

DATA = Path(__file__).parent / "data"
SOURCE_SHORT = {
    "POLARIS-Project/Polaris-Dataset-53K": "POLARIS",
    "nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1": "Terminal-Pivot",
    "nvidia/Nemotron-RL-Ultra-Training-Blends": "Ultra-Blends",
    "pafitis/HARDMath_processed_training": "HARDMath",
}


def head(text, n=200):
    text = text or ""
    return text[:n].replace("\n", "\\n")


def tail(text, n=300):
    text = text or ""
    return text[-n:].replace("\n", "\\n")


def main():
    rows = []
    for path in sorted(glob.glob(str(DATA / "*.parquet"))):
        rows.extend(pq.read_table(path).to_pylist())

    def find(source_short, uid, cls=None):
        out = [
            r
            for r in rows
            if SOURCE_SHORT[r["data_source"]] == source_short and str(r["uid"]) == str(uid) and (cls is None or (r["score"] or 0) > 0) == (cls == "pass")
        ]
        return out

    # 1. Ultra-Blends live fails (the 4)
    print("=== Ultra-Blends live fails ===")
    for r in rows:
        if SOURCE_SHORT[r["data_source"]] == "Ultra-Blends" and r["error_treatment"] != "mask" and not (r["score"] or 0) > 0 and r["exception_type"] is None:
            print(
                f"uid {r['uid']} dump {r['run_id']} score {r['score']} stop {r['stop_reason']} "
                f"resp {len(r['response_token_ids'])} tok"
            )
            print("  head:", head(r["output_response"], 150))
            print("  tail:", tail(r["output_response"], 200))

    # 2. Ultra uid 16 pass (n-gram FP)
    print("\n=== Ultra uid 16 PASS (n-gram FP) ===")
    for r in find("Ultra-Blends", "16"):
        print(f"dump {r['run_id']} score {r['score']} resp {len(r['response_token_ids'])} tok")
        print("  head:", head(r["output_response"], 200))
        print("  tail:", tail(r["output_response"], 200))

    # 3. one POLARIS n-gram fail hit and the widened-periodic hits
    print("\n=== POLARIS fails with long repetitive tails ===")
    shown = 0
    for r in rows:
        if SOURCE_SHORT[r["data_source"]] != "POLARIS" or (r["score"] or 0) > 0:
            continue
        ids = list(r["response_token_ids"])
        if len(ids) < 4096:
            continue
        tailids = ids[-4096:]
        total = len(tailids) - 8 + 1
        grams = {tuple(tailids[i : i + 8]) for i in range(total)}
        ratio = len(grams) / total
        if ratio < 0.35 and shown < 3:
            shown += 1
            print(f"uid {r['uid']} dump {r['run_id']} score {r['score']} stop {r['stop_reason']} resp {len(ids)} ratio {ratio:.3f}")
            print("  tail:", tail(r["output_response"], 250))

    # 4. TP endings: task_complete in final assistant message
    print("\n=== Terminal-Pivot final-message task_complete ===")
    stats = Counter()
    examples = []
    for r in rows:
        if SOURCE_SHORT[r["data_source"]] != "Terminal-Pivot":
            continue
        cls = "pass" if (r["score"] or 0) > 0 else "fail"
        msgs = json.loads(r["messages_json"])
        assistants = [m for m in msgs if m["role"] == "assistant"]
        if not assistants:
            stats[(cls, "no-assistant")] += 1
            continue
        content = str(assistants[-1].get("content") or "")
        batch = parse_commands(content)
        last = None
        if batch is not None:
            # re-derive task_complete via the recorded JSON text
            try:
                last = json.loads(content).get("task_complete")
            except ValueError:
                last = None
        if last is True:
            stats[(cls, "task_complete:true")] += 1
        elif last is False:
            stats[(cls, "task_complete:false")] += 1
        else:
            stats[(cls, "absent")] += 1
        if last is False and len(examples) < 2 and cls == "fail":
            examples.append((r["uid"], r["run_id"], tail(content, 200)))
    for key in sorted(stats):
        print(f"  {key}: {stats[key]}")
    for uid, dump, t in examples:
        print(f"  example fail uid {uid} {dump} ending: {t!r}")

    # how do TP fail episodes terminate? commands in final message?
    print("\n=== TP fail: final-turn command shapes ===")
    c = Counter()
    for r in rows:
        if SOURCE_SHORT[r["data_source"]] != "Terminal-Pivot" or (r["score"] or 0) > 0:
            continue
        msgs = json.loads(r["messages_json"])
        assistants = [m for m in msgs if m["role"] == "assistant"]
        content = str(assistants[-1].get("content") or "") if assistants else ""
        batch = parse_commands(content)
        if batch is None:
            c["unparsed"] += 1
        elif not batch.keystrokes:
            c["no commands"] += 1
        elif batch.wait_only:
            c["wait-only (empty/poll)"] += 1
        else:
            c["real commands"] += 1
    print(" ", dict(c))

    # 5. long final turns by stop reason and class
    print("\n=== final turn >= 24576 tokens ===")
    tab = Counter()
    for r in rows:
        if len(r["response_token_ids"]) >= 24576:
            cls = "infra" if r["error_treatment"] == "mask" else ("pass" if (r["score"] or 0) > 0 else "fail")
            tab[(SOURCE_SHORT[r["data_source"]], cls, r["stop_reason"])] += 1
    for key in sorted(tab):
        print(f"  {key}: {tab[key]}")

    # 6. HARDMath fails
    print("\n=== HARDMath fails ===")
    for r in rows:
        if SOURCE_SHORT[r["data_source"]] == "HARDMath":
            print(f"uid {r['uid']} score {r['score']} stop {r['stop_reason']} resp {len(r['response_token_ids'])}")
            print("  head:", head(r["output_response"], 120))
            print("  tail:", tail(r["output_response"], 150))


if __name__ == "__main__":
    main()
