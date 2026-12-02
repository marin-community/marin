"""§13.3 fresh sealed TEST: freeze, hash, and label the v2mix026 draw.

The TEST set is drawn seeded (20261202) from
open-athena/mochi-rl-v2-mix-026-sample-traces, frozen to
test13_rows.jsonl (keys + strata + minimal row fields needed to build
contexts — score/stop_reason/instance), hashed, then labeled by the §11.7
pair BEFORE any R9 judge call. No content is inspected during the draw beyond
the strata fields.

  micro210-style runner lives in micro210.py; this is the §13 twin:
  s13_test.py freeze   # draw + freeze + hash
  s13_test.py label    # 11.7 pair on all rows (labels BEFORE judge)
  s13_test.py adjudicate
  s13_test.py judge    # single TEST fire (only after the GEPA loop selects)
"""

import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PARQUET = Path("/tmp/mochi_fresh_test/v2mix026/train-00000-of-00001.parquet")
ROWS = HERE / "test13_rows.jsonl"
LABELS = HERE / "test13_labels.jsonl"
ADJ = HERE / "test13_adjudicated.jsonl"
SEED = 20261202

LR = ("looping", "rambling")

STRATA = {
    "d": ("pass", ("stop",)),
    "a_prime": ("pass", ("total_turn_timeout", "length", "repeat_stall")),
    "a": ("fail", ("total_turn_timeout", "repeat_stall")),
    "b": ("fail", ("stop", "length")),
}
DRAWS = {"d": 300, "a_prime": 29, "a": 90, "b": 138}


def _rows():
    """Cache the full parquet read: raw_row is called once per row (557x for
    the labeler run); re-reading the parquet per lookup would cost ~30-60 min."""
    global _ROWS_CACHE
    if _ROWS_CACHE is None:
        import pyarrow.parquet as pq

        _ROWS_CACHE = pq.read_table(PARQUET).to_pylist()
    return _ROWS_CACHE


_ROWS_CACHE = None


def stratum_of(r):
    passed = r["reward_outcome"] == 1.0
    if passed and r["stop_reason"] == "stop":
        return "d"
    if passed:
        return "a_prime"
    if r["stop_reason"] in ("total_turn_timeout", "repeat_stall"):
        return "a"
    return "b"


def cmd_freeze():
    rows = _rows()
    rng = random.Random(SEED)
    by_stratum = {}
    for r in rows:
        by_stratum.setdefault(stratum_of(r), []).append(r)
    out = []
    for stratum, n in DRAWS.items():
        pool = by_stratum[stratum]
        rng.shuffle(pool)
        if len(pool) < n:
            raise SystemExit(f"stratum {stratum}: pool {len(pool)} < draw {n}")
        for r in pool[:n]:
            out.append({
                "dump": "v2mix026", "uid": r["record_id"], "stratum": stratum,
                "cls": "pass" if r["reward_outcome"] == 1.0 else "fail",
                "score": r["reward_outcome"], "stop_reason": r["stop_reason"],
                "task_id": r["instance_id"], "source": r["source"],
            })
    ROWS.write_text("\n".join(json.dumps(r) for r in out))
    digest = hashlib.sha256(ROWS.read_bytes()).hexdigest()
    (HERE / "test13_rows.sha256").write_text(digest + "\n")
    from collections import Counter
    print(f"froze {len(out)} rows | {Counter(r['stratum'] for r in out).most_common()}")
    print(f"sha256 {digest}")
    n_pass = sum(1 for r in out if r["cls"] == "pass")
    print(f"passing {n_pass} | chargeable {len(out) - n_pass} | expected flags ~{n_pass * 0.131:.0f}")


def raw_row(dump, uid):
    for r in _rows():
        if r["record_id"] == uid:
            first_user = next((m["content"] for m in r["prompt_messages"] if m["role"] == "user"), "")
            # The v2mix026 corpus stores the FINAL turn's generation in
            # response_text, not in prompt_messages (whose last message is a
            # user message). reasoning_faithful_conversation restores the last
            # assistant turn from output_response, so append the response as
            # a trailing assistant message for single-turn rows that have no
            # assistant turn at all.
            messages = list(r["prompt_messages"])
            if not any(m.get("role") == "assistant" for m in messages):
                messages = messages + [{"role": "assistant", "content": r["response_text"]}]
            return {
                "uid": uid,
                "input_prompt": first_user,
                "messages": messages,
                "output_response": r["response_text"],
                "stop_reason": r["stop_reason"],
                "verification": None,
            }
    raise ValueError(f"record not found: {uid}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "freeze":
        cmd_freeze()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
