"""§11.7 stage A-fix: recover the R0 rows lost to the call_judge_low t0 bug.

The first-pass retry recovered valid verdicts but crashed on a NameError while
building the result dict, discarding them. Re-run the fixed fallback over the
verdict-None rows in judge_v2.jsonl and merge in place. Also records the
unledgered spend from the discarded retry pass as an estimate.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ledger import record, remaining  # noqa: E402
from trace_context import build_context, load_trace  # noqa: E402
from run_r0_v2 import MODEL, URL, call_judge_low  # noqa: E402  (fixed t0)

S11 = HERE.parent / "s11"
SAMPLE = S11 / "sample.jsonl"
OUT = HERE / "judge_v2.jsonl"


def main():
    key = os.environ["TOGETHER_API_KEY"]
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    failed = [r for r in rows if r["verdict"] is None]
    print(f"recovering {len(failed)} verdict-None rows (fixed fallback)")

    # Account for the discarded retry pass's unledgered spend (351 calls at the
    # measured per-call size) before the new pass.
    est_prompt = int(sum(1 for r in rows) * 3697)  # 2,200,683 / 595 measured avg
    record("11.7_R0_retry_pass1_unledgered_est", est_prompt, 0, 351,
           "estimate: retry-pass usage discarded by the t0 NameError bug")

    contexts = {}
    for row in failed:
        raw = load_trace(row["dump"], row["uid"])
        contexts[(row["dump"], row["uid"])] = build_context(raw, include_outcome=True)

    sys.path.insert(0, str(S11))
    from run_judge import RUBRIC_PROMPT

    def retry(row):
        ctx = contexts[(row["dump"], row["uid"])]
        return call_judge_low(f"{RUBRIC_PROMPT}\n\n{ctx}\nJSON:", key)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(retry, failed))

    merged = 0
    ptoks = ctoks = 0
    for row, result in zip(failed, results):
        if result["verdict"] is not None:
            row.update(verdict=result["verdict"],
                       prompt_tokens=result.get("prompt_tokens"),
                       completion_tokens=result.get("completion_tokens"),
                       latency_s=result.get("latency_s"),
                       retried_low=True, recovered_by_fix=True)
            merged += 1
        ptoks += result.get("prompt_tokens") or 0
        ctoks += result.get("completion_tokens") or 0
    OUT.write_text("\n".join(json.dumps(r) for r in rows))
    still = sum(1 for r in rows if r["verdict"] is None)
    print(f"recovered {merged}/{len(failed)}; still fail-closed: {still}")
    ledger = record("11.7_R0_retry_fixed", ptoks, ctoks, len(failed), "t0-fixed fallback recovery")
    print(f"ledger: {ledger['total_prompt_tokens']:,} / 100M (remaining {remaining():,})")


if __name__ == "__main__":
    main()
