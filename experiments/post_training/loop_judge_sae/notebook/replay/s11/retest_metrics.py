"""§11 stage 5a-final: retry the 8 failed retest calls, then compute the
test-retest agreement (flag-flip rate and Cohen's kappa of self-agreement,
bar >= 0.75)."""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_judge import JUDGE_MODEL, RUBRIC_PROMPT, contexts_for  # noqa: E402
from retry_judge import call_judge_low  # noqa: E402

CATEGORIES = ("looping", "rambling", "off_policy")


def flags(verdict):
    if not isinstance(verdict, dict):
        return {c: False for c in CATEGORIES}
    return {c: bool(isinstance(verdict.get(c), dict) and verdict[c].get("flag")) for c in CATEGORIES}


def kappa(a, b):
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main():
    key = os.environ["TOGETHER_API_KEY"]
    retest_path = HERE / "retest.jsonl"
    rows = [json.loads(l) for l in retest_path.read_text().splitlines()]
    failed = [r for r in rows if r["verdict"] is None]
    print(f"retrying {len(failed)} failed retest rows at reasoning_effort=low")
    if failed:
        contexts = contexts_for(failed)
        with ThreadPoolExecutor(max_workers=8) as pool:
            retried = list(pool.map(
                lambda r: call_judge_low(f"{RUBRIC_PROMPT}\n\n{contexts[(r['dump'], r['uid'])]}\nJSON:", key),
                failed,
            ))
        merged = 0
        for row, result in zip(failed, retried):
            if result["verdict"] is not None:
                row.update(verdict=result["verdict"], prompt_tokens=result["prompt_tokens"],
                           completion_tokens=result["completion_tokens"], retried_low=True)
                merged += 1
        retest_path.write_text("\n".join(json.dumps(r) for r in rows))
        print(f"recovered {merged}/{len(failed)}")

    # Pair with the original judge verdicts.
    judge = {(r["dump"], r["uid"]): r for r in (json.loads(l) for l in (HERE / "judge.jsonl").read_text().splitlines())}
    ja, ra = [], []
    flips = 0
    cells = 0
    fail_closed = 0
    for row in rows:
        first = judge.get((row["dump"], row["uid"]))
        if first is None or first["verdict"] is None or row["verdict"] is None:
            fail_closed += 1
            continue
        f1, f2 = flags(first["verdict"]), flags(row["verdict"])
        for c in CATEGORIES:
            ja.append(f1[c])
            ra.append(f2[c])
            cells += 1
            if f1[c] != f2[c]:
                flips += 1
    k = kappa(ja, ra)
    print(f"\ntest-retest: {len(rows)} rows, {fail_closed} excluded (fail-closed in either pass)")
    print(f"flag flips: {flips}/{cells} cells ({flips/cells:.3f})")
    print(f"self-agreement kappa: {k:.3f}  (bar >= 0.75: {'PASS' if k >= 0.75 else 'FAIL'})")


if __name__ == "__main__":
    main()
