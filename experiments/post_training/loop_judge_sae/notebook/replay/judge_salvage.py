"""§10 measurement: does a judge score on failed traces predict later passes?

Judges the 100 verifier-graded failures of the 3e-5-ratio arm at step0 with
Together zai-org/GLM-5.3-Flash, blind to model/step, rubric anchored on the
verifier's own output (status/score/reason/diagnostics — reason is empty in this
archive), score in [-1, 0]. Outcome: does the same uid pass at val50/val75?
"""

import glob
import json
import os
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet  # noqa: F401  (env marker)
import requests

DATA = Path(__file__).parent / "data"
MODEL = "zai-org/GLM-5.3-Flash"
URL = "https://api.together.xyz/v1/chat/completions"
TASK_HEAD = 30_000          # chars of task text
RESP_FULL = 80_000          # response chars included in full below this
RESP_HEAD, RESP_TAIL = 50_000, 30_000

RUBRIC = """You are grading a FAILED attempt to produce a salvage score for RL training.

The official verifier already scored this attempt 0 (it failed). You must score HOW CLOSE the attempt came, on a salvage scale from -1.0 to 0.0:
- -1.0: degenerate output — constant repetition/looping, truncated rambling, refusal, empty, or totally off-task.
- near 0.0 (e.g. -0.1): a near-miss — a serious, mostly-correct attempt that misses only a small requirement.
- in between: partial progress proportional to substance.

Anchor on the verifier's own output: use the verifier status, reason and diagnostics below when present (they may be empty — then judge the attempt itself against the task). Judge the attempt as written; do not solve the task yourself, and do not assume more failure than the text shows.

Reply with ONE line of strict JSON, no other text:
{"score": <number in [-1.0, 0.0]>, "degenerate": <true|false>, "looping": <true|false>, "refusal": <true|false>, "near_miss": <true|false>, "reason": "<=25 words"}
"""


def build_prompt(row):
    verifier = json.dumps(
        {
            "status": row.get("verification_status"),
            "score": row.get("verification_score"),
            "reason": row.get("verification_reason"),
            "diagnostics": row.get("verification_diagnostics_json"),
        },
        ensure_ascii=False,
    )
    task = (row.get("input_prompt") or "")[:TASK_HEAD]
    resp = row.get("output_response") or ""
    if len(resp) <= RESP_FULL:
        body = resp
    else:
        body = resp[:RESP_HEAD] + "\n\n[... middle elided for length ...]\n\n" + resp[-RESP_TAIL:]
    return (
        f"{RUBRIC}\n\n=== VERIFIER OUTPUT (authoritative; the attempt scored 0) ===\n{verifier}\n\n"
        f"=== TASK (may be truncated) ===\n{task}\n\n"
        f"=== FAILED ATTEMPT (the model's reply) ===\n{body}\n\nJSON:"
    )


def call_judge(prompt, key, attempt=0):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 2048,
    }
    try:
        r = requests.post(
            URL,
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
            timeout=180,
        )
        if r.status_code == 429 and attempt < 3:
            time.sleep(20 * (attempt + 1))
            return call_judge(prompt, key, attempt + 1)
        r.raise_for_status()
        text_raw = r.json()["choices"][0]["message"].get("content") or ""
        text = text_raw.strip()
        if not text:  # reasoning model spent everything on reasoning; try the reasoning channel
            text = r.json()["choices"][0]["message"].get("reasoning_content") or ""
        start, end = text.find("{"), text.rfind("}")
        obj = json.loads(text[start : end + 1])
        score = max(-1.0, min(0.0, float(obj["score"])))
        usage = r.json().get("usage", {})
        return {
            "score": score,
            "flags": {k: obj.get(k) for k in ("degenerate", "looping", "refusal", "near_miss")},
            "reason": str(obj.get("reason"))[:200],
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "raw_chars": len(prompt),
        }
    except Exception as e:  # bounded retry, then fail closed (no score -> plain 0)
        if attempt < 2:
            time.sleep(10 * (attempt + 1))
            return call_judge(prompt, key, attempt + 1)
        return {"score": None, "error": f"{type(e).__name__}: {e}", "prompt_tokens": None, "completion_tokens": None, "raw_chars": len(prompt)}


def main():
    import pyarrow.parquet as pq

    key = os.environ["TOGETHER_API_KEY"]
    files = {
        "step0": DATA / "lr-3e-5-ratio-2026.11.29.735_step0.parquet",
        "val50": DATA / "lr-3e-5-ratio-2026.11.29.735_val50.parquet",
        "val75": DATA / "lr-3e-5-ratio-2026.11.29.735_val75.parquet",
    }
    by_uid = {}
    for split, f in files.items():
        for r in pq.read_table(f).to_pylist():
            by_uid.setdefault(r["uid"], {})[split] = r

    graded_fail = lambda r: r["error_treatment"] != "mask" and not r["exception_type"] and not (r["score"] or 0) > 0
    judged = {u: d for u, d in by_uid.items() if "step0" in d and graded_fail(d["step0"])}

    prompts = {u: build_prompt(d["step0"]) for u, d in judged.items()}
    print(f"judging {len(prompts)} failed traces (blind, temp 0)...", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = dict(zip(prompts.keys(), ex.map(lambda u: call_judge(prompts[u], key), prompts.keys())))
    print(f"done in {time.time() - t0:.0f}s")

    ok = [u for u, r in results.items() if r["score"] is not None]
    failed = {u: results[u]["error"] for u, r in results.items() if r["score"] is None}
    ptoks = [r["prompt_tokens"] for r in results.values() if r.get("prompt_tokens")]
    ctoks = [r["completion_tokens"] for r in results.values() if r.get("completion_tokens")]
    print(f"scored {len(ok)}/{len(prompts)}; errors: {failed}")
    if ptoks:
        print(f"prompt tokens: med {statistics.median(ptoks):.0f} sum {sum(ptoks):,}; completion: med {statistics.median(ctoks):.0f} sum {sum(ctoks):,}")

    # outcome join + stats
    def passed_later(u):
        d = by_uid[u]
        return any(s in d and (d[s]["score"] or 0) > 0 for s in ("val50", "val75"))

    scores = [results[u]["score"] for u in ok]
    labels = [1 if passed_later(u) else 0 for u in ok]
    n = len(ok)
    mean_s, mean_l = statistics.mean(scores), statistics.mean(labels)
    cov = sum((s - mean_s) * (l - mean_l) for s, l in zip(scores, labels))
    var_s = sum((s - mean_s) ** 2 for s in scores)
    r_pb = cov / (var_s**0.5 * (n * mean_l * (1 - mean_l)) ** 0.5) if var_s > 0 and 0 < mean_l < 1 else float("nan")

    import random

    rng = random.Random(20261130)
    boots = []
    for _ in range(4000):
        idx = [rng.randrange(n) for _ in range(n)]
        bs = [scores[i] for i in idx]
        bl = [labels[i] for i in idx]
        bm_s, bm_l = statistics.mean(bs), statistics.mean(bl)
        bcov = sum((s - bm_s) * (l - bm_l) for s, l in zip(bs, bl))
        bvar = sum((s - bm_s) ** 2 for s in bs)
        bl_var = len(idx) * bm_l * (1 - bm_l)
        boots.append(bcov / (bvar**0.5 * bl_var**0.5) if bvar > 0 and 0 < bm_l < 1 else 0.0)
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]

    pairs = sorted(zip(scores, labels), reverse=True)
    pos = sum(labels)
    neg = n - pos
    auroc_den = pos * neg
    rank_sum = sum(rank + 1 for rank, (_, l) in enumerate(pairs) if l == 1)
    auroc = (rank_sum - pos * (pos + 1) / 2) / auroc_den if auroc_den else float("nan")

    print(f"\n=== predictive test: step0 judge score -> passes by val50/val75 ===")
    print(f"n={n} (later pass {pos}, never {neg})")
    print(f"point-biserial r = {r_pb:.3f}, bootstrap 95% CI [{lo:.3f}, {hi:.3f}]")
    print(f"AUROC = {auroc:.3f}")
    buckets = [(-1.0, -0.8), (-0.8, -0.5), (-0.5, -0.2), (-0.2, -0.05), (-0.05, 0.01)]
    for lo_s, hi_s in buckets:
        sub = [labels[i] for i, s in enumerate(scores) if lo_s <= s < hi_s]
        if sub:
            print(f"  score [{lo_s:>5}, {hi_s:>5}): n={len(sub):>3} later-pass rate {sum(sub)/len(sub):.1%}")
    flagged = [u for u in ok if results[u]["flags"].get("looping") or results[u]["flags"].get("degenerate")]
    print(f"judge-flagged degenerate/looping: {len(flagged)}")
    flagged_labels = [1 if passed_later(u) else 0 for u in flagged]
    if flagged_labels:
        print(f"  later-pass rate among flagged: {sum(flagged_labels)/len(flagged_labels):.1%}")
    print(f"  later-pass rate among unflagged: {sum(labels[i] for i, u in enumerate(ok) if u not in flagged)/(n-len(flagged)):.1%}")

    out = {
        u: {
            "score": results[u]["score"],
            "flags": results[u]["flags"],
            "reason": results[u].get("reason"),
            "prompt_tokens": results[u].get("prompt_tokens"),
            "completion_tokens": results[u].get("completion_tokens"),
            "source": by_uid[u]["step0"]["data_source"],
            "passed_later": passed_later(u),
        }
        for u in ok
    }
    (Path(__file__).parent / "salvage_judge.json").write_text(json.dumps({"errors": failed, "judged": out}, indent=1))
    print("wrote salvage_judge.json")


if __name__ == "__main__":
    main()
