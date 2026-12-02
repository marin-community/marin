"""§13.3 label the fresh TEST BEFORE the judge: §11.7 pair (DeepSeek-V4.1-Flash
+ Kimi-K3, temp 0, blind written definitions, fail-closed, effort-low retry) on
every frozen row, then codex read-only adjudication of disagreements. Mirrors
micro210.py's labeler machinery exactly.

  s13_label.py label [n]    # both labelers on all rows (merge-safe by key; n = smoke)
  s13_label.py retry        # effort-low + 8192 recovery on failed cells
  s13_label.py adjudicate   # codex read-only, cap 30 per round, seeded; merge-safe
  s13_label.py status       # coverage summary
"""

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ledger import record  # noqa: E402

from s13_test import ROWS, raw_row  # noqa: E402
from run_labelers_v2 import LABELER_PROMPT  # noqa: E402
from trace_context import build_context  # noqa: E402

LABELS = HERE / "test13_labels.jsonl"
ADJ = HERE / "test13_adjudicated.jsonl"
URL = "https://api.together.xyz/v1/chat/completions"
LABELERS = {"deepseek": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "kimi": "moonshotai/Kimi-K3"}
LR = ("looping", "rambling")
SEED = 20261202
MAX_ADJ = 30


def call_labeler(prompt, model, key, use_effort=False, attempt=0):
    """Proven micro210/§11.7 labeler call: temp 0, fail-closed verdict, 429
    backoff, retry-3. effort-low + 8192 only on the retry path."""
    t0 = time.time()
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": 8192 if use_effort else 2048}
    if use_effort:
        payload["reasoning_effort"] = "low"
    try:
        r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=600)
        if r.status_code == 429 and attempt < 3:
            time.sleep(20 * (attempt + 1))
            return call_labeler(prompt, model, key, use_effort, attempt + 1)
        r.raise_for_status()
        body = r.json()
        text = (body["choices"][0]["message"].get("content") or "").strip()
        if not text:
            text = (body["choices"][0]["message"].get("reasoning_content") or "").strip()
        start, end = text.find("{"), text.rfind("}")
        verdict = None
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                verdict = obj if isinstance(obj, dict) else None
            except ValueError:
                verdict = None
        usage = body.get("usage") or {}
        return {"verdict": verdict, "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "latency_s": round(time.time() - t0, 2)}
    except Exception as e:
        if attempt < 2:
            time.sleep(10 * (attempt + 1))
            return call_labeler(prompt, model, key, use_effort, attempt + 1)
        return {"verdict": None, "error": f"{type(e).__name__}: {e}",
                "prompt_tokens": None, "completion_tokens": None,
                "latency_s": round(time.time() - t0, 2)}


def load_rows():
    return [json.loads(l) for l in ROWS.read_text().splitlines()]


def cmd_label(smoke: int = 0):
    key = os.environ["TOGETHER_API_KEY"]
    rows = load_rows()
    if smoke:
        rows = rows[:smoke]
    already = set()
    merged = {}
    if LABELS.exists():
        for r in (json.loads(l) for l in LABELS.read_text().splitlines()):
            merged[(r["dump"], r["uid"])] = r
        already = set(merged)
    to_label = [r for r in rows if (r["dump"], r["uid"]) not in already]
    print(f"§13 labelers on {len(to_label)} rows (skipped {len(already)} already-labeled)")

    contexts = {}
    for row in to_label:
        contexts[row["uid"]] = build_context(raw_row(row["dump"], row["uid"]), include_outcome=True)
    print(f"contexts built ({len(contexts)})")

    def label_row(row):
        ctx = contexts[row["uid"]]
        prompt = f"{LABELER_PROMPT}\n\n{ctx}\nJSON:"
        out = {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"]}
        for name, model in LABELERS.items():
            out[name] = call_labeler(prompt, model, key)
        return out

    with ThreadPoolExecutor(max_workers=8) as pool:
        labeled = list(pool.map(label_row, to_label))
    for r in labeled:
        merged[(r["dump"], r["uid"])] = r
    LABELS.write_text("\n".join(json.dumps(r) for r in merged.values()))
    for name in LABELERS:
        errors = sum(1 for r in labeled if r[name]["verdict"] is None)
        print(f"  labeler {name}: {errors} errors")
    ptoks = sum((r[n].get("prompt_tokens") or 0) for r in labeled for n in LABELERS)
    ctoks = sum((r[n].get("completion_tokens") or 0) for r in labeled for n in LABELERS)
    record("13_test_labelers_prejudge", ptoks, ctoks, len(to_label) * len(LABELERS),
           "13.3: 11.7 pair on the fresh sealed TEST, BEFORE any R9 judge call")
    print(f"ledger: {ptoks:,} prompt tokens, {ctoks:,} completion tokens")


def cmd_retry():
    key = os.environ["TOGETHER_API_KEY"]
    rows = [json.loads(l) for l in LABELS.read_text().splitlines()]
    failed = [(i, name) for i, row in enumerate(rows) for name in LABELERS
              if row[name]["verdict"] is None]
    if not failed:
        print("no failed cells")
        return
    print(f"recovering {len(failed)} labeler cells (effort-low, 8192)")
    contexts = {}
    for i, name in failed:
        uid = rows[i]["uid"]
        if uid not in contexts:
            contexts[uid] = build_context(raw_row(rows[i]["dump"], uid), include_outcome=True)

    def retry(item):
        i, name = item
        prompt = f"{LABELER_PROMPT}\n\n{contexts[rows[i]['uid']]}\nJSON:"
        return i, name, call_labeler(prompt, LABELERS[name], key, use_effort=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(retry, failed))
    merged = 0
    ptoks = 0
    for i, name, result in results:
        if result["verdict"] is not None:
            rows[i][name].update(result)
            merged += 1
        ptoks += result.get("prompt_tokens") or 0
    LABELS.write_text("\n".join(json.dumps(r) for r in rows))
    still = sum(1 for r in rows for name in LABELERS if r[name]["verdict"] is None)
    print(f"recovered {merged}/{len(failed)}; still fail-closed cells: {still}")
    record("13_test_labelers_retry", ptoks, 0, len(failed),
           "13.3: effort-low recovery on failed labeler cells")


def _flags(v):
    if not isinstance(v, dict):
        return {c: False for c in LR}
    return {c: bool(isinstance(v.get(c), dict) and v[c].get("flag")) for c in LR}


def cmd_adjudicate():
    rows = [json.loads(l) for l in LABELS.read_text().splitlines()]
    existing = {}
    existing_records = []
    if ADJ.exists():
        existing_records = [json.loads(l) for l in ADJ.read_text().splitlines()]
        for r in existing_records:
            if r.get("adjudicated") is not None:
                existing[(r["dump"], r["uid"], r["category"])] = r["adjudicated"]
    disagreements = []
    for r in rows:
        if r["deepseek"]["verdict"] is None or r["kimi"]["verdict"] is None:
            continue
        for c in LR:
            if (r["dump"], r["uid"], c) in existing:
                continue
            if _flags(r["deepseek"]["verdict"])[c] != _flags(r["kimi"]["verdict"])[c]:
                disagreements.append((r, c))
    print(f"disagreement cells (unadjudicated): {len(disagreements)}")
    if not disagreements:
        return
    if len(disagreements) > MAX_ADJ:
        rng = random.Random(SEED)
        disagreements = rng.sample(disagreements, MAX_ADJ)
        print(f"seeded sample of {MAX_ADJ} adjudicated (cap rule; remainder labeled by majority)")

    results = []
    for row, category in disagreements:
        ctx = build_context(raw_row(row["dump"], row["uid"]), include_outcome=True)
        ctx = ctx.replace("\x00", "")
        ds = _flags(row["deepseek"]["verdict"])[category]
        ki = _flags(row["kimi"]["verdict"])[category]
        prompt = f"""Two independent labeling models disagreed about one category on the
recorded agent trace below. Decide the correct label yourself using the
definition.

CATEGORY: {category.upper()}

LOOPING — repeated text, reasoning or tool actions without progress: the same
content, command or argument is produced again (verbatim or near-verbatim)
without advancing toward the task, including repeated failed retries of an
unchanged command and reasoning cycles that restate earlier steps.

RAMBLING — unproductive verbosity or reasoning that stops converging: output
that generates volume without advancing the task, including context overruns,
endless hedging or enumeration, and trails of thought that restart rather than
build.

Labeler A said: {str(ds).upper()}
Labeler B said: {str(ki).upper()}

{ctx}

Reply with exactly one word: TRUE or FALSE."""
        with tempfile.NamedTemporaryFile("r", suffix=".txt") as out:
            proc = subprocess.run(
                ["codex", "exec", "--sandbox", "read-only", "-o", out.name, prompt],
                capture_output=True, text=True, timeout=900,
            )
            answer = out.read().strip().upper()
        verdict = None
        for token in answer.split():
            if token in ("TRUE", "FALSE"):
                verdict = token == "TRUE"
                break
        results.append({"dump": row["dump"], "uid": row["uid"], "category": category,
                        "adjudicated": verdict, "raw": answer[:200]})
        print(f"  {row['uid']} {category}: {verdict} (A={ds} B={ki})")
    merged = existing_records + results
    ADJ.write_text("\n".join(json.dumps(r) for r in merged))
    print(f"wrote {len(results)} new adjudications ({len(merged)} total)")


def cmd_status():
    if not LABELS.exists():
        print("no labels yet")
        return
    rows = [json.loads(l) for l in LABELS.read_text().splitlines()]
    frozen = load_rows()
    frozen_keys = {(r["dump"], r["uid"]) for r in frozen}
    labeled_keys = {(r["dump"], r["uid"]) for r in rows}
    print(f"labeled {len(labeled_keys)}/{len(frozen_keys)} rows")
    for name in LABELERS:
        errors = sum(1 for r in rows if r[name]["verdict"] is None)
        print(f"  {name}: {errors} fail-closed cells")
    if ADJ.exists():
        adj = [json.loads(l) for l in ADJ.read_text().splitlines()]
        print(f"adjudications: {len(adj)}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "label":
        cmd_label(smoke=int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    elif cmd == "retry":
        cmd_retry()
    elif cmd == "adjudicate":
        cmd_adjudicate()
    elif cmd == "status":
        cmd_status()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
