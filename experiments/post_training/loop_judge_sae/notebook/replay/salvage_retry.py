#!/usr/bin/env python3
"""Retry only the rows that failed JSON parsing in the first §10 pass.

Reads salvage_judge.json, keeps every successfully scored row, re-calls the
judge only for error rows, and rewrites salvage_judge.json in place. Judge
calls use reasoning_effort=low (production setting for this judge model).
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import judge_salvage as js  # noqa: E402

OUT = Path(js.DATA).parent / "salvage_judge.json"


def main():
    key = os.environ["TOGETHER_API_KEY"]
    prior = json.loads(OUT.read_text())
    judged = prior["judged"]
    # The first pass printed error uids in the log but only wrote scored rows to
    # salvage_judge.json; recover the missing uids from the run log.
    log = (Path(js.DATA).parent / "salvage_run.log").read_text()
    import re

    match = re.search(r"errors: \{(.*?)\}\n", log, re.S)
    error_uids = set(re.findall(r"'(\d+)': '", match.group(1))) if match else set()
    todo = [u for u in error_uids if u not in judged]
    print(f"retrying {len(todo)} parse-failed rows; keeping {len(judged)} scored rows", flush=True)

    import pyarrow.parquet as pq

    files = {
        "step0": js.DATA / "lr-3e-5-ratio-2026.11.29.735_step0.parquet",
        "val50": js.DATA / "lr-3e-5-ratio-2026.11.29.735_val50.parquet",
        "val75": js.DATA / "lr-3e-5-ratio-2026.11.29.735_val75.parquet",
    }
    by_uid = {}
    for split, f in files.items():
        for row in pq.read_table(f).to_pylist():
            by_uid.setdefault(row["uid"], {})[split] = row

    prompts = {u: js.build_prompt(by_uid[u]["step0"]) for u in todo}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        retried = dict(zip(todo, ex.map(lambda u: call_low(u, prompts[u], key), todo)))
    print(f"done in {time.time() - t0:.0f}s")
    for u, res in retried.items():
        judged[u] = res
    errors = {u: judged[u].get("error") for u in judged if judged[u]["score"] is None}
    OUT.write_text(json.dumps({"errors": errors, "judged": judged}, indent=1))
    ok = sum(1 for r in judged.values() if r["score"] is not None)
    print(f"scored {ok}/{len(judged)} total; remaining errors: {len(errors)}")
    for u, e in list(errors.items())[:5]:
        print(" ", u, e[:120])


def call_low(uid, prompt, key, attempt=0):
    payload = {
        "model": js.MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 2048,
        "reasoning_effort": "low",
    }
    import requests

    try:
        r = requests.post(
            js.URL,
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
            timeout=180,
        )
        if r.status_code == 429 and attempt < 3:
            time.sleep(20 * (attempt + 1))
            return call_low(uid, prompt, key, attempt + 1)
        r.raise_for_status()
        message = r.json()["choices"][0]["message"]
        text = (message.get("content") or "").strip() or (message.get("reasoning_content") or "").strip()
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
    except Exception as e:
        if attempt < 2:
            time.sleep(10 * (attempt + 1))
            return call_low(uid, prompt, key, attempt + 1)
        return {"score": None, "error": f"{type(e).__name__}: {e}", "prompt_tokens": None, "completion_tokens": None, "raw_chars": len(prompt)}


if __name__ == "__main__":
    main()
