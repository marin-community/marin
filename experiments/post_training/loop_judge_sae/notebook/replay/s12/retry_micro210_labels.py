"""Micro210 label retry: recover labeler cells that failed on completion-budget
parse (the known §11.7 pattern — reasoning models burn max_tokens=2048 before
emitting JSON). Same recovery recipe as retry_labels_v2.py: reasoning_effort
low + max_tokens 8192; plain high-budget retry if the parameter is rejected.

Updates micro210_labels.jsonl in place and re-checks the merged state.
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
from ledger import record  # noqa: E402
from micro210 import raw_row  # noqa: E402

LABELS = HERE / "micro210_labels.jsonl"
URL = "https://api.together.xyz/v1/chat/completions"
LABELERS = {"deepseek": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "kimi": "moonshotai/Kimi-K3"}

sys.path.insert(0, str(HERE.parent / "s11"))
from run_labelers_v2 import LABELER_PROMPT  # noqa: E402
from trace_context import build_context, load_trace  # noqa: E402


def call_retry(prompt, model, key, use_effort=True, attempt=0):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": 8192}
    if use_effort:
        payload["reasoning_effort"] = "low"
    try:
        r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=600)
        if r.status_code == 429 and attempt < 3:
            time.sleep(20 * (attempt + 1))
            return call_retry(prompt, model, key, use_effort, attempt + 1)
        if r.status_code == 400 and use_effort:
            return call_retry(prompt, model, key, use_effort=False, attempt=0)
        r.raise_for_status()
        body = r.json()
        text = (body["choices"][0]["message"].get("content") or "").strip()
        if not text:
            text = (body["choices"][0]["message"].get("reasoning_content") or "").strip()
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError(f"no JSON object in reply: {text[:120]!r}")
        obj = json.loads(text[start : end + 1])
        usage = body.get("usage", {})
        return {"verdict": obj, "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens")}
    except Exception as e:
        if attempt < 2:
            time.sleep(10 * (attempt + 1))
            return call_retry(prompt, model, key, use_effort, attempt + 1)
        return {"verdict": None, "error": f"{type(e).__name__}: {e}",
                "prompt_tokens": None, "completion_tokens": None}


def main():
    key = os.environ["TOGETHER_API_KEY"]
    rows = [json.loads(l) for l in LABELS.read_text().splitlines()]
    failed = [(i, name) for i, row in enumerate(rows) for name in LABELERS
              if row[name]["verdict"] is None]
    print(f"recovering {len(failed)} labeler cells "
          f"(deepseek/kimi: {sum(1 for _, n in failed if n == 'deepseek')}/"
          f"{sum(1 for _, n in failed if n == 'kimi')})")

    contexts = {}
    for i, name in failed:
        row = rows[i]
        k = (row["dump"], row["uid"])
        if k not in contexts:
            if row["dump"].startswith("micro210"):
                contexts[k] = build_context(raw_row(*k), include_outcome=True)
            else:
                contexts[k] = build_context(load_trace(*k), include_outcome=True)

    def retry(item):
        i, name = item
        ctx = contexts[(rows[i]["dump"], rows[i]["uid"])]
        prompt = f"{LABELER_PROMPT}\n\n{ctx}\nJSON:"
        return i, name, call_retry(prompt, LABELERS[name], key)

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
    record("micro210_labelers_v2_retry", ptoks, 0, len(failed),
           "label growth: effort-low recovery pass on failed labeler cells")


if __name__ == "__main__":
    main()
