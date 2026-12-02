"""§11 stage 3c: retry failed labeler calls.

The 10 parse-failed labeler calls (9 deepseek, 1 kimi) follow the
§10-documented pattern: the model spends its completion budget on reasoning
and emits no JSON. Retry with a raised max_tokens; still fail-closed — a row
whose labeler call fails again keeps a None verdict and is excluded from
agreement computation rather than counted as a disagreement.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
URL = "https://api.together.xyz/v1/chat/completions"
sys.path.insert(0, str(HERE))
from run_judge import LABELERS, LABELER_PROMPT, contexts_for  # noqa: E402


def call_labeler_retry(prompt, model, key, attempt=0):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 8192,
    }
    try:
        r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=600)
        if r.status_code == 429 and attempt < 3:
            time.sleep(20 * (attempt + 1))
            return call_labeler_retry(prompt, model, key, attempt + 1)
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
                "completion_tokens": usage.get("completion_tokens"), "retried": True}
    except Exception as e:
        if attempt < 2:
            time.sleep(10 * (attempt + 1))
            return call_labeler_retry(prompt, model, key, attempt + 1)
        return {"verdict": None, "error": f"{type(e).__name__}: {e}",
                "prompt_tokens": None, "completion_tokens": None, "retried": True}


def main():
    key = os.environ["TOGETHER_API_KEY"]
    labels_path = HERE / "labels.jsonl"
    rows = [json.loads(l) for l in labels_path.read_text().splitlines()]

    failed = []
    for i, row in enumerate(rows):
        for name in LABELERS:
            if row[name]["verdict"] is None:
                failed.append((i, name))
    print(f"retrying {len(failed)} failed labeler cells")
    contexts = contexts_for(rows)

    def retry(item):
        i, name = item
        row = rows[i]
        ctx = contexts[(row["dump"], row["uid"])]
        return retry_label(item, ctx, key)

    def retry_label(item, ctx, key):
        i, name = item
        result = call_labeler_retry(f"{LABELER_PROMPT}\n\n{ctx}\nJSON:", LABELERS[name], key)
        return i, name, result

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(retry, failed))

    merged = 0
    for i, name, result in results:
        if result["verdict"] is not None:
            rows[i][name].update(result)
            merged += 1
    labels_path.write_text("\n".join(json.dumps(r) for r in rows))
    still = sum(1 for r in rows for name in LABELERS if r[name]["verdict"] is None)
    print(f"recovered {merged}/{len(failed)}; still failing: {still}")


if __name__ == "__main__":
    main()
