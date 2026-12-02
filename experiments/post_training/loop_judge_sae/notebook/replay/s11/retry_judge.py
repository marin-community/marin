"""§11 stage 3b: retry judge parse failures at reasoning_effort low.

The §10-documented operational fallback: GLM-5.3-Flash sometimes spends its
completion budget on reasoning and emits malformed or absent JSON. Retry the
failed rows with reasoning_effort "low" (and a raised max_tokens), then merge
back into judge.jsonl. Still fail-closed: rows that fail again stay unflagged.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
URL = "https://api.together.xyz/v1/chat/completions"
JUDGE_MODEL = "zai-org/GLM-5.3-Flash"

import sys

sys.path.insert(0, str(HERE))
from run_judge import RUBRIC_PROMPT, contexts_for  # noqa: E402


def call_judge_low(prompt, key, attempt=0):
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 8192,
        "reasoning_effort": "low",
    }
    try:
        r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=600)
        if r.status_code == 429 and attempt < 3:
            time.sleep(20 * (attempt + 1))
            return call_judge_low(prompt, key, attempt + 1)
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
                "completion_tokens": usage.get("completion_tokens"), "retried_low": True}
    except Exception as e:
        if attempt < 2:
            time.sleep(10 * (attempt + 1))
            return call_judge_low(prompt, key, attempt + 1)
        return {"verdict": None, "error": f"{type(e).__name__}: {e}",
                "prompt_tokens": None, "completion_tokens": None, "retried_low": True}


def main():
    key = os.environ["TOGETHER_API_KEY"]
    judge_path = HERE / "judge.jsonl"
    rows = [json.loads(l) for l in judge_path.read_text().splitlines()]
    failed = [r for r in rows if r["verdict"] is None]
    print(f"retrying {len(failed)} failed judge rows at reasoning_effort=low")
    contexts = contexts_for(failed)

    def retry(row):
        ctx = contexts[(row["dump"], row["uid"])]
        result = call_judge_low(f"{RUBRIC_PROMPT}\n\n{ctx}\nJSON:", key)
        return result

    with ThreadPoolExecutor(max_workers=8) as pool:
        retried = list(pool.map(retry, failed))

    merged = 0
    for row, result in zip(failed, retried):
        if result["verdict"] is not None:
            row.update(verdict=result["verdict"], prompt_tokens=result["prompt_tokens"],
                       completion_tokens=result["completion_tokens"], retried_low=True)
            merged += 1
    judge_path.write_text("\n".join(json.dumps(r) for r in rows))
    still = sum(1 for r in rows if r["verdict"] is None)
    print(f"recovered {merged}/{len(failed)}; still failing: {still}")


if __name__ == "__main__":
    main()
