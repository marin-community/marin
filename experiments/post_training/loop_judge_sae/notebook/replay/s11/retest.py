"""§11 stage 5a: test-retest — re-judge 50 traces with the frozen rubric.

Same judge, same rubric, same temperature 0. Draws a seeded 50 from the judged
sample, re-runs the judge, and reports flag-flip rate and Cohen's kappa of
self-agreement (bar: >= 0.75).
"""

import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_judge import JUDGE_MODEL, RUBRIC_PROMPT, call_model, contexts_for  # noqa: E402

OUT = HERE / "retest.jsonl"
N = 50
SEED = 20261130


def main():
    key = os.environ["TOGETHER_API_KEY"]
    judge_rows = [json.loads(l) for l in (HERE / "judge.jsonl").read_text().splitlines()]
    rng = random.Random(SEED + 7)
    subset = rng.sample(judge_rows, N)

    contexts = contexts_for(subset)

    def rejudge(row):
        ctx = contexts[(row["dump"], row["uid"])]
        result = call_model(f"{RUBRIC_PROMPT}\n\n{ctx}\nJSON:", JUDGE_MODEL, key)
        return {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"], **result}

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=8) as pool:
        rejudged = list(pool.map(rejudge, subset))
    OUT.write_text("\n".join(json.dumps(r) for r in rejudged))
    errors = sum(1 for r in rejudged if r["verdict"] is None)
    print(f"re-judged {len(rejudged)} rows, {errors} errors -> {OUT}")


if __name__ == "__main__":
    main()
