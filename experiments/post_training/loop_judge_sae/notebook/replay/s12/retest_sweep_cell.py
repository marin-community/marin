"""§12 stage 7c: test-retest for sweep cells (50 seeded DEV rows, fresh calls).

Usage: retest_sweep_cell.py <RUBRIC>:<model_key>.<point> [...]

Re-judges a seeded 50-row subset with the cell's own (rubric, model, sampling
point), reporting flips + self-agreement kappa (bar >= 0.75, the same protocol
as retest_arm.py; kappa on L+R cells only, matching score_arms' basis). Uses
run_sweep's SWEEP registry and sampling bridge so the retest runs at exactly
the cell's card sampling (top_p/top_k/presence_penalty/effort/thinking).
Contexts are outcome-visible (the sweep cells' basis). Retries run at the SAME
sampling — no effort fallback, which would break sampling fidelity.

Coordinator ruling 2d7b3922: retest R2L:glm53flash.low plus any other cell
within one failing metric of the bar.
"""

import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import run_sweep
from ledger import record

HERE = Path(__file__).resolve().parent
SEED = 20261130
LR = ("looping", "rambling")


def fl(v, c):
    return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))


def retest_cell(rubric: str, model_key: str, point_key: str) -> dict:
    point = next(p for p in run_sweep.SWEEP[model_key]["points"] if p["key"] == point_key)
    stem = f"{rubric}_{model_key}-{point_key}"
    cell_path = HERE / f"sweep_{stem}_dev.jsonl"
    rows = [json.loads(l) for l in cell_path.read_text().splitlines()]
    if not rows:
        raise SystemExit(f"no rows in {cell_path}")

    endpoint = run_sweep.endpoint_env(run_sweep.SWEEP[model_key]["endpoints"])
    if endpoint is None:
        raise SystemExit(f"endpoint not ready for {model_key} (env not set)")

    from verifyit.modes.grade_judge import API_KEY_ENV, BASE_URL_ENV, judge_reply
    from verifyit.spec import JudgeSamplingParams, JudgeSpec

    os.environ[BASE_URL_ENV] = endpoint[0]
    os.environ[API_KEY_ENV] = endpoint[1]

    # Arm the bridge with this point's sampling (same as run_point).
    run_sweep._current_point.clear()
    run_sweep._current_point.update(point)

    spec = JudgeSpec(
        rubric="checklist",
        criteria=("trace verdict",),  # inert contract filler; transport-only use
        model=point["model"],
        sampling=JudgeSamplingParams(temperature=point["temperature"]),
        reasoning_effort=point.get("reasoning_effort") or "",
        max_completion_tokens=16384,
        request_timeout=600.0,
        transport_attempts=6,
        transport_budget=1800.0,
        parse_attempts=2,
    )

    rng = random.Random(SEED + sum(ord(ch) for ch in f"{model_key}.{point_key}.{rubric}"))
    subset = rng.sample(rows, min(50, len(rows)))
    prompt_text = run_sweep.rubric_prompt(rubric)

    contexts = {}
    for row in subset:
        raw = run_sweep.load_trace(row["dump"], row["uid"])
        contexts[(row["dump"], row["uid"])] = run_sweep.build_context(raw, include_outcome=True)

    def call(row):
        messages = []
        if point.get("think_tag"):
            messages.append({"role": "system", "content": "<|think|>"})
        messages.append({"role": "user", "content": f"{prompt_text}\n\n{contexts[(row['dump'], row['uid'])]}\nJSON:"})
        t0 = time.time()
        reply = judge_reply(spec, messages)
        return {"verdict": run_sweep.parse_verdict(reply.text),
                "prompt_tokens": (reply.detail.get("usage") or {}).get("prompt_tokens"),
                "completion_tokens": (reply.detail.get("usage") or {}).get("completion_tokens"),
                "latency_s": round(time.time() - t0, 2)}

    def one(row):
        try:
            result = call(row)
            if result["verdict"] is None:  # one same-sampling retry on fail-closed
                result = call(row)
            return {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"], **result}
        except Exception as error:  # fail-closed per the pre-registered rule
            return {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                    "verdict": None, "error": f"{type(error).__name__}: {error}",
                    "prompt_tokens": None, "completion_tokens": None, "latency_s": None}

    with ThreadPoolExecutor(max_workers=8) as pool:
        rejudged = list(pool.map(one, subset))
    out_path = HERE / f"retest_sweep_{stem}.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in rejudged))

    jmap = {(r["dump"], r["uid"]): r for r in rows}
    ja, ra, flips = [], [], 0
    for r in rejudged:
        first = jmap.get((r["dump"], r["uid"]))
        if first is None or first["verdict"] is None or r["verdict"] is None:
            continue
        for c in LR:
            a, b = fl(first["verdict"], c), fl(r["verdict"], c)
            ja.append(a)
            ra.append(b)
            flips += a != b
    n = len(ja)
    po = sum(x == y for x, y in zip(ja, ra)) / n if n else float("nan")
    pa, pb = (sum(ja) / n, sum(ra) / n) if n else (0, 0)
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = 1.0 if pe == 1 and po == 1 else ((po - pe) / (1 - pe) if pe < 1 else 0.0)

    ptoks = sum(r.get("prompt_tokens") or 0 for r in rejudged)
    record(f"12_retest_sweep_{stem}", ptoks, 0, len(rejudged),
           f"sweep cell {rubric}:{model_key}.{point_key} 50-row retest")
    return {"cell": f"{rubric}:{model_key}.{point_key}", "n_scored": len(rejudged),
            "fail_closed": sum(1 for r in rejudged if r["verdict"] is None),
            "n_pairs": n, "flips": flips, "flips_rate": round(flips / n, 3) if n else None,
            "agreement": round(po, 3), "kappa": round(kappa, 3),
            "kappa_pass": bool(kappa >= 0.75)}


def main():
    cells = []
    for arg in sys.argv[1:]:
        rubric, rest = arg.split(":", 1)
        model_key, point_key = rest.rsplit(".", 1)
        cells.append((rubric, model_key, point_key))
    if not cells:
        raise SystemExit("usage: retest_sweep_cell.py <RUBRIC>:<model_key>.<point> [...]")
    results = []
    for rubric, model_key, point_key in cells:
        res = retest_cell(rubric, model_key, point_key)
        print(json.dumps(res), flush=True)
        results.append(res)
    (HERE / "retest_sweep_summary.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
