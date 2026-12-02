"""§12.12 port: the temperature-0 hand-rolled callers replaced by verifyit.

Per the coordinator DIRECTIVE (2026-12-01, user ruling): judges must run on
each model's endpoint-default sampling (not temperature 0), and §12 must use
Marin's existing judge machinery. This module drives

    verifyit.modes.grade_judge.judge_reply(spec, messages)

with a JudgeSpec per (arm, judge model):

- rubric: none of the five verifyit rubrics fits the frozen §12 verdict JSON
  (three nested category objects), so the lane's JSON parsing stays here and
  judge_reply is used as the transport — exactly the "one call, raw completed
  text" primitive it exposes. The frozen RUBRIC-<arm>.md prompt text is the
  user message; no verifyit prompt template is injected.
- sampling=JudgeSamplingParams()  (empty -> temperature None -> endpoint defaults)
- reasoning_effort: per model (GLM judges "low"; "" elsewhere unless set)
- transport: judge_reply builds its client from VERIFYIT_JUDGE_BASE_URL /
  VERIFYIT_JUDGE_API_KEY (spec.model supplies the model), the same env
  fallback rolloutengine.grading uses. base_url defaults to the MICRO210_JUDGE
  Together endpoint and the key is the same GSM-bound Together credential —
  but NOT MICRO210_JUDGE's temperature 0.
- retry semantics: judge_reply raises GradingInfraError on incomplete/refused
  replies after the spec's transport attempts; the runner records the row
  fail-closed with the error, matching the pre-registered fail-closed rule.

Budgets monitor, never block (user ruling 2026-12-01): the ledger tracks
cumulative spend and every report carries it.

IMPORTANT: run from the MAIN marin checkout (~/Documents/marin) — the current
verifyit (JudgeSamplingParams era) is required; the loop-detector-family
worktree's lib/verifyit is older than this API.

Usage: run_defaults_arm.py <arm> <judge_key> [--smoke N]
"""

import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ledger import record, remaining  # noqa: E402
from trace_context import build_context, load_trace  # noqa: E402

from verifyit.modes.grade_judge import API_KEY_ENV, BASE_URL_ENV, judge_reply  # noqa: E402
from verifyit.spec import JudgeSamplingParams, JudgeSpec  # noqa: E402

SAMPLE = HERE.parent / "s11" / "sample.jsonl"
SPLIT = HERE / "split.jsonl"

# MICRO210_JUDGE transport (judge_config.py), temperature deliberately dropped.
BASE_URL = "https://api.together.ai/v1"

# Judge models for §12.4 (servability probed 2026-12-01 on this key).
JUDGES = {
    "glm53flash": {"model": "zai-org/GLM-5.3-Flash", "reasoning_effort": "low"},
    "glm53full": {"model": "zai-org/GLM-5.3", "reasoning_effort": "low"},
    "deepseekv41": {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "reasoning_effort": ""},  # label-family-confounded
}


def ensure_env():
    """judge_reply resolves its client from the env: set the fallbacks it needs."""
    os.environ.setdefault(BASE_URL_ENV, BASE_URL)
    if not os.environ.get(API_KEY_ENV, "").strip():
        raise SystemExit(f"set {API_KEY_ENV} to the GSM Together credential binding")


def spec_for(model: str, reasoning_effort: str) -> JudgeSpec:
    # rubric="checklist" with one inert criterion: judge_reply is used purely as
    # the transport (our frozen rubric prompt is the user message), but the
    # contract validator requires a well-formed spec, and the default
    # "reference" rubric rejects empty references. One non-empty criterion
    # satisfies the checklist contract without injecting any verifyit prompt.
    return JudgeSpec(
        rubric="checklist",
        criteria=("trace verdict",),
        model=model,
        sampling=JudgeSamplingParams(),  # empty -> endpoint-default sampling
        reasoning_effort=reasoning_effort,
        max_completion_tokens=8192,
        request_timeout=600.0,
        transport_attempts=6,
        transport_budget=1800.0,
        parse_attempts=2,
    )


def parse_verdict(text: str) -> dict | None:
    """The lane's frozen-rubric JSON verdict parse (fail-closed on any failure)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def rubric_prompt(arm: str) -> str:
    text = (HERE / f"RUBRIC-{arm}.md").read_text()
    match = re.search(r"```\n(.*?)\n```", text, re.DOTALL)
    if not match:
        raise ValueError(f"no prompt fence in RUBRIC-{arm}.md")
    return match.group(1)


def run_arm(arm: str, judge_key: str, out_path: Path, smoke: int = 0) -> None:
    ensure_env()
    judge = JUDGES[judge_key]
    spec = spec_for(judge["model"], judge["reasoning_effort"])
    prompt_text = rubric_prompt(arm)
    arm_hash = hashlib.sha256((HERE / f"RUBRIC-{arm}.md").read_bytes()).hexdigest()

    split = {(r["dump"], r["uid"]): r["split"] for r in
             (json.loads(l) for l in SPLIT.read_text().splitlines())}
    sample = [json.loads(l) for l in SAMPLE.read_text().splitlines()]
    dev = [r for r in sample if split.get((r["dump"], r["uid"])) == "DEV"]
    if smoke:
        dev = dev[:smoke]
    print(f"defaults arm {arm} x {judge_key} ({judge['model']}): {len(dev)} DEV rows, "
          f"endpoint-default sampling, rubric {arm_hash[:16]}")

    blind = arm == "R4"  # per-arm basis: R4 is the only outcome-blind arm
    contexts = {}
    for row in dev:
        raw = load_trace(row["dump"], row["uid"])
        contexts[(row["dump"], row["uid"])] = build_context(raw, include_outcome=not blind)

    def one(row):
        ctx = contexts[(row["dump"], row["uid"])]
        messages = [{"role": "user", "content": f"{prompt_text}\n\n{ctx}\nJSON:"}]
        t0 = time.time()
        base = {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                "cls": row["cls"], "score": row["score"], "stop_reason": row["stop_reason"],
                "arm": f"{arm}:{judge_key}", "rubric_sha256": arm_hash,
                "judge_model": judge["model"], "sampling": "endpoint_defaults"}
        try:
            reply = judge_reply(spec, messages)
            verdict = parse_verdict(reply.text)
            usage = reply.detail.get("usage") or {}
            return {**base, "verdict": verdict,
                    "reply_text": None if verdict else reply.text[:500],
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "latency_s": round(time.time() - t0, 2)}
        except Exception as error:  # fail-closed per the pre-registered rule
            return {**base, "verdict": None, "error": f"{type(error).__name__}: {error}",
                    "prompt_tokens": None, "completion_tokens": None,
                    "latency_s": round(time.time() - t0, 2)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows_out = list(pool.map(one, dev))

    out_path.write_text("\n".join(json.dumps(r) for r in rows_out))
    errors = sum(1 for r in rows_out if r["verdict"] is None)
    ptoks = sum(r.get("prompt_tokens") or 0 for r in rows_out)
    lat = sorted(r["latency_s"] for r in rows_out)
    print(f"defaults arm {arm} x {judge_key}: {errors} fail-closed, {ptoks:,} prompt tokens, "
          f"latency p50 {lat[len(lat)//2]:.1f}s -> {out_path.name}")
    stage = f"12_defaults_{arm}_{judge_key}_dev" + ("_smoke" if smoke else "")
    ledger = record(stage, ptoks, 0, len(rows_out),
                    f"endpoint-default sampling; rubric {arm_hash[:16]}; judge {judge['model']}")
    print(f"ledger (tracking): {ledger['total_prompt_tokens']:,} cumulative "
          f"(was {150_000_000:,} projection reference; remaining-vs-that {remaining():,})")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="§12.12 defaults rerun via verifyit")
    parser.add_argument("arm")
    parser.add_argument("judge_key", choices=sorted(JUDGES))
    parser.add_argument("--smoke", type=int, default=0, help="run only the first N DEV rows")
    args = parser.parse_args()

    suffix = f"_smoke{args.smoke}" if args.smoke else ""
    out = HERE / f"defaults_{args.arm}_{args.judge_key}_dev{suffix}.jsonl"
    run_arm(args.arm, args.judge_key, out, smoke=args.smoke)


if __name__ == "__main__":
    main()
