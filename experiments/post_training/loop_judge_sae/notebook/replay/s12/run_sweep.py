"""§12.13 model sweep: judge-model candidates at card-recommended sampling.

Coordinator directive (2026-12-01, user-approved model sweep): run each model at
the model card's recommended sampling, through JudgeSpec. JudgeSamplingParams
carries only temperature today (#12585 open), so until it lands this runner
injects the card's top_p/top_k/presence_penalty per request via a lane-local
bridge on verifyit's transport and RECORDS the exact sent sampling per call.

Sweep set (two points per model: card default with reasoning on, plus one
lower-effort or precise variant):
  1. zai-org/GLM-5.3-Flash (Together): temp 1.0, top_p 0.95, reasoning_effort default (max).
  2. glm-5.3 via the Ortet relay (http://127.0.0.1:18020/v1, Mac-local): temp 1.0, top_p 0.95.
  3. nvidia/NVIDIA-Nemotron-3.5-Super-VL (Together, 120B-A12B): text temp 1.0, top_p 0.95,
     enable_thinking on; plus a medium_effort variant.
  4. deepseek-ai/DeepSeek-V4.1-Flash-1017 (Together): temp 1.0, top_p 1.0. CONFOUNDED
     control (it labeled §11) — cannot win selection.
  5. google/gemma-4-26B-A4B-it: temp 1.0, top_p 0.95, top_k 64, thinking via <|think|> in
     the system prompt. Not serverless -> SELF-HOST on cw-rno2a.
  6. Qwen/Qwen3.6-35B-A3B: thinking/general temp 1.0, top_p 0.95, top_k 20,
     presence_penalty 1.5; plus the precise variant temp 0.6. SELF-HOST on cw-rno2a.

Dropped: GLM-5.3 full via Together, gpt-oss-120b/20b, Kimi-K2.6.

Rubrics: R2L and R8 (off-policy amendment: R2L = R2 minus OFF-POLICY; R8 =
R0-minus-off-policy is the two-category control; the R0/R2 cells already
measured stay in the record). DEV split only. TEST fires once only (§12.6).

Budgets monitor, never block (user ruling 2026-12-01): cumulative spend is
recorded per stage in the ledger and reported in every update.
"""

import hashlib
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ledger import record  # noqa: E402
from run_defaults_arm import parse_verdict, rubric_prompt  # noqa: E402
from trace_context import build_context, load_trace  # noqa: E402

SAMPLE = HERE.parent / "s11" / "sample.jsonl"
SPLIT = HERE / "split.jsonl"

# Per-request sampling injected by the lane-local bridge (recorded per call).
# reasoning_effort: "" omits the parameter (endpoint/model default).
SWEEP = {
    "glm53flash": {
        "endpoints": {"kind": "together"},
        "points": [
            {"key": "card", "model": "zai-org/GLM-5.3-Flash", "temperature": 1.0, "top_p": 0.95,
             "reasoning_effort": "", "note": "card default; reasoning effort default (max)"},
            {"key": "low", "model": "zai-org/GLM-5.3-Flash", "temperature": 1.0, "top_p": 0.95,
             "reasoning_effort": "low", "note": "lower-effort variant at card sampling "
             "(distinct from the §12.12 defaults arms, which omitted top_p)"},
        ],
    },
    "glm53relay": {
        "endpoints": {"kind": "relay"},
        "points": [
            {"key": "card", "model": "glm-5.3", "temperature": 1.0, "top_p": 0.95,
             "reasoning_effort": "", "note": "Ortet relay, Mac-local; default effort (max)"},
            {"key": "low", "model": "glm-5.3", "temperature": 1.0, "top_p": 0.95,
             "reasoning_effort": "low", "note": "Ortet relay, lowest effort (verified: 0 reasoning tokens vs 40 default)"},
        ],
    },
    "nemotron": {
        "endpoints": {"kind": "together"},
        "points": [
            {"key": "thinking", "model": "nvidia/NVIDIA-Nemotron-3.5-Super-VL", "temperature": 1.0, "top_p": 0.95,
             "reasoning_effort": "", "enable_thinking": True, "note": "text temp; thinking on"},
            {"key": "medium", "model": "nvidia/NVIDIA-Nemotron-3.5-Super-VL", "temperature": 1.0, "top_p": 0.95,
             "reasoning_effort": "medium", "enable_thinking": True, "note": "medium effort variant"},
        ],
    },
    "deepseek": {
        "endpoints": {"kind": "together"},
        "points": [
            {"key": "low", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "temperature": 1.0, "top_p": 1.0,
             "reasoning_effort": "low", "note": "CONFOUNDED control (labeled §11): lowest effort"},
            {"key": "card", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "temperature": 1.0, "top_p": 1.0,
             "reasoning_effort": "", "note": "CONFOUNDED control: default effort (100)"},
        ],
    },
    "gemma": {
        "endpoints": {"kind": "selfhost", "port_hint": "gemma"},
        "points": [
            {"key": "card", "model": "google/gemma-4-26B-A4B-it", "temperature": 1.0, "top_p": 0.95, "top_k": 64,
             "reasoning_effort": "", "think_tag": True,
             "note": "thinking ON via <|think|> system prompt; self-hosted single H100 (cw-rno2a)"},
            {"key": "nothink", "model": "google/gemma-4-26B-A4B-it", "temperature": 1.0, "top_p": 0.95, "top_k": 64,
             "reasoning_effort": "", "think_tag": False,
             "note": "thinking OFF (no <|think|> in system prompt); card sampling held constant"},
        ],
    },
    "qwen36": {
        "endpoints": {"kind": "selfhost", "port_hint": "qwen"},
        "points": [
            {"key": "general", "model": "Qwen/Qwen3.6-35B-A3B", "temperature": 1.0, "top_p": 0.95, "top_k": 20,
             "presence_penalty": 1.5, "reasoning_effort": "",
             "note": "thinking/general; self-hosted single H100 (cw-rno2a)"},
            {"key": "precise", "model": "Qwen/Qwen3.6-35B-A3B", "temperature": 0.6, "top_p": 0.95, "top_k": 20,
             "reasoning_effort": "",
             "note": "thinking/precise-coding variant; self-hosted single H100 (cw-rno2a)"},
            {"key": "nothink", "model": "Qwen/Qwen3.6-35B-A3B", "temperature": 1.0, "top_p": 0.95, "top_k": 20,
             "presence_penalty": 1.5, "reasoning_effort": "", "enable_thinking": False,
             "note": "thinking OFF via chat_template_kwargs; lowest-effort point"},
        ],
    },
}

# --- Lane-local sampling bridge (#12585 open: JudgeSamplingParams carries only temperature).
#
# verifyit's _chat_result builds the request dict (model/messages/max_completion_tokens/
# temperature/reasoning_effort) and hands it to _judge_transport, which calls the
# module-global _chat_completion(client, timeout=..., **request). We patch that symbol
# to (a) inject the card's top_p/top_k/presence_penalty/enable_thinking and (b) record
# the exact sent sampling per call. All rows of one point share the sampling, and points
# run sequentially, so a module-level current-sampling holder is race-free. Temperature
# flows through JudgeSamplingParams itself (supported today); the bridge never repeats it.

import threading  # noqa: E402

import verifyit.modes.grade_judge as _gj  # noqa: E402

_orig_chat_completion = _gj._chat_completion
_current_point: dict = {}
_sent_log: list = []
_bridge_lock = threading.Lock()


def _patched_chat_completion(client, **options):
    if not _current_point:
        raise RuntimeError("sampling bridge not armed: run_point/judge_split must set _current_point "
                           "before any judge call (unarmed calls would run at endpoint-default sampling)")
    injected = {k: v for k, v in _current_point.items()
                if k in ("top_p", "presence_penalty") and v is not None}
    extra = dict(options.get("extra_body") or {})
    # top_k is not a standard OpenAI chat param (the SDK drops unknown kwargs);
    # it rides in extra_body like chat_template_kwargs does.
    if _current_point.get("top_k") is not None:
        extra["top_k"] = _current_point["top_k"]
    if _current_point.get("enable_thinking") is not None:
        extra["chat_template_kwargs"] = {**extra.get("chat_template_kwargs", {}),
                                         "enable_thinking": _current_point["enable_thinking"]}
    if extra:
        options["extra_body"] = extra
    options.update(injected)
    with _bridge_lock:
        _sent_log.append({"model": options.get("model"),
                          "temperature": options.get("temperature"),
                          "top_p": options.get("top_p"),
                          "top_k": (options.get("extra_body") or {}).get("top_k"),
                          "presence_penalty": options.get("presence_penalty"),
                          "reasoning_effort": options.get("reasoning_effort"),
                          "extra_body": options.get("extra_body")})
    return _orig_chat_completion(client, **options)


_gj._chat_completion = _patched_chat_completion


def sent_sampling_summary():
    """The distinct sent-sampling records (deduplicated) for this process."""
    seen, out = set(), []
    for entry in _sent_log:
        key = json.dumps(entry, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(entry)
    return out


# --- Endpoints ---

import os  # noqa: E402

TOGETHER_BASE_URL = "https://api.together.ai/v1"
RELAY_BASE_URL = "http://127.0.0.1:18020/v1"


def endpoint_env(family):
    """(base_url, api_key) for an endpoint family; None if not ready yet."""
    if family["kind"] == "together":
        key = os.environ.get("TOGETHER_API_KEY", "").strip()
        return (TOGETHER_BASE_URL, key) if key else None
    if family["kind"] == "relay":
        key = os.environ.get("GLM_BULK_TOKEN", "").strip()
        return (RELAY_BASE_URL, key) if key else None
    if family["kind"] == "selfhost":
        # The self-host endpoints register Iris capability URLs; the runner reads them
        # from SWEEP_<PORT_HINT>_BASE_URL / SWEEP_<PORT_HINT>_API_KEY (set by the operator
        # once the serving job is up). Not ready until then.
        hint = family["port_hint"].upper()
        base = os.environ.get(f"SWEEP_{hint}_BASE_URL", "").strip()
        key = os.environ.get(f"SWEEP_{hint}_API_KEY", "").strip()
        return (base, key or "unused") if base else None
    raise ValueError(f"unknown endpoint kind {family['kind']}")


def run_point(model_key, point, rubrics, smoke=0, out_tag=None):
    """One (model, sampling-point) cell across the rubric set; returns rows written."""
    from verifyit.modes.grade_judge import API_KEY_ENV, BASE_URL_ENV, judge_reply
    from verifyit.spec import JudgeSamplingParams, JudgeSpec

    family = SWEEP[model_key]["endpoints"]
    endpoint = endpoint_env(family)
    if endpoint is None:
        print(f"skip {model_key}/{point['key']}: endpoint not ready (env not set)")
        return []

    os.environ[BASE_URL_ENV] = endpoint[0]
    os.environ[API_KEY_ENV] = endpoint[1]

    # Arm the bridge with this point's sampling (top_p/top_k/presence_penalty/
    # enable_thinking injection + per-call sent-sampling record). Temperature
    # and reasoning_effort flow natively through JudgeSpec.
    _current_point.clear()
    _current_point.update(point)

    spec = JudgeSpec(
        rubric="checklist",
        criteria=("trace verdict",),  # inert contract filler; transport-only use
        model=point["model"],
        sampling=JudgeSamplingParams(temperature=point["temperature"]),
        reasoning_effort=point.get("reasoning_effort") or "",
        # card-default effort/thinking points need the headroom the GEPA runs
        # validated (3-9 fail-closed/run at 16384 vs effort-low's 8192)
        max_completion_tokens=16384,
        request_timeout=600.0,
        transport_attempts=6,
        transport_budget=1800.0,
        parse_attempts=2,
    )

    split = {(r["dump"], r["uid"]): r["split"] for r in
             (json.loads(l) for l in SPLIT.read_text().splitlines())}
    sample = [json.loads(l) for l in SAMPLE.read_text().splitlines()]
    dev = [r for r in sample if split.get((r["dump"], r["uid"])) == "DEV"]
    if smoke:
        dev = dev[:smoke]

    all_rows = []
    for rubric in rubrics:
        prompt_text = rubric_prompt(rubric)
        arm_hash = hashlib.sha256((HERE / f"RUBRIC-{rubric}.md").read_bytes()).hexdigest()
        tag = out_tag or f"{model_key}.{point['key']}"
        print(f"sweep {rubric} x {tag} ({point['model']}): {len(dev)} DEV rows, "
              f"temp={point['temperature']} top_p={point.get('top_p')} top_k={point.get('top_k')} "
              f"pp={point.get('presence_penalty')} effort={point.get('reasoning_effort')!r} "
              f"think={point.get('enable_thinking')}")

        contexts = {}
        for row in dev:
            raw = load_trace(row["dump"], row["uid"])
            contexts[(row["dump"], row["uid"])] = build_context(raw, include_outcome=True)

        def one(row):
            ctx = contexts[(row["dump"], row["uid"])]
            messages = []
            if point.get("think_tag"):
                messages.append({"role": "system", "content": "<|think|>"})
            messages.append({"role": "user", "content": f"{prompt_text}\n\n{ctx}\nJSON:"})
            t0 = time.time()
            base = {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                    "cls": row["cls"], "score": row["score"], "stop_reason": row["stop_reason"],
                    "arm": f"{rubric}:{tag}", "rubric_sha256": arm_hash,
                    "judge_model": point["model"], "sampling": f"card:{point['key']}"}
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
                return {**base, "verdict": None,
                        "error": f"{type(error).__name__}: {error}",
                        "prompt_tokens": None, "completion_tokens": None,
                        "latency_s": round(time.time() - t0, 2)}

        with ThreadPoolExecutor(max_workers=8) as pool:
            rows_out = list(pool.map(one, dev))
        all_rows += rows_out
        out_path = HERE / f"sweep_{rubric}_{model_key}-{point['key']}_dev.jsonl"
        out_path.write_text("\n".join(json.dumps(r) for r in rows_out))
        errors = sum(1 for r in rows_out if r["verdict"] is None)
        ptoks = sum(r.get("prompt_tokens") or 0 for r in rows_out)
        lat = sorted(r["latency_s"] for r in rows_out)
        print(f"  -> {out_path.name}: {errors} fail-closed, {ptoks:,} prompt tokens, "
              f"latency p50 {lat[len(lat)//2]:.1f}s")
        record(f"12_sweep_{model_key}_{point['key']}_{rubric}_dev", ptoks, 0, len(rows_out),
               f"model sweep {model_key}/{point['key']} rubric {rubric}; card sampling "
               f"temp={point['temperature']} top_p={point.get('top_p')} top_k={point.get('top_k')} "
               f"pp={point.get('presence_penalty')} effort={point.get('reasoning_effort')!r} think={point.get('enable_thinking')}")

    for entry in sent_sampling_summary():
        print(f"  sent sampling: {json.dumps(entry, sort_keys=True)}")
    return all_rows


def main():
    import argparse

    parser = argparse.ArgumentParser(description="§12.13 model sweep at card sampling")
    parser.add_argument("models", nargs="*", help="model keys to run (default: all with ready endpoints)")
    parser.add_argument("--rubrics", default="R2L,R8", help="rubric set (default: R2L,R8 — R2-minus-off-policy + the two-category control; per the off-policy amendment)")
    parser.add_argument("--smoke", type=int, default=0, help="run only the first N DEV rows (per point)")
    args = parser.parse_args()

    rubrics = [r.strip() for r in args.rubrics.split(",") if r.strip()]
    keys = args.models or list(SWEEP)
    for model_key in keys:
        if model_key not in SWEEP:
            raise SystemExit(f"unknown model key {model_key!r}; choices: {sorted(SWEEP)}")
        for point in SWEEP[model_key]["points"]:
            run_point(model_key, point, rubrics, smoke=args.smoke)


if __name__ == "__main__":
    main()


