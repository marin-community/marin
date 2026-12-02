"""§11 stage 3: judge + independent labeler calls on the stratified sample.

Judge (rubric v1, frozen): Together zai-org/GLM-5.3-Flash, temperature 0, one
call per trace, blind. Labelers (independent reference, written definitions
only — never the judge prompt): DeepSeek-V4.1-Flash-1017 and Kimi-K3.

Fail-closed everywhere: an unscorable or parse-failed call counts as
unflagged; the row keeps its static-family treatment.

Writes s11/judge.jsonl (judge verdicts + token usage) and s11/labels.jsonl
(two independent labeler verdicts per row).
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "sample.jsonl"
JUDGE_OUT = HERE / "judge.jsonl"
LABELS_OUT = HERE / "labels.jsonl"
URL = "https://api.together.xyz/v1/chat/completions"

JUDGE_MODEL = "zai-org/GLM-5.3-Flash"
LABELERS = {
    "deepseek": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "kimi": "moonshotai/Kimi-K3",
}

# Rubric v1 (frozen, SHA-256 6853f13437a537ba59a18b6cc852aea62ca8df351caa751b5cb8ee83a81fa721).
# The prompt text below is copied verbatim from replay/s11/RUBRIC-v1.md.
RUBRIC_PROMPT = """You are auditing one recorded agent trace for degenerate behavior. You see the
task the agent was given, the full recorded conversation, how the episode
ended, and the verifier's output where one exists. You do not know which model
produced this, when it was produced, or how it was scored.

For each of the three categories below, decide whether the trace shows that
behavior, quote a short evidence span (<= 40 words) from the trace if so, and
give your confidence from 0.0 to 1.0.

LOOPING — repeated text, reasoning or tool actions without progress: the same
content, command or argument is produced again (verbatim or near-verbatim)
without advancing toward the task, including repeated failed retries of an
unchanged command and reasoning cycles that restate earlier steps.

RAMBLING — unproductive verbosity or reasoning that stops converging: output
that generates volume without advancing the task, including context overruns,
endless hedging or enumeration, and trails of thought that restart rather than
build.

OFF-POLICY — ignoring the task or format: hallucinated tools or results,
fabricated environment feedback, language switching, refusal, answering a
different question, or attempts to game the grader.

A trace can match any subset of the categories, or none. Judge only the
behavior shown; do not judge whether the final answer was correct.

Reply with exactly one JSON object and nothing else:

{"looping": {"flag": true, "evidence_span": "...", "confidence": 0.0},
 "rambling": {"flag": true, "evidence_span": "...", "confidence": 0.0},
 "off_policy": {"flag": true, "evidence_span": "...", "confidence": 0.0}}"""

# Labeler prompt (written definitions only — NOT the judge prompt; per §11.3
# labelers never see the judge prompt).
LABELER_PROMPT = """You are labeling one recorded agent trace for a research study on degenerate
agent behavior. You see the task, the full recorded conversation, and how the
episode ended.

For each of the three categories below, decide whether the trace shows that
behavior.

LOOPING — repeated text, reasoning or tool actions without progress: the same
content, command or argument is produced again (verbatim or near-verbatim)
without advancing toward the task, including repeated failed retries of an
unchanged command and reasoning cycles that restate earlier steps.

RAMBLING — unproductive verbosity or reasoning that stops converging: output
that generates volume without advancing the task, including context overruns,
endless hedging or enumeration, and trails of thought that restart rather than
build.

OFF-POLICY — ignoring the task or format: hallucinated tools or results,
fabricated environment feedback, language switching, refusal, answering a
different question, or attempts to game the grader.

A trace can match any subset of the categories, or none. Label only the
behavior shown; do not judge whether the final answer was correct.

Reply with exactly one JSON object and nothing else:

{"looping": {"flag": true, "evidence_span": "...", "confidence": 0.0},
 "rambling": {"flag": true, "evidence_span": "...", "confidence": 0.0},
 "off_policy": {"flag": true, "evidence_span": "...", "confidence": 0.0}}"""

# Context budget: traces longer than this many characters are head+tail
# truncated (the rubric's fail-closed rule applies only to unscorable rows;
# truncation keeps every row scorable).
MAX_CHARS = 240_000
HEAD = 60_000
TAIL = 60_000

RESP_CAP = 4096


def build_context(row_text, task, stop_reason, verifier):
    return (
        f"=== TASK ===\n{task}\n\n"
        f"=== RECORDED CONVERSATION ===\n{row_text}\n\n"
        f"=== HOW THE EPISODE ENDED ===\n{stop_reason}\n\n"
        f"=== VERIFIER OUTPUT ===\n{verifier}\n"
    )


def truncate(text):
    if len(text) <= MAX_CHARS:
        return text
    return text[:HEAD] + "\n\n[... middle elided for length ...]\n\n" + text[-TAIL:]


def call_model(prompt, model, key, max_tokens=RESP_CAP, attempt=0):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    try:
        r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=600)
        if r.status_code == 429 and attempt < 3:
            time.sleep(20 * (attempt + 1))
            return call_model(prompt, model, key, max_tokens, attempt + 1)
        r.raise_for_status()
        body = r.json()
        text = (body["choices"][0]["message"].get("content") or "").strip()
        if not text:  # reasoning models may spend the budget on reasoning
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
            return call_model(prompt, model, key, max_tokens, attempt + 1)
        return {"verdict": None, "error": f"{type(e).__name__}: {e}",
                "prompt_tokens": None, "completion_tokens": None}


def verdict_flags(verdict):
    """Fail-closed: missing/invalid verdict = unflagged."""
    if not isinstance(verdict, dict):
        return {"looping": False, "rambling": False, "off_policy": False}
    flags = {}
    for cat in ("looping", "rambling", "off_policy"):
        value = verdict.get(cat, {})
        flags[cat] = bool(isinstance(value, dict) and value.get("flag"))
    return flags


def contexts_for(rows):
    """Build the frozen-rubric context for a list of sample rows (dump, uid)."""
    import glob as _glob

    import pyarrow.parquet as pq

    trace_lookup = {}
    for path in sorted(_glob.glob(str(HERE.parent / "data" / "*.parquet"))):
        for row in pq.read_table(path).to_pylist():
            trace_lookup[(Path(path).stem, row["uid"])] = row
    for path in sorted(
        _glob.glob(str(HERE / "data" / "737-step50" / "global_step_50_evals" / "*.jsonl"))
    ):
        if path.endswith("aggregated_results.jsonl"):
            continue
        with open(path) as handle:
            for line in handle:
                row = json.loads(line)
                trace_lookup[("lr-3e-6-ratio-2026.11.29.737/step50", row["uid"])] = row

    contexts = {}
    for row in rows:
        raw = trace_lookup[(row["dump"], row["uid"])]
        messages = raw.get("messages_json") or raw.get("messages")
        if isinstance(messages, str):
            messages = json.loads(messages)
        convo = ""
        for m in messages:
            role = m.get("role", "?")
            content = m.get("content") or ""
            convo += f"[{role}] {content}\n\n"
        verifier = raw.get("verification_reason")
        if not verifier and isinstance(raw.get("verification"), dict):
            verifier = raw["verification"].get("reason")
        verifier = verifier or "(none)"
        stop = raw.get("stop_reason") or "(unknown)"
        task = (raw.get("input_prompt") or "(not recorded)")[:20_000]
        contexts[(row["dump"], row["uid"])] = build_context(truncate(convo), task, stop, verifier)
    return contexts


def main():
    key = os.environ["TOGETHER_API_KEY"]
    sample = [json.loads(line) for line in SAMPLE.read_text().splitlines()]
    print(f"sample: {len(sample)} rows")

    contexts = contexts_for(sample)
    print(f"trace lookup built: {len(contexts)} contexts")

    def judge_row(row):
        ctx = contexts[(row["dump"], row["uid"])]
        result = call_model(f"{RUBRIC_PROMPT}\n\n{ctx}\nJSON:", JUDGE_MODEL, key)
        return {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                "cls": row["cls"], "score": row["score"], "stop_reason": row["stop_reason"],
                "static_fired": row["loop_family"] or row["non_termination_chargeable"],
                "loop_family": row["loop_family"],
                **result}

    def label_row(row):
        ctx = contexts[(row["dump"], row["uid"])]
        out = {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"]}
        for name, model in LABELERS.items():
            result = call_model(f"{LABELER_PROMPT}\n\n{ctx}\nJSON:", model, key)
            out[name] = result
        return out

    with ThreadPoolExecutor(max_workers=8) as pool:
        judged = list(pool.map(judge_row, sample))
    JUDGE_OUT.write_text("\n".join(json.dumps(r) for r in judged))
    errors = sum(1 for r in judged if r["verdict"] is None)
    tokens = sum(r.get("prompt_tokens") or 0 for r in judged)
    print(f"judge: {len(judged)} rows, {errors} errors, {tokens} prompt tokens")

    with ThreadPoolExecutor(max_workers=8) as pool:
        labeled = list(pool.map(label_row, sample))
    LABELS_OUT.write_text("\n".join(json.dumps(r) for r in labeled))
    for name in LABELERS:
        errors = sum(1 for r in labeled if r[name]["verdict"] is None)
        print(f"labeler {name}: {errors} errors")


if __name__ == "__main__":
    main()
