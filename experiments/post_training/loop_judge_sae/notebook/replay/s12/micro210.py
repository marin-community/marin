"""Micro210 pass-corpus label growth (coordinator directive 49df8ea183b4).

Grows the false-flag fit set for the §12.18 SAE post-filter: the real
bottleneck is label count (6-14 DEV positives), not dimensionality. Corpus:
the two private open-athena Micro210 HF trace repos (fetched 2026-12-01).
Deduped by uid (the repos carry byte-identical duplicate rows - verified).

  micro210.py prep        # dedup pass rows, write OPT/VAL split (task-level, seed), serialize
  micro210.py judge       # R2 x glm53flash/low over pass rows via the 12.13 sweep bridge
  micro210.py label       # 11.7 labeler pair on every judge-flagged pass row (both corpora)
  micro210.py adjudicate  # codex read-only on labeler disagreements (cap 30, seeded)

Row keys: (dump, uid), dump in {micro210-744, micro210-735}. Every row is a
passing trace by construction (score_scalar == 1.0), so all carry stratum 'd'
for the pass-FF metric.

Split-first discipline: the OPT/VAL assignment is written before any judge
verdict is seen (task-level 60/40, seeded 20261202, mirroring gepa.py
write_split; the DEV split and TEST are untouched).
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

MICRO_DATA = HERE.parent / "data_micro210"
SPLIT_SEED = 20261202

REPOS = {
    "micro210-744": "mochi-rl-744-shape1-micro210-traces",
    "micro210-735": "mochi-rl-735-unshaped-micro210-traces",
}

PASS_ROWS = HERE / "micro210_pass_rows.jsonl"      # deduped pass rows
GROWTH_SPLIT = HERE / "micro210_gepa_split.jsonl"  # (dump, uid) -> OPT/VAL
GROWTH_TRACE = HERE / "micro210_sae_traces.jsonl"  # serialized text for extraction
JUDGE_OUT = HERE / "sweep_R2_glm53flash-low_micro210pass.jsonl"
LABELS_OUT = HERE / "micro210_labels.jsonl"
ADJ_OUT = HERE / "micro210_adjudicated.jsonl"

LR = ("looping", "rambling")


def load_pass_rows():
    """Deduped pass rows (score_scalar == 1.0) from both Micro210 repos."""
    import pyarrow.parquet as pq

    out = []
    for short, repo in REPOS.items():
        files = sorted((MICRO_DATA / repo).glob("*.parquet"))
        if not files:
            raise SystemExit(f"missing {MICRO_DATA / repo} (fetch the two HF repos first)")
        seen = set()
        for table in (pq.read_table(f) for f in files):
            for row in table.to_pylist():
                uid = str(row["uid"])
                if uid in seen:
                    continue
                seen.add(uid)
                if row["score_scalar"] == 1.0:
                    out.append({"dump": short, "uid": uid, "task_id": row["task_id"],
                                "stop_reason": row["stop_reason"]})
    return out


def raw_row(dump, uid):
    """The raw parquet row normalized to the DEV parquet shape trace_context expects."""
    import pyarrow.parquet as pq

    repo = REPOS[dump]
    for table in (pq.read_table(f) for f in sorted((MICRO_DATA / repo).glob("*.parquet"))):
        for row in table.to_pylist():
            if str(row["uid"]) == str(uid):
                verification = None
                if row.get("verification_json"):
                    try:
                        verification = json.loads(row["verification_json"])
                    except ValueError:
                        verification = None
                return {
                    "uid": str(row["uid"]),
                    "input_prompt": row["input_prompt"],
                    "messages_json": row["messages_json"],
                    "output_response": row["output_response"],
                    "stop_reason": row["stop_reason"],
                    "verification": verification,
                }
    raise ValueError(f"trace not found: {dump} uid {uid}")


def rubric_prompt(arm: str) -> str:
    text = (HERE / f"RUBRIC-{arm}.md").read_text()
    match = re.search(r"```\n(.*?)\n```", text, re.DOTALL)
    if not match:
        raise ValueError(f"no prompt fence in RUBRIC-{arm}.md")
    return match.group(1)


def parse_verdict(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def flagged(row, cats=LR):
    v = row.get("verdict")
    return any(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag") for c in cats)


# ---------- prep ----------

def cmd_prep():
    rows = load_pass_rows()
    PASS_ROWS.write_text("\n".join(json.dumps(r) for r in rows))
    tasks = sorted({r["task_id"] for r in rows})
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(tasks)
    opt_tasks = set(tasks[: int(len(tasks) * 0.6)])
    split = [{"dump": r["dump"], "uid": r["uid"], "task_id": r["task_id"],
              "gepa": "OPT" if r["task_id"] in opt_tasks else "VAL"} for r in rows]
    GROWTH_SPLIT.write_text("\n".join(json.dumps(r) for r in split))
    n_opt = sum(1 for r in split if r["gepa"] == "OPT")
    print(f"prep: {len(rows)} pass rows | {len(tasks)} task groups -> "
          f"OPT {n_opt} / VAL {len(rows) - n_opt} (seed {SPLIT_SEED})")

    # serialize for the extraction job — marin's serialize.py format (the SAME
    # one the DEV corpus's sae_traces.jsonl was built with; USER:/ASSISTANT:
    # turns + verbatim final response incl. think markers). A different format
    # here would shift the residual distribution vs DEV and confound the
    # merged post-filter fit.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Documents" / "marin" / "experiments" / "post_training" / "loop_judge_sae")) if False else None
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "loop_judge_serialize",
        Path.home() / "Documents" / "marin" / "experiments" / "post_training" / "loop_judge_sae" / "serialize.py")
    ser_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ser_mod)

    out = []
    for r in rows:
        norm = raw_row(r["dump"], r["uid"])
        norm["dump"] = r["dump"]
        tt = ser_mod.serialize_trace(norm)
        out.append({"trace_id": tt.trace_id, "text": tt.full_text()})
    GROWTH_TRACE.write_text("\n".join(json.dumps(r) for r in out))
    lens = sorted(len(r["text"]) for r in out)
    print(f"serialize: {len(out)} traces | chars p50={lens[len(lens)//2]:,} "
          f"p90={lens[int(len(out)*0.9)]:,} max={lens[-1]:,} (serializer: marin serialize.py, DEV-identical)")
    print(f"  -> {PASS_ROWS.name}, {GROWTH_SPLIT.name}, {GROWTH_TRACE.name}")


# ---------- judge ----------

def cmd_judge(smoke: int = 0):
    """R2 x glm53flash/low over the Micro210 pass rows.

    Uses the §12.13 sampling bridge by importing run_sweep (the import arms the
    bridge on _gj._chat_completion); the call is made through the same
    judge_reply transport the sweep cells used, with the sweep point's exact
    sampling (card temp 1.0 / top_p 0.95, effort low).
    """
    import run_sweep  # noqa: F401  # arms the bridge on import
    from trace_context import build_context

    from verifyit.modes.grade_judge import API_KEY_ENV, BASE_URL_ENV, judge_reply
    from verifyit.spec import JudgeSamplingParams, JudgeSpec

    point = next(p for p in run_sweep.SWEEP["glm53flash"]["points"] if p["key"] == "low")
    endpoint = run_sweep.endpoint_env(run_sweep.SWEEP["glm53flash"]["endpoints"])
    if endpoint is None:
        raise SystemExit("judge endpoint not ready (TOGETHER_API_KEY not set)")
    os = __import__("os")
    os.environ[BASE_URL_ENV] = endpoint[0]
    os.environ[API_KEY_ENV] = endpoint[1]
    run_sweep._current_point.clear()
    run_sweep._current_point.update(point)

    spec = JudgeSpec(
        rubric="checklist", criteria=("trace verdict",),
        model=point["model"],
        sampling=JudgeSamplingParams(temperature=point["temperature"]),
        reasoning_effort=point.get("reasoning_effort") or "",
        max_completion_tokens=16384,
        request_timeout=600.0, transport_attempts=6, transport_budget=1800.0, parse_attempts=2,
    )

    rows = [json.loads(l) for l in PASS_ROWS.read_text().splitlines()]
    if smoke:
        rows = rows[:smoke]
    prompt_text = rubric_prompt("R2")
    arm_hash = hashlib.sha256((HERE / "RUBRIC-R2.md").read_bytes()).hexdigest()
    print(f"judge R2 x glm53flash/low (micro210pass): {len(rows)} rows")

    contexts = {}
    for row in rows:
        contexts[row["uid"]] = build_context(raw_row(row["dump"], row["uid"]), include_outcome=True)

    def one(row):
        ctx = contexts[row["uid"]]
        messages = [{"role": "user", "content": f"{prompt_text}\n\n{ctx}\nJSON:"}]
        t0 = time.time()
        base = {"dump": row["dump"], "uid": row["uid"], "stratum": "d",
                "cls": "pass", "score": 1.0, "stop_reason": row["stop_reason"],
                "arm": "R2:glm53flash.low", "rubric_sha256": arm_hash,
                "judge_model": point["model"], "sampling": "card:low",
                "corpus": "micro210_pass"}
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
        rows_out = list(pool.map(one, rows))
    JUDGE_OUT.write_text("\n".join(json.dumps(r) for r in rows_out))
    errors = sum(1 for r in rows_out if r["verdict"] is None)
    flags_n = sum(1 for r in rows_out if flagged(r))
    ptoks = sum(r.get("prompt_tokens") or 0 for r in rows_out)
    lat = sorted(r["latency_s"] for r in rows_out)
    print(f"  -> {JUDGE_OUT.name}: {errors} fail-closed, {flags_n} flagged (looping|rambling), "
          f"{ptoks:,} prompt tokens, latency p50 {lat[len(lat)//2]:.1f}s")
    from ledger import record
    record("micro210_judge_R2_glm53flash_low_pass", ptoks, 0, len(rows_out),
           "label growth: Micro210 pass corpus judged with the selected arm (R2:glm53flash.low)")


# ---------- labelers ----------

def cmd_label(smoke: int = 0, cells: list[str] | None = None):
    """§11.7 labeler pair (DeepSeek-V4.1-Flash + Kimi-K3, temp 0, blind written
    definitions) on every judge-flagged pass row. Default: both corpora
    (Micro210 flags + the DEV R2-low cell's flags). `cells` adds extra DEV
    judge-row files (leading sweep/defaults cells for the confirmed-only
    pass-FF rescoring)."""
    from run_labelers_v2 import LABELER_PROMPT
    from trace_context import build_context

    already = {(r["dump"], r["uid"]) for r in [json.loads(l) for l in LABELS_OUT.read_text().splitlines()]}
    to_label = []
    if JUDGE_OUT.exists():
        micro_rows = [json.loads(l) for l in JUDGE_OUT.read_text().splitlines()]
        to_label += [r for r in micro_rows if flagged(r)]
    for dev_cell in cells or []:
        rows = [json.loads(l) for l in (HERE / dev_cell).read_text().splitlines()]
        to_label += [r for r in rows if flagged(r)]
    to_label = [r for r in to_label if (r["dump"], r["uid"]) not in already]
    if smoke:
        to_label = to_label[:smoke]
    print(f"labelers on {len(to_label)} flagged pass rows "
          f"(micro210 {sum(1 for r in to_label if r.get('corpus') == 'micro210_pass')} "
          f"+ dev {sum(1 for r in to_label if r.get('corpus') is None)}; "
          f"skipped {len(already)} already-labeled)")

    contexts = {}
    for row in to_label:
        key = (row["dump"], row["uid"])
        if key not in contexts:
            if row["dump"].startswith("micro210"):
                contexts[key] = build_context(raw_row(*key), include_outcome=True)
            else:
                from trace_context import load_trace
                contexts[key] = build_context(load_trace(*key), include_outcome=True)

    import requests

    key = __import__("os").environ["TOGETHER_API_KEY"]
    URL = "https://api.together.xyz/v1/chat/completions"
    LABELERS = {"deepseek": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
               "kimi": "moonshotai/Kimi-K3"}

    def call_labeler(prompt, model, attempt=0):
        t0 = time.time()
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "temperature": 0, "max_tokens": 2048}
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=600)
            if r.status_code == 429 and attempt < 3:
                time.sleep(20 * (attempt + 1))
                return call_labeler(prompt, model, attempt + 1)
            r.raise_for_status()
            body = r.json()
            text = body["choices"][0]["message"].get("content") or ""
            start, end = text.find("{"), text.rfind("}")
            verdict = None
            if start != -1 and end > start:
                try:
                    verdict = json.loads(text[start : end + 1])
                except ValueError:
                    verdict = None
            usage = body.get("usage") or {}
            return {"verdict": verdict, "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "latency_s": round(time.time() - t0, 2)}
        except Exception as e:
            return {"verdict": None, "error": f"{type(e).__name__}: {e}",
                    "prompt_tokens": None, "completion_tokens": None,
                    "latency_s": round(time.time() - t0, 2)}

    def label_row(row):
        ctx = contexts[(row["dump"], row["uid"])]
        prompt = f"{LABELER_PROMPT}\n\n{ctx}\nJSON:"
        out = {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
               "corpus": row.get("corpus") or "dev"}
        for name, model in LABELERS.items():
            out[name] = call_labeler(prompt, model)
        return out

    with ThreadPoolExecutor(max_workers=8) as pool:
        labeled = list(pool.map(label_row, to_label))
    # MERGE with existing rows (keyed by (dump, uid)): a re-run must never
    # drop previously labeled rows.
    merged = {}
    if LABELS_OUT.exists():
        for r in (json.loads(l) for l in LABELS_OUT.read_text().splitlines()):
            merged[(r["dump"], r["uid"])] = r
    for r in labeled:
        merged[(r["dump"], r["uid"])] = r
    LABELS_OUT.write_text("\n".join(json.dumps(r) for r in merged.values()))

    for name in LABELERS:
        errors = sum(1 for r in labeled if r[name]["verdict"] is None)
        print(f"  labeler {name}: {errors} errors")
    ptoks = sum((r[n].get("prompt_tokens") or 0) for r in labeled for n in LABELERS)
    from ledger import record
    record("micro210_labelers_flagged_pass_rows", ptoks, 0, len(labeled),
           "label growth: 11.7 labeler pair on judge-flagged pass rows (both corpora); "
           f"merged file now {len(merged)} rows")


# ---------- adjudication ----------

def cmd_adjudicate():
    """Codex read-only one-shots on labeler disagreements (cap 30 per round,
    seeded). Merges into ADJ_OUT — already-adjudicated (dump, uid, category)
    cells are never re-adjudicated."""
    import subprocess
    import tempfile

    rows = [json.loads(l) for l in LABELS_OUT.read_text().splitlines()]
    existing = {}
    if ADJ_OUT.exists():
        for r in (json.loads(l) for l in ADJ_OUT.read_text().splitlines()):
            if r.get("adjudicated") is not None:
                existing[(r["dump"], r["uid"], r["category"])] = r["adjudicated"]
    disagreements = []
    skipped = 0
    for r in rows:
        if r["deepseek"]["verdict"] is None or r["kimi"]["verdict"] is None:
            skipped += 1
            continue
        for c in LR:
            if (r["dump"], r["uid"], c) in existing:
                continue
            ds = bool(isinstance(r["deepseek"]["verdict"].get(c), dict) and r["deepseek"]["verdict"][c].get("flag"))
            ki = bool(isinstance(r["kimi"]["verdict"].get(c), dict) and r["kimi"]["verdict"][c].get("flag"))
            if ds != ki:
                disagreements.append((r, c, ds, ki))
    print(f"disagreement cells (unadjudicated): {len(disagreements)} "
          f"(skipped {skipped} failed-call rows, {len(existing)} already adjudicated)")
    MAX_ITEMS = 30
    if len(disagreements) > MAX_ITEMS:
        rng = random.Random(SPLIT_SEED)
        disagreements = rng.sample(disagreements, MAX_ITEMS)
        print(f"seeded sample of {MAX_ITEMS} adjudicated (cap rule)")

    results = []
    existing_records = []
    if ADJ_OUT.exists():
        existing_records = [json.loads(l) for l in ADJ_OUT.read_text().splitlines()]
    for row, category, ds, ki in disagreements:
        ctx = contexts_for_adjudication(row)
        # terminal dumps can carry NUL bytes; strip them for the argv-safe
        # codex prompt (they render as nothing anyway)
        ctx = ctx.replace("\x00", "")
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
        results.append({"dump": row["dump"], "uid": row["uid"], "corpus": row.get("corpus", "dev"),
                        "category": category, "adjudicated": verdict, "raw": answer[:200]})
        print(f"  {row['dump']}:{row['uid']} {category}: {verdict} (A={ds} B={ki})")
    if results:
        merged = existing_records + results
    else:
        merged = existing_records
    ADJ_OUT.write_text("\n".join(json.dumps(r) for r in merged))
    print(f"wrote {len(results)} new adjudications ({len(merged)} total) to {ADJ_OUT.name}")


def contexts_for_adjudication(row):
    from trace_context import build_context
    if row["dump"].startswith("micro210"):
        return build_context(raw_row(row["dump"], row["uid"]), include_outcome=True)
    from trace_context import load_trace
    return build_context(load_trace(row["dump"], row["uid"]), include_outcome=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prep":
        cmd_prep()
    elif cmd == "judge":
        cmd_judge(smoke=int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    elif cmd == "label":
        args = sys.argv[2:]
        smoke = 0
        cells = []
        for a in args:
            if a.isdigit():
                smoke = int(a)
            else:
                cells.append(a)
        cmd_label(smoke=smoke, cells=cells)
    elif cmd == "adjudicate":
        cmd_adjudicate()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
