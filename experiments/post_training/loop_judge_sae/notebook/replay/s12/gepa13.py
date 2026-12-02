"""§13.2: GEPA-style iteration on R9, at the §12 selection's defaults point.

Base rubric R9 (frozen, sha at build time). Judge = GLM-5.3-Flash endpoint-
default sampling (JudgeSamplingParams() empty), reasoning_effort low — the
R2:glm53flash defaults point selected in §12 and re-selected under §12.19.
Iterate on DEV-OPT; select on DEV-VAL.

Accept gate (§13.2, per the coordinator's two-sided instruction):
  VAL confirmed pass-FF (§12.19) holds or improves
    AND VAL precision (chargeable, L+R static reference) holds or improves
    AND VAL recall (b∪c1 static-missed positives) >= 0.30
Stop: 3 consecutive rejections or acceptance; fresh stop-counter (new base
rubric R9; the §12.15 loop's state does not carry over).

DEV confirmed-FF coverage note: the micro210 labeler reference covers 46 of
78 DEV passing rows. Confirmed-FF is computed over covered flagged passes
(numerator) against ALL passing rows (denominator), matching §12.19's
implementation in rescore_confirmed.py (uncovered flagged passes are not
counted as confirmed FPs; disclosed per §12.19).

Reflection exemplars use the §12.15 reflection prompt (Ortet relay), capped
and deduped the same way; R9's own written examples are the static seed of
the don't-flag side.

Usage:
  gepa13.py base OPT|VAL      # judge split with R9 (baseline run)
  gepa13.py reflect <it>      # write exemplars from latest OPT false flags
  gepa13.py build <it>        # freeze RUBRIC-G<it>.md = R9 + accumulated exemplars
  gepa13.py eval <it> OPT|VAL # judge split with G<it>
  gepa13.py gate <it>         # accept/reject on VAL metrics (confirmed-FF)
  gepa13.py metrics <file>    # print metrics for a judge-row file
"""

import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ledger import record  # noqa: E402

BASE_ARM = "R9"
LR = ("looping", "rambling")
STOP_AFTER_REJECTIONS = 3
SPLIT = HERE / "split.jsonl"
GEPA_SPLIT = HERE / "gepa_split.jsonl"
SAMPLE = HERE.parent / "s11" / "sample.jsonl"
STATE = HERE / "gepa13_state.json"


# ---------- reference (static L+R; confirmed-FF per §12.19) ----------

def load_reference():
    labels = {(r["dump"], r["uid"]): r for r in
              (json.loads(l) for l in (HERE / "labels_v2.jsonl").read_text().splitlines())}
    adj = {(r["dump"], r["uid"], r["category"]): r["adjudicated"] for r in
           (json.loads(l) for l in (HERE / "adjudicated_v2.jsonl").read_text().splitlines())
           if r["adjudicated"] is not None}
    adj_pool = [r for r in (json.loads(l) for l in (HERE / "adjudicated_v2.jsonl").read_text().splitlines())
                if r["adjudicated"] is not None]
    rate0 = (sum(1 for x in adj_pool if x["adjudicated"] is True) / len(adj_pool)) if adj_pool else 0.0

    def side(v, c):
        return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))

    def static_ref(key):
        r = labels.get(key)
        if r is None:
            return {c: False for c in LR}, False
        out = {}
        for c in LR:
            ds = side(r["deepseek"]["verdict"], c)
            ki = side(r["kimi"]["verdict"], c)
            if ds == ki:
                out[c] = ds
            elif (key[0], key[1], c) in adj:
                out[c] = adj[(key[0], key[1], c)]
            else:
                # proportional scenario — the recorded §12 basis (score_arms):
                # hash-draw at the adjudicated-true rate; hash input matches
                # score_arms's f"{key}|{c}" exactly (key = (dump, uid) tuple)
                h = int(hashlib.sha256(f"{(key[0], key[1])}|{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                out[c] = h < rate0
        return out, True

    mlabels = {(r["dump"], r["uid"]): r for r in
               (json.loads(l) for l in (HERE / "micro210_labels.jsonl").read_text().splitlines())}
    madj = {(r["dump"], r["uid"], r["category"]): r["adjudicated"] for r in
            (json.loads(l) for l in (HERE / "micro210_adjudicated.jsonl").read_text().splitlines())
            if r["adjudicated"] is not None}
    madj_pool = [r for r in (json.loads(l) for l in (HERE / "micro210_adjudicated.jsonl").read_text().splitlines())
                 if r["adjudicated"] is not None]
    mrate0 = (sum(1 for x in madj_pool if x["adjudicated"] is True) / len(madj_pool)) if madj_pool else 0.0

    def confirmed_ref(key):
        r = mlabels.get(key)
        if r is None:
            return None
        out = {}
        for c in LR:
            ds = side(r["deepseek"]["verdict"], c)
            ki = side(r["kimi"]["verdict"], c)
            if ds == ki:
                out[c] = ds
            elif (key[0], key[1], c) in madj:
                out[c] = madj[(key[0], key[1], c)]
            else:
                # proportional scenario over the micro210 adjudication pool
                h = int(hashlib.sha256(f"{key[0]}|{key[1]}|{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                out[c] = h < mrate0
        return out

    return static_ref, confirmed_ref


def flagged(row):
    v = row.get("verdict")
    return any(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag") for c in LR)


def metrics(rows, static_ref, confirmed_ref):
    """recall (b∪c1 L+R static ref), precision (chargeable), confirmed-only
    pass-FF (§12.19) on the given rows."""
    missed = [r for r in rows if r["stratum"] in ("b", "c1")]
    pos = hit = 0
    for r in missed:
        rf, _ = static_ref((r["dump"], r["uid"]))
        if any(rf[c] for c in LR):
            pos += 1
            if flagged(r):
                hit += 1
    flg = [r for r in missed if flagged(r)]
    tp = sum(1 for r in flg if any(static_ref((r["dump"], r["uid"]))[0][c] for c in LR))
    passing = [r for r in rows if r["stratum"] in ("d", "a_prime")]
    n_conf = 0
    uncovered_ff = 0
    for r in passing:
        if not flagged(r):
            continue
        rf = confirmed_ref((r["dump"], r["uid"]))
        if rf is None:
            uncovered_ff += 1
        elif not (rf["looping"] or rf["rambling"]):
            n_conf += 1
    return {"n": len(rows), "recall": hit / pos if pos else float("nan"),
            "precision": tp / len(flg) if flg else float("nan"),
            "pass_ff_confirmed": n_conf / len(passing) if passing else float("nan"),
            "ff_rows": n_conf, "uncovered_ff": uncovered_ff, "pos": pos,
            "hits": hit, "flagged": len(flg), "tp": tp, "passing": len(passing)}


# ---------- judging at the defaults point (run_defaults_arm machinery) ----------

def rubric_prompt(arm):
    text = (HERE / f"RUBRIC-{arm}.md").read_text()
    match = re.search(r"```\n(.*?)\n```", text, re.DOTALL)
    if not match:
        raise ValueError(f"no prompt fence in RUBRIC-{arm}.md")
    return match.group(1)


def judge_split(rubric_arm, split_name, label, out_path, smoke=0):
    from run_defaults_arm import JUDGES, ensure_env, parse_verdict, spec_for
    from trace_context import build_context, load_trace
    from verifyit.modes.grade_judge import judge_reply

    ensure_env()
    judge = JUDGES["glm53flash"]
    spec = spec_for(judge["model"], judge["reasoning_effort"])
    prompt_text = rubric_prompt(rubric_arm)
    arm_hash = hashlib.sha256((HERE / f"RUBRIC-{rubric_arm}.md").read_bytes()).hexdigest()

    split = {(r["dump"], r["uid"]): r["split"] for r in
             (json.loads(l) for l in SPLIT.read_text().splitlines())}
    gepa = {(r["dump"], r["uid"]): r["gepa"] for r in
            (json.loads(l) for l in GEPA_SPLIT.read_text().splitlines())}
    sample = [json.loads(l) for l in SAMPLE.read_text().splitlines()]
    rows = [r for r in sample if split.get((r["dump"], r["uid"])) == "DEV"
            and gepa.get((r["dump"], r["uid"])) == split_name]
    if smoke:
        rows = rows[:smoke]
    print(f"gepa13 judge {label}: {len(rows)} {split_name} rows, rubric {rubric_arm} ({arm_hash[:16]})")

    contexts = {}
    for row in rows:
        raw = load_trace(row["dump"], row["uid"])
        contexts[(row["dump"], row["uid"])] = build_context(raw, include_outcome=True)

    import time
    from concurrent.futures import ThreadPoolExecutor

    def one(row):
        ctx = contexts[(row["dump"], row["uid"])]
        messages = [{"role": "user", "content": f"{prompt_text}\n\n{ctx}\nJSON:"}]
        t0 = time.time()
        base = {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                "cls": row["cls"], "score": row["score"], "stop_reason": row["stop_reason"],
                "arm": f"{rubric_arm}:glm53flash", "rubric_sha256": arm_hash,
                "judge_model": judge["model"], "sampling": "endpoint_defaults",
                "task_id": row["task_id"]}
        try:
            reply = judge_reply(spec, messages)
            verdict = parse_verdict(reply.text)
            usage = reply.detail.get("usage") or {}
            return {**base, "verdict": verdict,
                    "reply_text": None if verdict else reply.text[:500],
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "latency_s": round(time.time() - t0, 2)}
        except Exception as error:
            return {**base, "verdict": None, "error": f"{type(error).__name__}: {error}",
                    "prompt_tokens": None, "completion_tokens": None,
                    "latency_s": round(time.time() - t0, 2)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        out_rows = list(pool.map(one, rows))
    out_path.write_text("\n".join(json.dumps(r) for r in out_rows))
    errors = sum(1 for r in out_rows if r["verdict"] is None)
    ptoks = sum(r.get("prompt_tokens") or 0 for r in out_rows)
    print(f"  -> {out_path.name}: {errors} fail-closed, {ptoks:,} prompt tokens")
    record(f"13_gepa13_{label}", ptoks, 0, len(out_rows), f"13.2 GEPA judge run {label} rubric {rubric_arm}")
    return out_rows


# ---------- state ----------

def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"iteration": 0, "accepted": [], "rejected": [], "consecutive_rejections": 0}


def save_state(state):
    STATE.write_text(json.dumps(state, indent=1))


# ---------- reflection (GLM-5.3 via the Ortet relay; codex-exec, read-only) ----------

REFLECT_PROMPT = """You are optimizing a failure-detection rubric for RL training traces.

The rubric's judge flagged the following trace as {direction}, but that is a {kind}.
Trace context (outcome-visible serialization, truncated):

{context}

The rubric so far (frozen; do not rewrite it):
{rubric}

Write ONE short generalized exemplar teaching when this pattern is NOT (or IS) a failure:
- 1-3 sentences stating the general rule.
- Then a line "SPAN: <a single abstracted span of at most 40 words>" — an abstracted
  description of the pattern (e.g. "re-verifying a computed answer by a second method
  that reaches the same result is not looping"), NEVER the verbatim trace text, and
  nothing that identifies the specific task, dataset, or numbers in the trace.
Reply with just the exemplar text, nothing else."""


def call_reflection(direction, kind, context, rubric_text):
    """Reflection model: GLM-5.3 via the Ortet relay, called through the bridge."""
    import time

    import run_sweep
    from verifyit.modes.grade_judge import API_KEY_ENV, BASE_URL_ENV, judge_reply
    from verifyit.spec import JudgeSamplingParams, JudgeSpec

    family = run_sweep.SWEEP["glm53relay"]["endpoints"]
    point = run_sweep.SWEEP["glm53relay"]["points"][0]
    endpoint = run_sweep.endpoint_env(family)
    if endpoint is None:
        raise SystemExit("GLM_BULK_TOKEN not set — reflection needs the Ortet relay")
    import os

    os.environ[BASE_URL_ENV] = endpoint[0]
    os.environ[API_KEY_ENV] = endpoint[1]
    spec = JudgeSpec(
        rubric="checklist", criteria=("trace verdict",),
        model=point["model"],
        sampling=JudgeSamplingParams(temperature=point["temperature"]),
        reasoning_effort=point.get("reasoning_effort") or "",
        max_completion_tokens=8192,
        request_timeout=600.0, transport_attempts=6, transport_budget=1800.0, parse_attempts=2,
    )
    run_sweep._current_point.update(point)
    prompt = REFLECT_PROMPT.format(direction=direction, kind=kind, context=context[:60000],
                                   rubric=rubric_text)
    reply = judge_reply(spec, [{"role": "user", "content": prompt}])
    usage = reply.detail.get("usage") or {}
    record("13_gepa13_reflection", usage.get("prompt_tokens") or 0, 0, 1,
           "13.2 GEPA reflection call (Ortet relay)")
    return reply.text.strip()


def false_flags(rows, static_ref):
    """Passing traces (d U a') the judge flagged: (row, context) pairs."""
    from trace_context import build_context, load_trace

    out = []
    for r in rows:
        if r["stratum"] in ("d", "a_prime") and flagged(r):
            raw = load_trace(r["dump"], r["uid"])
            out.append((r, build_context(raw, include_outcome=True)))
    return out


def missed_positives(rows, static_ref):
    """Reference-positive chargeable rows the judge didn't flag (b U c1)."""
    from trace_context import build_context, load_trace

    out = []
    for r in rows:
        if r["stratum"] in ("b", "c1"):
            rf, _ = static_ref((r["dump"], r["uid"]))
            if any(rf[c] for c in LR) and not flagged(r):
                raw = load_trace(r["dump"], r["uid"])
                out.append((r, build_context(raw, include_outcome=True)))
    return out


def dedupe_cap(exemplars, cap=12):
    """Order-preserving dedupe by normalized text; cap at the most general (shortest)."""
    seen, out = set(), []
    for ex in exemplars:
        key = re.sub(r"\s+", " ", ex.lower()).strip()[:120]
        if key in seen:
            continue
        seen.add(key)
        out.append(ex)
    out.sort(key=len)
    return out[:cap]


def opt_rows_for(iteration):
    """The latest existing G-version OPT run (or base for iteration 1)."""
    if iteration == 1:
        path = HERE / "gepa13_base_OPT.jsonl"
    else:
        prev = iteration - 1
        while prev >= 1 and not (HERE / f"gepa13_G{prev}_OPT.jsonl").exists():
            prev -= 1
        path = HERE / f"gepa13_G{prev}_OPT.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines()]


def reflect_iteration(iteration):
    """Reflection model writes don't-flag AND do-flag exemplars.

    §13 is two-sided from the start (the base rubric already over-suppresses:
    OPT recall 0.16 vs R2's 0.40), so do-flag exemplars are ALWAYS written
    from missed positives — not only when recall falls (§13.2's design, per
    the user's two-sided instruction)."""
    static_ref, confirmed_ref = load_reference()
    opt_rows = opt_rows_for(iteration)
    m = metrics(opt_rows, static_ref, confirmed_ref)
    rubric_arm = BASE_ARM if iteration == 1 else f"G{iteration - 1}"
    rubric_text = rubric_prompt(rubric_arm)

    ffs = false_flags(opt_rows, static_ref)
    print(f"reflect {iteration}: {len(ffs)} OPT false flags from {m['flagged']} flagged "
          f"(precision {m['precision']:.3f}, recall {m['recall']:.3f}, confirmed pFF {m['pass_ff_confirmed']:.3f})")
    dont = []
    for row, ctx in ffs:
        try:
            ex = call_reflection("looping/rambling", "false flag (the trace passes)", ctx, rubric_text)
            if ex and len(ex) < 1200:
                dont.append(ex)
        except Exception as error:
            print(f"  reflection failed on {row['uid']}: {error}")
    dont = dedupe_cap(dont)

    mps = missed_positives(opt_rows, static_ref)
    print(f"  two-sided (always for §13): {len(mps)} missed positives")
    dos = []
    for row, ctx in mps[:24]:
        try:
            ex = call_reflection("NOT looping/rambling", "missed positive (the trace fails)", ctx, rubric_text)
            if ex and len(ex) < 1200:
                dos.append(ex)
        except Exception as error:
            print(f"  reflection failed on {row['uid']}: {error}")
    dos = dedupe_cap(dos)

    (HERE / f"gepa13_exemplars_{iteration}.json").write_text(json.dumps(
        {"dont_flag": dont, "do_flag": dos,
         "opt_metrics": {k: (None if isinstance(v, float) and v != v else v) for k, v in m.items()}},
        indent=1))
    print(f"  -> gepa13_exemplars_{iteration}.json: {len(dont)} don't-flag, {len(dos)} do-flag exemplars")


def build_iteration(iteration):
    """Freeze RUBRIC-G<iteration>.md = R9 + accumulated exemplars, with the
    exemplars INSIDE the prompt fence (§12.15 post-mortem: its G-files put the
    exemplars outside the fence, so rubric_prompt never sent them — the
    §12.15 loop was iterating on sampling noise, not exemplars)."""
    state = load_state()
    dont_all, do_all = [], []
    for it in list(state.get("accepted", [])) + [iteration]:
        path = HERE / f"gepa13_exemplars_{it}.json"
        if path.exists():
            data = json.loads(path.read_text())
            dont_all += data.get("dont_flag", [])
            do_all += data.get("do_flag", [])
    dont_all = dedupe_cap(dont_all)
    do_all = dedupe_cap(do_all)
    if not dont_all and not do_all:
        raise SystemExit(f"no exemplars to build G{iteration} from")

    # take the base R9 file, insert exemplars before the closing body sentence
    base_text = (HERE / f"RUBRIC-{BASE_ARM}.md").read_text()
    open_fence = "```\n"
    close_idx = base_text.rindex("```")
    body = base_text[base_text.index(open_fence) + len(open_fence) : close_idx]
    closer = "Reply with exactly one JSON object and nothing else:"
    assert body.count(closer) == 1
    ex = ""
    if dont_all:
        ex += "\nAdditional boundary exemplars (generalized; judge the trace, not the examples):\n\n"
        ex += "Do NOT flag:\n"
        ex += "\n".join(f"- {t}" for t in dont_all)
    if do_all:
        ex += "\n\nDo FLAG:\n"
        ex += "\n".join(f"- {t}" for t in do_all)
    ex += "\n\n"
    new_body = body.replace(closer, ex + closer)

    # rebuild the file: replace the body between the fences, keep the header
    header = base_text[: base_text.index(open_fence) + len(open_fence)]
    out = header + new_body + "```\n"
    path = HERE / f"RUBRIC-G{iteration}.md"
    path.write_text(out)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"built {path.name}: sha256 {digest[:16]}... ({len(dont_all)} don't-flag, {len(do_all)} do-flag exemplars, INSIDE the fence)")


def gate_iteration(iteration):
    """Accept iff VAL confirmed pass-FF holds/improves AND VAL precision
    holds/improves AND VAL recall >= 0.30. Baseline = last accepted version's
    VAL run (base R9's VAL when nothing is accepted yet)."""
    static_ref, confirmed_ref = load_reference()
    state = load_state()
    accepted = state.get("accepted", [])
    if accepted:
        prev_file = HERE / f"gepa13_G{accepted[-1]}_VAL.jsonl"
    else:
        prev_file = HERE / "gepa13_base_VAL.jsonl"
    prev_rows = [json.loads(l) for l in prev_file.read_text().splitlines()]
    new_rows = [json.loads(l) for l in (HERE / f"gepa13_G{iteration}_VAL.jsonl").read_text().splitlines()]
    pm, nm = metrics(prev_rows, static_ref, confirmed_ref), metrics(new_rows, static_ref, confirmed_ref)
    opt_rows = [json.loads(l) for l in (HERE / f"gepa13_G{iteration}_OPT.jsonl").read_text().splitlines()]
    om = metrics(opt_rows, static_ref, confirmed_ref)
    decisions = {
        "pass_ff_ok": nm["pass_ff_confirmed"] <= pm["pass_ff_confirmed"] + 1e-9,
        "precision_ok": nm["precision"] >= pm["precision"] - 1e-9,
        "recall_ok": nm["recall"] >= 0.30,
    }
    accepted_now = all(decisions.values())
    print(f"gate G{iteration} (vs {'G' + str(accepted[-1]) if accepted else 'base'}): "
          f"VAL confirmed pFF {pm['pass_ff_confirmed']:.3f} -> {nm['pass_ff_confirmed']:.3f} "
          f"({'holds/drops' if decisions['pass_ff_ok'] else 'ROSE'}), "
          f"precision {pm['precision']:.3f} -> {nm['precision']:.3f} "
          f"({'holds' if decisions['precision_ok'] else 'FELL'}), "
          f"recall {nm['recall']:.3f} vs floor 0.30 "
          f"({'ok' if decisions['recall_ok'] else 'BELOW FLOOR'})")
    print(f"  OPT: recall {om['recall']:.3f}, precision {om['precision']:.3f}, confirmed pFF {om['pass_ff_confirmed']:.3f}")
    print(f"  -> {'ACCEPT' if accepted_now else 'REJECT'}")
    state["iteration"] = iteration
    if accepted_now:
        state["accepted"] = [it for it in state.get("accepted", []) if it != iteration] + [iteration]
        state["consecutive_rejections"] = 0
        state["accepted_opt_recall"] = om["recall"]
    else:
        state["rejected"] = state.get("rejected", []) + [iteration]
        state["consecutive_rejections"] = state.get("consecutive_rejections", 0) + 1
    save_state(state)
    if state["consecutive_rejections"] >= STOP_AFTER_REJECTIONS:
        print(f"STOP: {state['consecutive_rejections']} consecutive rejections")
    return accepted_now


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "base":
        split_name = sys.argv[2]
        judge_split(BASE_ARM, split_name, f"base_{split_name}",
                    HERE / f"gepa13_base_{split_name}.jsonl")
    elif cmd == "metrics":
        static_ref, confirmed_ref = load_reference()
        rows = [json.loads(l) for l in (HERE / sys.argv[2]).read_text().splitlines()]
        print(json.dumps(metrics(rows, static_ref, confirmed_ref), indent=1))
    elif cmd == "reflect":
        reflect_iteration(int(sys.argv[2]))
    elif cmd == "build":
        build_iteration(int(sys.argv[2]))
    elif cmd == "eval":
        iteration, split_name = int(sys.argv[2]), sys.argv[3]
        judge_split(f"G{iteration}", split_name, f"G{iteration}_{split_name}",
                    HERE / f"gepa13_G{iteration}_{split_name}.jsonl")
    elif cmd == "gate":
        gate_iteration(int(sys.argv[2]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
