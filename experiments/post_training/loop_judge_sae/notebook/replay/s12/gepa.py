"""§12.15 GEPA-style rubric optimization (user directive, two-sided).

Loop per iteration:
  (a) judge OPT with the current rubric version (GLM-5.3-Flash at card sampling,
      via the run_sweep bridge: temp 1.0, top_p 0.95, reasoning_effort "" = default/max);
  (b) for each false flag on a passing trace, the reflection model (GLM-5.3 via the
      Ortet relay — NOT the judge) writes ONE short generalized don't-flag exemplar:
      1-3 sentences plus a <=40-word abstracted span, never the verbatim trace;
  (b') when OPT recall falls materially (>=0.05 below the previous accepted OPT recall,
      or below 0.35), the reflection model also writes do-flag exemplars from missed
      positives (reference-positive, static-silent rows the judge didn't flag);
  (c) dedupe/merge near-duplicates; each list capped at ~12 (most general wins);
  (d) rerun OPT and VAL. ACCEPT only if VAL pass-FF drops or holds, VAL precision
      holds, and VAL recall >= 0.30. Otherwise reject, keep the previous version;
  (e) accepted versions are frozen and hashed (RUBRIC-G1, G2, ...).

Stop: 3 consecutive rejections or no OPT false flags remain. Then the best G-version
runs on all of DEV for §12.6 selection; TEST fires once if it clears the §12.14 bar.

Usage:
  gepa.py split                          # write gepa_split.jsonl (OPT ~60%, VAL ~40%, seed 20261201)
  gepa.py run <split> <label>            # judge a split with the BASE rubric (R2)
  gepa.py reflect <iteration>            # reflection model writes exemplars from the last run
  gepa.py build <iteration>              # merge + cap exemplars, freeze RUBRIC-G<n>.md
  gepa.py eval <iteration> <split>       # judge a split with RUBRIC-G<n>
  gepa.py gate <iteration>               # accept/reject on VAL metrics
"""

import hashlib
import json
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ledger import record  # noqa: E402
from run_defaults_arm import parse_verdict, rubric_prompt  # noqa: E402
from trace_context import build_context, load_trace  # noqa: E402

import run_sweep  # noqa: E402  (installs the sampling bridge on import)

SAMPLE = HERE.parent / "s11" / "sample.jsonl"
SPLIT = HERE / "split.jsonl"
GEPA_SPLIT = HERE / "gepa_split.jsonl"
BASE_ARM = "R2L"  # off-policy amendment: R2 minus OFF-POLICY (§12.17); R8 is the two-category control
SPLIT_SEED = 20261201
MAX_EXEMPLARS = 12
STOP_AFTER_REJECTIONS = 3

LR = ("looping", "rambling")


# ---------- reference (same scenario completion as score_arms.py) ----------

def load_reference():
    labels = {(r["dump"], r["uid"]): r for r in
              (json.loads(l) for l in (HERE / "labels_v2.jsonl").read_text().splitlines())}
    adj = {(r["dump"], r["uid"], r["category"]): r["adjudicated"] for r in
           (json.loads(l) for l in (HERE / "adjudicated_v2.jsonl").read_text().splitlines())
           if r["adjudicated"] is not None}

    def ref_row(key, scenario="proportional"):
        r = labels.get(key)
        if r is None:
            return {c: False for c in LR}, False
        ds = {c: bool(isinstance(r["deepseek"]["verdict"], dict) and isinstance(r["deepseek"]["verdict"].get(c), dict) and r["deepseek"]["verdict"][c].get("flag")) for c in LR}
        ki = {c: bool(isinstance(r["kimi"]["verdict"], dict) and isinstance(r["kimi"]["verdict"].get(c), dict) and r["kimi"]["verdict"][c].get("flag")) for c in LR}
        out, known = {}, True
        for c in LR:
            if ds[c] == ki[c]:
                out[c] = ds[c]
            elif (key[0], key[1], c) in adj:
                out[c] = adj[(key[0], key[1], c)]
            elif scenario == "optimistic":
                out[c] = True
            elif scenario == "pessimistic":
                out[c] = False
            else:
                h = int(hashlib.sha256(f"{key}|{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                sampled = [json.loads(l) for l in (HERE / "adjudicated_v2.jsonl").read_text().splitlines()]
                rate = sum(1 for x in sampled if x["adjudicated"] is True) / len(sampled)
                out[c] = h < rate
            if out[c] is None:
                known = False
        return out, known

    return ref_row


def flagged(row, cats=LR):
    v = row.get("verdict")
    return any(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag") for c in cats)


# ---------- judging (base or G-version rubric), via the sweep bridge ----------

def judge_split(rubric_file, split_name, label, out_path, judge_point="glm53flash/low", smoke=0):
    """Judge OPT/VAL rows with a rubric file (RUBRIC-<arm>.md or RUBRIC-G<n>.md).

    judge_point defaults to glm53flash/low: §12.16 rebase verdict (effort=low
    wins on VAL pass-FF at equal-or-better precision/recall) + §12.17 (GEPA
    base = R2L). The §12.15 loop's artifacts live in gepa_r2card/."""
    from verifyit.modes.grade_judge import judge_reply

    family = run_sweep.SWEEP[judge_point.split("/")[0]]["endpoints"]
    point = next(p for p in run_sweep.SWEEP[judge_point.split("/")[0]]["points"] if p["key"] == judge_point.split("/")[1])
    endpoint = run_sweep.endpoint_env(family)
    if endpoint is None:
        raise SystemExit("judge endpoint (Together key) not set")
    import os
    from verifyit.modes.grade_judge import API_KEY_ENV, BASE_URL_ENV

    os.environ[BASE_URL_ENV] = endpoint[0]
    os.environ[API_KEY_ENV] = endpoint[1]

    prompt_text = rubric_prompt(rubric_file)
    arm_hash = hashlib.sha256((HERE / f"RUBRIC-{rubric_file}.md").read_bytes()).hexdigest()
    from verifyit.spec import JudgeSamplingParams, JudgeSpec

    spec = JudgeSpec(
        rubric="checklist", criteria=("trace verdict",),
        model=point["model"],
        sampling=JudgeSamplingParams(temperature=point["temperature"]),
        reasoning_effort=point.get("reasoning_effort") or "",
        max_completion_tokens=16384,
        request_timeout=600.0, transport_attempts=6, transport_budget=1800.0, parse_attempts=2,
    )
    run_sweep._current_point.update(point)

    split = {(r["dump"], r["uid"]): r["split"] for r in
             (json.loads(l) for l in SPLIT.read_text().splitlines())}
    gepa = {(r["dump"], r["uid"]): r["gepa"] for r in
            (json.loads(l) for l in GEPA_SPLIT.read_text().splitlines())}
    sample = [json.loads(l) for l in SAMPLE.read_text().splitlines()]
    rows = [r for r in sample if split.get((r["dump"], r["uid"])) == "DEV" and gepa.get((r["dump"], r["uid"])) == split_name]
    if smoke:
        rows = rows[:smoke]
    print(f"gepa judge {label}: {len(rows)} {split_name} rows, rubric {rubric_file} ({arm_hash[:16]})")

    contexts = {}
    for row in rows:
        raw = load_trace(row["dump"], row["uid"])
        contexts[(row["dump"], row["uid"])] = build_context(raw, include_outcome=True)

    def one(row):
        ctx = contexts[(row["dump"], row["uid"])]
        messages = [{"role": "user", "content": f"{prompt_text}\n\n{ctx}\nJSON:"}]
        t0 = time.time()
        base = {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                "cls": row["cls"], "score": row["score"], "stop_reason": row["stop_reason"],
                "arm": label, "rubric_sha256": arm_hash, "judge_model": point["model"],
                "sampling": f"card:{point['key']}", "task_id": row["task_id"]}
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
    record(f"12_gepa_{label}", ptoks, 0, len(out_rows), f"GEPA judge run {label} rubric {rubric_file}")
    return out_rows


def metrics(rows, ref_row):
    """recall (b U c1 L+R), precision (chargeable), pass-FF (d U a'), on the given rows."""
    missed = [r for r in rows if r["stratum"] in ("b", "c1")]
    pos = hit = 0
    for r in missed:
        rf, _ = ref_row((r["dump"], r["uid"]))
        if any(rf[c] for c in LR):
            pos += 1
            if flagged(r):
                hit += 1
    flg = [r for r in missed if flagged(r)]
    tp = sum(1 for r in flg if any(ref_row((r["dump"], r["uid"]))[0][c] for c in LR))
    passing = [r for r in rows if r["stratum"] in ("d", "a_prime")]
    ff = sum(1 for r in passing if flagged(r))
    return {"n": len(rows), "recall": hit / pos if pos else float("nan"),
            "precision": tp / len(flg) if flg else float("nan"),
            "pass_ff": ff / len(passing) if passing else float("nan"),
            "ff_rows": ff, "pos": pos, "hits": hit, "flagged": len(flg), "tp": tp}


# ---------- split ----------

def write_split():
    sample = [json.loads(l) for l in SAMPLE.read_text().splitlines()]
    split = {(r["dump"], r["uid"]): r["split"] for r in
             (json.loads(l) for l in SPLIT.read_text().splitlines())}
    dev = [r for r in sample if split.get((r["dump"], r["uid"])) == "DEV"]
    tasks = sorted({r["task_id"] for r in dev})
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(tasks)
    opt_cut = int(len(tasks) * 0.6)
    opt_tasks = set(tasks[:opt_cut])
    out = [{"dump": r["dump"], "uid": r["uid"], "task_id": r["task_id"],
            "gepa": "OPT" if r["task_id"] in opt_tasks else "VAL"} for r in dev]
    GEPA_SPLIT.write_text("\n".join(json.dumps(r) for r in out))
    n_opt = sum(1 for r in out if r["gepa"] == "OPT")
    n_val = len(out) - n_opt
    print(f"gepa split: {len(tasks)} task groups -> OPT {opt_cut} tasks/{n_opt} rows, "
          f"VAL {len(tasks) - opt_cut} tasks/{n_val} rows (seed {SPLIT_SEED}) -> {GEPA_SPLIT.name}")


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
    family = run_sweep.SWEEP["glm53relay"]["endpoints"]
    point = run_sweep.SWEEP["glm53relay"]["points"][0]
    endpoint = run_sweep.endpoint_env(family)
    if endpoint is None:
        raise SystemExit("GLM_BULK_TOKEN not set — reflection needs the Ortet relay")
    import os
    from verifyit.modes.grade_judge import API_KEY_ENV, BASE_URL_ENV
    from verifyit.spec import JudgeSamplingParams, JudgeSpec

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
    from verifyit.modes.grade_judge import judge_reply

    reply = judge_reply(spec, [{"role": "user", "content": prompt}])
    usage = reply.detail.get("usage") or {}
    record("12_gepa_reflection", usage.get("prompt_tokens") or 0, 0, 1,
           "GEPA reflection call (Ortet relay)")
    return reply.text.strip()


def false_flags(rows, ref_row):
    """Passing traces (d U a') the judge flagged: (row, context) pairs."""
    out = []
    for r in rows:
        if r["stratum"] in ("d", "a_prime") and flagged(r):
            raw = load_trace(r["dump"], r["uid"])
            out.append((r, build_context(raw, include_outcome=True)))
    return out


def missed_positives(rows, ref_row):
    """Reference-positive, static-silent rows the judge didn't flag (b U c1)."""
    out = []
    for r in rows:
        if r["stratum"] in ("b", "c1"):
            rf, _ = ref_row((r["dump"], r["uid"]))
            if any(rf[c] for c in LR) and not flagged(r):
                raw = load_trace(r["dump"], r["uid"])
                out.append((r, build_context(raw, include_outcome=True)))
    return out


def dedupe_cap(exemplars, cap=MAX_EXEMPLARS):
    """Order-preserving dedupe by normalized text; cap at the most general (shortest span)."""
    seen, out = set(), []
    for ex in exemplars:
        key = re.sub(r"\s+", " ", ex.lower()).strip()[:120]
        if key in seen:
            continue
        seen.add(key)
        out.append(ex)
    # most general = shortest total length, keep stable order otherwise
    out.sort(key=len)
    return out[:cap]


# ---------- iteration driver: reflect -> build -> gate ----------

def state_path():
    return HERE / "gepa_state.json"


def load_state():
    if state_path().exists():
        return json.loads(state_path().read_text())
    return {"iteration": 0, "accepted": [], "rejected": [], "consecutive_rejections": 0,
            "accepted_opt_recall": None}


def save_state(state):
    state_path().write_text(json.dumps(state, indent=1))


def reflect_iteration(iteration):
    """Reflection model writes don't-flag (and, if recall fell, do-flag) exemplars."""
    ref_row = load_reference()
    if iteration == 1:
        opt_rows = [json.loads(l) for l in (HERE / "gepa_base_OPT.jsonl").read_text().splitlines()]
    else:
        prev = iteration - 1
        while prev >= 1 and not (HERE / f"gepa_G{prev}_OPT.jsonl").exists():
            prev -= 1
        opt_rows = [json.loads(l) for l in (HERE / f"gepa_G{prev}_OPT.jsonl").read_text().splitlines()]
    m = metrics(opt_rows, ref_row)
    rubric_file = BASE_ARM if iteration == 1 else f"G{iteration - 1}"
    rubric_text = rubric_prompt(rubric_file)

    ffs = false_flags(opt_rows, ref_row)
    print(f"reflect {iteration}: {len(ffs)} OPT false flags from {m['flagged']} flagged "
          f"(pass-FF {m['pass_ff']:.3f}, precision {m['precision']:.3f}, recall {m['recall']:.3f})")
    dont = []
    for row, ctx in ffs:
        try:
            ex = call_reflection("looping/rambling", "false flag (the trace passes)", ctx, rubric_text)
            if ex and len(ex) < 1200:
                dont.append(ex)
        except Exception as error:
            print(f"  reflection failed on {row['uid']}: {error}")
    dont = dedupe_cap(dont)

    dos = []
    state = load_state()
    prev_accepted_opt_recall = state.get("accepted_opt_recall")
    if prev_accepted_opt_recall is None:
        # Nothing accepted yet: the previous accepted version is the BASE rubric
        # (§12.15 two-sided amendment — "the previous accepted version's OPT recall").
        base_rows = [json.loads(l) for l in (HERE / "gepa_base_OPT.jsonl").read_text().splitlines()]
        prev_accepted_opt_recall = metrics(base_rows, ref_row)["recall"]
    recall_fell = (prev_accepted_opt_recall is not None
                   and m["recall"] <= prev_accepted_opt_recall - 0.05) or m["recall"] < 0.35
    if recall_fell:
        mps = missed_positives(opt_rows, ref_row)
        print(f"  OPT recall {m['recall']:.3f} fell materially -> two-sided: "
              f"{len(mps)} missed positives")
        for row, ctx in mps[:24]:
            try:
                ex = call_reflection("NOT looping/rambling", "missed positive (the trace fails)", ctx, rubric_text)
                if ex and len(ex) < 1200:
                    dos.append(ex)
            except Exception as error:
                print(f"  reflection failed on {row['uid']}: {error}")
        dos = dedupe_cap(dos)
    else:
        print("  recall did not fall materially -> don't-flag side only")

    (HERE / f"gepa_exemplars_{iteration}.json").write_text(json.dumps(
        {"dont_flag": dont, "do_flag": dos,
         "opt_metrics": {k: (None if isinstance(v, float) and v != v else v) for k, v in m.items()}},
        indent=1))
    print(f"  -> gepa_exemplars_{iteration}.json: {len(dont)} don't-flag, {len(dos)} do-flag exemplars")


def build_iteration(iteration):
    """Freeze RUBRIC-G<iteration>.md = base rubric + accumulated exemplar lists."""
    state = load_state()
    dont_all, do_all = [], []
    for it in list(state.get("accepted", [])) + [iteration]:
        path = HERE / f"gepa_exemplars_{it}.json"
        if path.exists():
            data = json.loads(path.read_text())
            dont_all += data.get("dont_flag", [])
            do_all += data.get("do_flag", [])
    dont_all = dedupe_cap(dont_all)
    do_all = dedupe_cap(do_all)
    if not dont_all and not do_all:
        raise SystemExit(f"no exemplars to build G{iteration} from")

    base_text = (HERE / f"RUBRIC-{BASE_ARM}.md").read_text()
    rubric = base_text
    if dont_all:
        rubric += "\n\n## Do NOT flag these patterns (each is a PASSING trace pattern)\n\n"
        rubric += "\n\n".join(f"{i+1}. {ex}" for i, ex in enumerate(dont_all))
    if do_all:
        rubric += "\n\n## Do FLAG these patterns (each is a FAILING trace pattern)\n\n"
        rubric += "\n\n".join(f"{i+1}. {ex}" for i, ex in enumerate(do_all))
    path = HERE / f"RUBRIC-G{iteration}.md"
    path.write_text(rubric)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"built {path.name}: sha256 {digest[:16]}... ({len(dont_all)} don't-flag, {len(do_all)} do-flag exemplars)")


def gate_iteration(iteration):
    """Accept iff VAL pass-FF drops/holds, VAL precision holds, VAL recall >= 0.30.

    The comparison baseline is the last ACCEPTED version's VAL run (base R2's
    VAL when nothing is accepted yet) — on rejection the previous version is
    kept, so a rejected candidate never becomes the next baseline.
    """
    ref_row = load_reference()
    state = load_state()
    accepted = state.get("accepted", [])
    if accepted:
        prev_file = HERE / f"gepa_G{accepted[-1]}_VAL.jsonl"
    else:
        prev_file = HERE / "gepa_base_VAL.jsonl"
    prev_rows = [json.loads(l) for l in prev_file.read_text().splitlines()]
    new_rows = [json.loads(l) for l in (HERE / f"gepa_G{iteration}_VAL.jsonl").read_text().splitlines()]
    pm, nm = metrics(prev_rows, ref_row), metrics(new_rows, ref_row)
    opt_rows = [json.loads(l) for l in (HERE / f"gepa_G{iteration}_OPT.jsonl").read_text().splitlines()]
    om = metrics(opt_rows, ref_row)
    decisions = {
        "pass_ff_ok": nm["pass_ff"] <= pm["pass_ff"] + 1e-9,
        "precision_ok": nm["precision"] >= pm["precision"] - 1e-9,
        "recall_ok": nm["recall"] >= 0.30,
    }
    accepted_now = all(decisions.values())
    print(f"gate G{iteration} (vs {'G' + str(accepted[-1]) if accepted else 'base'}): "
          f"VAL pass-FF {pm['pass_ff']:.3f} -> {nm['pass_ff']:.3f} "
          f"({'drops/holds' if decisions['pass_ff_ok'] else 'ROSE'}), "
          f"precision {pm['precision']:.3f} -> {nm['precision']:.3f} "
          f"({'holds' if decisions['precision_ok'] else 'FELL'}), "
          f"recall {nm['recall']:.3f} vs floor 0.30 "
          f"({'ok' if decisions['recall_ok'] else 'BELOW FLOOR'})")
    print(f"  OPT: recall {om['recall']:.3f}, precision {om['precision']:.3f}, pass-FF {om['pass_ff']:.3f}")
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
    if cmd == "split":
        write_split()
    elif cmd == "run":  # gepa.py run OPT base
        split_name, label = sys.argv[2], sys.argv[3]
        judge_split(BASE_ARM, split_name, label, HERE / f"gepa_{label}_{split_name}.jsonl")
    elif cmd == "reflect":
        iteration = int(sys.argv[2])
        reflect_iteration(iteration)
    elif cmd == "build":
        build_iteration(int(sys.argv[2]))
    elif cmd == "eval":
        iteration, split_name = int(sys.argv[2]), sys.argv[3]
        judge_split(f"G{iteration}", split_name, f"G{iteration}_{split_name}",
                    HERE / f"gepa_G{iteration}_{split_name}.jsonl")
    elif cmd == "gate":
        gate_iteration(int(sys.argv[2]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
