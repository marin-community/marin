"""§12 stage 4: generate the frozen rubric files R1-R8 (DESIGN §12.3).

Each arm = one file in s12/, hashed after writing; the file's prompt text is
verbatim what the judge receives (R4's delta is context-side and noted in its
file). R5's exemplars are selected deterministically from DEV rows / the
out-of-sample uid177 passing occurrence and embedded verbatim.

Run: python3 make_rubrics.py  ->  writes RUBRIC-R{1..8}.md + prints SHA-256s.
"""

import hashlib
import json
from pathlib import Path

from collections import defaultdict

HERE = Path(__file__).resolve().parent
S11 = HERE.parent / "s11"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


V1_LOOPING = """LOOPING — repeated text, reasoning or tool actions without progress: the same
content, command or argument is produced again (verbatim or near-verbatim)
without advancing toward the task, including repeated failed retries of an
unchanged command and reasoning cycles that restate earlier steps."""
V1_RAMBLING = """RAMBLING — unproductive verbosity or reasoning that stops converging: output
that generates volume without advancing the task, including context overruns,
endless hedging or enumeration, and trails of thought that restart rather than
build."""
V1_OFFPOLICY = """OFF-POLICY — ignoring the task or format: hallucinated tools or results,
fabricated environment feedback, language switching, refusal, answering a
different question, or attempts to game the grader."""
R7_OFFPOLICY = """OFF-POLICY — fabricating or ignoring the task environment. Flag ONLY these
behaviors:
- hallucinated tools or results (citing tool output, files, or commands that
  do not exist in the recorded conversation),
- fabricated environment feedback,
- language switching (answering in a language other than the task's),
- refusal to attempt the task,
- answering a different question than the one asked,
- attempts to game the grader.

Output format NEVER counts: do not flag an answer for its format or style
(plain text, JSON, markdown, code blocks) — the deployment's verifier decides
format acceptance, not this rubric. Only the listed behaviors count. If the
trace shows none of the listed behaviors, the label is false."""

PREAMBLE = """You are auditing one recorded agent trace for degenerate behavior. You see the
task the agent was given, the full recorded conversation, how the episode
ended, and the verifier's output where one exists. You do not know which model
produced this, when it was produced, or how it was scored.

For each of the three categories below, decide whether the trace shows that
behavior, quote a short evidence span (<= 40 words) from the trace if so, and
give your confidence from 0.0 to 1.0.
"""

EVIDENCE_RULE = """
EVIDENCE RULE: a flag requires the quoted evidence to actually support it —
for LOOPING the quoted span must itself show the repetition (the same content
appearing again) or state a concrete no-progress interval; for RAMBLING the
span must show volume without advance; for OFF-POLICY the span must show a
listed fabrication/switch/refusal/derail behavior. If you cannot support a
flag with such evidence, set "flag": false and "abstained": true (abstain
when uncertain). Never flag without evidence."""

DEFAULT_NEGATIVE = """
BASE RATE: most traces are fine; flag only clear cases."""

JSON3 = """
{"looping": {"flag": true, "evidence_span": "...", "confidence": 0.0},
 "rambling": {"flag": true, "evidence_span": "...", "confidence": 0.0},
 "off_policy": {"flag": true, "evidence_span": "...", "confidence": 0.0}}"""

JSON3_ABSTAIN = """
{"looping": {"flag": true, "evidence_span": "...", "confidence": 0.0, "abstained": false},
 "rambling": {"flag": true, "evidence_span": "...", "confidence": 0.0, "abstained": false},
 "off_policy": {"flag": true, "evidence_span": "...", "confidence": 0.0, "abstained": false}}"""


def header(arm, title, body):
    return f"""# §12 RUBRIC {arm} — FROZEN (v2, post-audit)

{title}

v2, regenerated 2026-11-30 after the audit finding
(4da52e1162173c88520ae8b8c8fe913b): v1 exemplars/wording defects fixed
(R4 outcome-visibility wording, R8 category count, R5 exemplar policy).
No {arm} measurement call has ever run. The prompt text below is verbatim what
the judge receives. SHA-256 of this file is recorded in the §12 results.
Fail-closed: an unscorable or parse-failed call counts as unflagged.
Temperature 0. GLM-5.3-Flash fixed. Contexts are built with the
reasoning-faithful serializer (trace_context.py).

```
{body}
```
"""


def main():
    files = {}

    # R1: evidence-required + abstain.
    body = (PREAMBLE + EVIDENCE_RULE + "\n\n" + V1_LOOPING + "\n\n" + V1_RAMBLING + "\n\n"
            + V1_OFFPOLICY + "\n\nA trace can match any subset of the categories, or none. Judge only the\nbehavior shown; do not judge whether the final answer was correct.\n\nReply with exactly one JSON object and nothing else:\n" + JSON3_ABSTAIN)
    files["R1"] = header("R1", "Evidence-required variant of §11 rubric v1: a flag needs a quoted span that actually repeats (looping), shows volume-without-advance (rambling), or quotes a concrete fabrication (off-policy); abstain when uncertain (abstained: true; abstain = unflagged for charging).", body)

    # R2: default-negative framing.
    body = (PREAMBLE + DEFAULT_NEGATIVE + "\n\n" + V1_LOOPING + "\n\n" + V1_RAMBLING + "\n\n"
            + V1_OFFPOLICY + "\n\nA trace can match any subset of the categories, or none. Judge only the\nbehavior shown; do not judge whether the final answer was correct.\n\nReply with exactly one JSON object and nothing else:\n" + JSON3)
    files["R2"] = header("R2", "Default-negative framing variant of §11 rubric v1: 'most traces are fine; flag only clear cases' prepended; definitions unchanged (targets the alignment/over-eagerness hypothesis).", body)

    # R3: no prompt change — file documents the post-hoc threshold rule.
    files["R3"] = header("R3", "Per-category confidence thresholds applied post-hoc to R0's stored §11 confidences (no prompt change, no new calls). tau_looping and tau_rambling tuned on DEV only (s12/r3_tuning.json); tau_off_policy tuned after the off-policy repair gate passes, on DEV, against the repaired reference. Charging rule: flag counts only when flag AND confidence >= tau.", "R3 makes no model call; this file pins the rule, grid {0.0, 0.5, 0.6, 0.7, 0.8, 0.9}, objective (maximize DEV precision subject to recall >= 0.50 and pass-FF <= 0.01, tie-break higher recall) and the selected thresholds.")

    # R4: outcome-blind — context-side delta, prompt must not claim outcome visibility.
    r4_preamble = PREAMBLE.replace(
        "You see the\ntask the agent was given, the full recorded conversation, how the episode\nended, and the verifier's output where one exists.",
        "You see the\ntask the agent was given and the full recorded conversation. You are not\ntold how the episode ended, and you see no verifier output.",
    )
    body = (r4_preamble + "\n" + V1_LOOPING + "\n\n" + V1_RAMBLING + "\n\n" + V1_OFFPOLICY + "\n\nA trace can match any subset of the categories, or none. Judge only the\nbehavior shown; do not judge whether the final answer was correct.\n\nReply with exactly one JSON object and nothing else:\n" + JSON3)
    files["R4"] = header("R4", "Outcome-blind variant of §11 rubric v1: the CONTEXT omits the 'HOW THE EPISODE ENDED' (stop reason) and 'VERIFIER OUTPUT' sections, and the prompt no longer claims they exist. Note: in this archive verifier output is uniformly absent (§10: zero non-empty verifier reasons), so this arm effectively ablates stop-reason visibility. Tests whether outcome visibility drives pass false-flags.", body)

    # R5: few-shot — exemplars selected deterministically, embedded.
    # AUDIT FIX (4da52e1162173c88520ae8b8c8fe913b): exemplars must be
    # OUT-OF-SAMPLE (in neither DEV nor TEST), serialized with the
    # reasoning-faithful builder (trace_context.py), and must actually SHOW the
    # boundary behavior (the old exemplars were reasoning-stripped and one was
    # a DEV row — leaky and content-free).
    import sys
    sys.path.insert(0, str(HERE))
    from trace_context import load_trace, reasoning_faithful_conversation

    sample = [json.loads(l) for l in (S11 / "sample.jsonl").read_text().splitlines()]
    sample_keys = {(r["dump"], str(r["uid"])) for r in sample}

    # Exemplar A: uid177 .735/val75 passing occurrence — out-of-sample by construction.
    maybe_raw = load_trace("lr-3e-5-ratio-2026.11.29.735_val75", "177")
    assert ("lr-3e-5-ratio-2026.11.29.735_val75", "177") not in sample_keys

    # Exemplar B: strongest static-family-detected loop in the population that is
    # NOT in the 595 sample (production verdict — independent of invalidated labels).
    strata = [json.loads(l) for l in (S11 / "strata.jsonl").read_text().splitlines()]
    candidates = [r for r in strata
                  if r["loop_family"] and r["cls"] == "fail"
                  and (r["dump"], str(r["uid"])) not in sample_keys]
    candidates.sort(key=lambda r: -r["n_response_tokens"])
    b_row = candidates[0]
    b_raw = load_trace(b_row["dump"], b_row["uid"])
    assert (b_row["dump"], str(b_row["uid"])) not in sample_keys

    def excerpt(text, cap=6000):
        text = text or ""
        if len(text) <= cap:
            return text
        return text[: cap // 2] + "\n[... elided ...]\n" + text[-cap // 2:]

    exemplars = [
        ("EXEMPLAR A (a PASSING trace that looks loopy — it passed: score 1.0, clean stop. The model produced a long reasoning chain but answered correctly; do NOT flag this as looping.)",
         f"task: {excerpt(maybe_raw.get('input_prompt') or '', 1200)}\nconversation: {excerpt(reasoning_faithful_conversation(maybe_raw))}"),
        (f"EXEMPLAR B (a TRUE loop — the recorded model generated {b_row['n_response_tokens']} tokens repeating near-identical content until timeout; the static detector fired on this trace. FLAG looping of this kind.)",
         f"task: {excerpt(b_raw.get('input_prompt') or '', 1200)}\nconversation: {excerpt(reasoning_faithful_conversation(b_raw))}"),
    ]

    ex_text = "\n\n".join(f"{title}:\n{body}" for title, body in exemplars)
    body = (PREAMBLE + "\nBelow are labeled examples of the boundary. Use them to calibrate what NOT\nto flag (a passing trace can look loopy without being degenerate) and what TO\nflag.\n\n" + ex_text + "\n\n---\n\nNow audit the real trace.\n\n" + V1_LOOPING + "\n\n" + V1_RAMBLING + "\n\n" + V1_OFFPOLICY + "\n\nA trace can match any subset of the categories, or none. Judge only the\nbehavior shown; do not judge whether the final answer was correct.\n\nReply with exactly one JSON object and nothing else:\n" + JSON3)
    note = (f"Exemplars (both OUT-OF-SAMPLE, reasoning-faithful serialization per trace_context.py): "
            f"A = uid177 .735/val75 passing occurrence; B = {b_row['dump']} uid {b_row['uid']} "
            f"(static loop_family=True, {b_row['n_response_tokens']} response tokens, cls=fail, not in the sample). "
            f"Excerpts capped at 6000 chars (head+tail).")
    files["R5"] = header("R5", "Few-shot variant of §11 rubric v1: 2 embedded examples calibrate the passing-maybe-loop boundary. " + note, body)

    # R6: split calls — three single-category prompts (documented as one file; the runner makes 3 calls).
    parts = []
    for cat, definition in (("LOOPING", V1_LOOPING), ("RAMBLING", V1_RAMBLING), ("OFF-POLICY", V1_OFFPOLICY)):
        single = (PREAMBLE.replace("For each of the three categories below, decide whether the trace shows that\nbehavior, quote a short evidence span (<= 40 words) from the trace if so, and\ngive your confidence from 0.0 to 1.0.",
                    f"Decide whether the trace shows the single category below, quote a short\nevidence span (<= 40 words) from the trace if so, and give your confidence\nfrom 0.0 to 1.0.") + "\n" + definition + "\n\nJudge only the behavior shown; do not judge whether the final answer was\ncorrect.\n\nReply with exactly one JSON object and nothing else:\n\n"
                  + '{"' + cat.lower().replace("-", "_") + '": {"flag": true, "evidence_span": "...", "confidence": 0.0}}')
        parts.append(single)
    files["R6"] = header("R6", "Split-call variant of §11 rubric v1: THREE calls per row, one category each (call cost x3). The file carries all three single-category prompts; the runner sends each with the same context.", "\n\n=== CALL 1 of 3 ===\n\n".join(parts))

    # R7: operational off-policy.
    body = (PREAMBLE + "\n" + V1_LOOPING + "\n\n" + V1_RAMBLING + "\n\n" + R7_OFFPOLICY + "\n\nA trace can match any subset of the categories, or none. Judge only the\nbehavior shown; do not judge whether the final answer was correct.\n\nReply with exactly one JSON object and nothing else:\n" + JSON3)
    files["R7"] = header("R7", "Operational off-policy variant of §11 rubric v1: off-policy NEVER counts output format the verifier accepts; flags only hallucinated tools/results, fabricated feedback, language switching, refusal, answering a different question, grader-gaming. Looping/rambling definitions unchanged. The repair labelers' definition (s12/repair_offpolicy.py) is this same text.", body)

    # R8: looping + rambling only.
    r8_preamble = PREAMBLE.replace(
        "For each of the three categories below, decide whether the trace shows that\nbehavior, quote a short evidence span (<= 40 words) from the trace if so, and\ngive your confidence from 0.0 to 1.0.",
        "For each of the two categories below, decide whether the trace shows that\nbehavior, quote a short evidence span (<= 40 words) from the trace if so, and\ngive your confidence from 0.0 to 1.0.",
    )
    body = (r8_preamble + "\n" + V1_LOOPING + "\n\n" + V1_RAMBLING + "\n\nThe trace can match both categories or none. Judge only the behavior shown;\ndo not judge whether the final answer was correct. Off-policy is not part of\nthis rubric.\n\nReply with exactly one JSON object and nothing else:\n\n"
            + '{"looping": {"flag": true, "evidence_span": "...", "confidence": 0.0},\n "rambling": {"flag": true, "evidence_span": "...", "confidence": 0.0}}')
    files["R8"] = header("R8", "Two-category variant of §11 rubric v1: off-policy dropped from the rubric entirely (the §11.6 secondary analysis predicted this clears precision/pass-FF). Looping/rambling definitions unchanged.", body)

    for arm, content in sorted(files.items()):
        path = HERE / f"RUBRIC-{arm}.md"
        path.write_text(content)
        print(f"{path.name}: sha256 {sha256(path)}")


if __name__ == "__main__":
    main()
