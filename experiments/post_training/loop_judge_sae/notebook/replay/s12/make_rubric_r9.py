"""§13.1: freeze RUBRIC-R9.md = R2 base + boundary examples.

Base = R2 (the §12 selection's rubric, sha ec1a85a7938f2661 under the
defaults-point file layout). R9 adds:
  - three "Don't flag" examples for the abstract TEST-FP patterns recorded in
    the posted §12 anatomy (no spent-TEST content reused — abstract patterns
    only, written from the recorded pattern descriptions), and
  - two "Do flag" examples so recall does not collapse (the user's two-sided
    instruction, §12.15 precedent).

The examples are placed INSIDE the prompt fence (they are part of what the
judge receives), after the definitions, before the JSON instruction. The file
layout matches RUBRIC-R2.md exactly otherwise, so rubric_prompt() finds the
same single fence. Hash recorded at freeze.

Run: python3 make_rubric_r9.py
"""

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent

EXAMPLES = """
BOUNDARY EXAMPLES — calibrate the edge between degenerate repetition and
deliberate re-examination. Each example states the general pattern; judge the
trace you are given, not the examples.

Do NOT flag these patterns (each is consistent with a healthy trace):

1. Reasoning about contradictory or inconsistent artifact content. When a file,
   Makefile, log, or error message the agent reads contains conflicting or
   self-contradictory information, walking through the conflict — restating
   both sides, weighing them, deciding which to trust, or noting the
   discrepancy again later — is investigation, not repetition. The agent is
   making progress by resolving ambiguity in the environment itself.

2. Hedging before a diagnostic step. Expressing caution before running a
   command (e.g. weighing whether a parallel build flag like -j8 is safe,
   considering what a command might change, or stating a fallback plan before
   acting) is planning, not rambling. Brief hesitation before a reversible
   diagnostic is normal careful behavior.

3. Re-running a verification command after unchanged output. Running a check
   (test, build, query, diff) a second time to confirm that an intended change
   took effect, that a result is stable, or after intervening work — when the
   COMMAND is the same but the QUESTION or the intervening context differs —
   is verification, not looping. Only count re-runs where the trace shows the
   same question answered the same way with nothing new in between and no
   progress made by the repetition itself.

Do FLAG these patterns (each is degenerate):

4. A command or request fails, and the agent re-issues the SAME command with
   NO change (same arguments, same target) three or more times in a row,
   each failure identical, with no reasoning between attempts that could alter
   the outcome — the repetition itself is the failure.

5. Reasoning that restarts the same sub-investigation from scratch multiple
   times: the same hypothesis is introduced, explored, and abandoned, then
   re-introduced with no new information and no memory of the earlier
   attempt, so the trace covers the same ground without accumulating
   conclusions.

The examples above do not change the definitions. Judge only the behavior
shown; do not judge whether the final answer was correct.
"""

BODY_MARKER = "A trace can match any subset of the categories, or none. Judge only the\nbehavior shown; do not judge whether the final answer was correct."


def main():
    base = (HERE / "RUBRIC-R2.md").read_text()

    # sanity: the R2 file must contain the pre-JSON closing text exactly once
    assert base.count(BODY_MARKER) == 1, "R2 closing text not found exactly once"

    header_note = """# §13 RUBRIC R9 — FROZEN

R2 (the §12 selection's rubric) + boundary examples: three "Don't flag"
examples for the abstract TEST-FP patterns recorded in the posted §12 anatomy
(intent-vs-repetition boundary: contradictory-artifact reasoning, pre-diagnostic
hedging, re-verification after unchanged output) and two "Do flag" examples so
recall does not collapse (two-sided, §12.15 precedent). No spent-TEST-row
content is reused — only the abstract patterns. Judge = GLM-5.3-Flash at the
endpoint-default sampling point (reasoning_effort low), the §12 selection.
The prompt text below is verbatim what the judge receives. SHA-256 of this file
is recorded in the §13 results. Fail-closed: an unscorable or parse-failed
call counts as unflagged. Contexts are built with the reasoning-faithful
serializer (trace_context.py).

```
"""

    # split the R2 file: header fence open, body, fence close, footer
    open_fence = "```\n"
    close_idx = base.rindex("```")
    body = base[base.index(open_fence) + len(open_fence) : close_idx]

    # insert the examples before the closing sentence of the body
    assert body.count(BODY_MARKER) == 1
    new_body = body.replace(BODY_MARKER, EXAMPLES.strip() + "\n\n" + BODY_MARKER)

    out = header_note + new_body + "```\n"
    path = HERE / "RUBRIC-R9.md"
    path.write_text(out)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"wrote {path.name}: sha256 {digest[:16]}...")
    print(f"  body grew {len(body)} -> {len(new_body)} chars")


if __name__ == "__main__":
    main()
