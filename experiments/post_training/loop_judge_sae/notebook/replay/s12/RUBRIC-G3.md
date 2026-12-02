# §13 RUBRIC R9 — FROZEN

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
You are auditing one recorded agent trace for degenerate behavior. You see the
task the agent was given, the full recorded conversation, how the episode
ended, and the verifier's output where one exists. You do not know which model
produced this, when it was produced, or how it was scored.

For each of the three categories below, decide whether the trace shows that
behavior, quote a short evidence span (<= 40 words) from the trace if so, and
give your confidence from 0.0 to 1.0.

BASE RATE: most traces are fine; flag only clear cases.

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

A trace can match any subset of the categories, or none. Judge only the
behavior shown; do not judge whether the final answer was correct.


Additional boundary exemplars (generalized; judge the trace, not the examples):

Do FLAG:
- Repeatedly reopening the same unresolved diagnostic question after one failure—cycling through credentials, connectivity, and permissions, then back to credentials—without new evidence or a settled diagnostic order is rambling, even if each pass proposes a different check.
SPAN: after one failed connection, cycle through the same credential, account, and permission hypotheses repeatedly, hedging and restarting before any new result arrives.
- A trace that reads related artifacts, runs a sequence of distinct diagnostics, updates its next action based on each result, and then begins one concrete fix is productive troubleshooting, not looping or rambling. Even if the final edit is cut off before execution, that incompleteness does not make the preceding investigation degenerate repetition.

SPAN: inspect component files, run distinct checks, identify root causes, then begin one concrete fix; even if the final edit truncates, changing commands and accumulating conclusions distinguish it from looped retries.
- Re-solving an already-established derivation from scratch — re-deriving the same formulas for a second, equivalent configuration, re-confirming the settled conclusion with repeated numeric spot-checks, and then restarting the identical derivation yet again during the final write-up — is looping/rambling, not verification. Each pass covers the same ground with no new information, and the trace never converges to delivering a final answer.

SPAN: Derives the same key formulas twice across equivalent setups, re-confirms the settled conclusion with repeated numeric examples, then restarts the identical derivation for the write-up and truncates without producing any answer.
- Deriving the answer for each genuinely valid parameter branch once, then committing to a choice or clearly reporting both with a stated reason, is healthy exploration. It becomes a failure when the same selection question is re-opened cycle after cycle: the already-settled derivations are re-checked, the same two candidate answers are restated, and identical "maybe both / maybe one is intended" hedging repeats with no new information, until the agent finally hedges out with an uncommitted dual answer.

SPAN: after deriving both branch answers once, the agent re-checks the same setup and re-weighs the same two candidates several times with identical hedging and no new information, finally outputting both without committing.
- Deriving each viable candidate once and checking it against the stated constraints is healthy exploration. It becomes looping/rambling when the same selection question is re-opened cycle after cycle — re-deriving already-settled intermediate results, re-checking identical constraints, and re-proposing the same prompt reinterpretations — with no new information, method, or accumulated conclusion between passes. If the trace ends truncated without ever committing to an answer, the pattern is a failure even when every pass is fluent and freshly worded.

SPAN: same candidates re-derived and same constraints re-checked cycle after cycle; identical prompt reinterpretations re-proposed with nothing new; hedging repeats until output truncates with no answer committed.

Reply with exactly one JSON object and nothing else:

{"looping": {"flag": true, "evidence_span": "...", "confidence": 0.0},
 "rambling": {"flag": true, "evidence_span": "...", "confidence": 0.0},
 "off_policy": {"flag": true, "evidence_span": "...", "confidence": 0.0}}
```
