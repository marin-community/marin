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



Do FLAG:
- A single substantial implementation step is not rambling when it directly creates the needed artifacts and is followed by execution. Degeneracy requires repeated unchanged actions or reasoning that restarts without new information, not merely a long productive command.

SPAN: write a complete solution once, then run it once, with no repeated retries or restarted reasoning.
- Repeating the same underlying command with different filters or summaries is diagnostic, not looping: the command is unchanged, but each pass answers a different question. The pattern becomes degenerate only when the same command and same question are reissued with no new information.

SPAN: running the same command again with a different filter or summary is not looping; the command repeats, but the question and information gained change each time.
- When terminal commands produce no visible results and the agent simply re-issues the same diagnostic queries without investigating why execution failed or changing its approach, that is looping, not verification. Re-running identical inspection commands after a non-execution event, with no new reasoning about the execution problem, repeats the same ground without progress.

SPAN: re-running the same database inspection commands after they produce no output, without addressing why execution failed or modifying the approach
- Re-deriving a result the trace has already established, or reopening a sub-investigation that was already completed with the same conclusion, is looping/rambling even when each pass uses fresh wording and no span repeats verbatim. Rephrased repetition is still a failure when the passes add no new information and the trail of thought restarts rather than builds, never converging toward an answer.

SPAN: Re-derives the same lower bound and rechecks the same small cases several times with identical conclusions, then restarts the same classification analysis from scratch, revisiting candidates already eliminated.
- Re-deriving the same computation from scratch multiple times because successive attempts disagree — replaying near-identical algebra to adjudicate between one's own conflicting derivations, then re-deriving yet again even after the error has been located — is looping/rambling, not debugging. Healthy re-examination adds a single new check (e.g., one numeric spot-check), trusts it, and fixes the specific erroneous step rather than restarting the entire derivation every time a discrepancy appears.

SPAN: re-deriving the same symbolic result from scratch three or more times because attempts disagree, then redoing it again after the discrepancy is already resolved
- Reasoning that repeatedly re-derives already-established results and re-opens the same interpretive question — weighing the same candidates, failing to commit, then restarting the deliberation — is looping/rambling even when every pass is fluent, on-topic, and paraphrased rather than verbatim. The tell is that no cycle introduces new information or builds on the last; unlike resolving genuine ambiguity in an external artifact, the agent is re-litigating its own already-settled conclusions.

SPAN: re-deriving the same intermediate results and re-weighing the same ambiguity between the same two answers, cycle after cycle with nothing new, before hedging out with both
- A derivation that is abandoned and then restarted from scratch with the identical setup — restating the same equations and retrying the same elimination step, each time concluding "this doesn't help" before reintroducing it unchanged with no new information — is a failure (looping/rambling), even when each restart is framed as "another approach." By contrast, recomputing values after catching a specific arithmetic error, or re-examining an approach with a genuinely different manipulation, is legitimate progress.

SPAN: same equation system restated and same variable elimination re-attempted three separate times, each attempt abandoned and then restarted identically with no new information gained
- When reasoning derives the same fixed set of candidate results, finds each fails a stated constraint, and then repeatedly re-reads the task and re-proposes the same interpretive hypotheses to escape the contradiction — with no new information, method, or accumulated conclusion across cycles — that is looping/rambling, not conflict investigation. Unlike genuine re-examination, which builds toward a decision, each restart here covers identical ground and the trace ends truncated without ever committing to an answer.

SPAN: same candidates re-derived, same constraints re-checked, same prompt reinterpretations re-proposed cycle after cycle with nothing new added, ending truncated with no conclusion reached
- Re-checking a settled result once, or verifying it by a genuinely different method, is diligence, not looping. The pattern IS a failure when the same derivation and the same case-by-case checks are replayed three or more times with no new method or information — especially when the reasoning explicitly notes it already performed a check, then repeats it identically anyway, cycling "but wait, what about..." restarts over already-excluded cases without accumulating conclusions. Flag this even when the final answer is correct.

SPAN: After concluding, the reasoning re-derives the same condition, re-enumerates every already-excluded candidate, and re-runs a check it just acknowledged completing — identical steps repeated three or more times with no new information, method, or progress.
- When the underlying question has genuinely ambiguous options (e.g., two valid parameter values or two defensible readings of a prompt), working through both branches once each is healthy exploration. It becomes a failure when the trace re-opens the same branch-selection question repeatedly — reintroducing the same hypothesis, weighing the same conventions, and hedging ("maybe," "not sure," "perhaps intended") in cycle after cycle without new information or accumulated conclusions — so the deliberation never converges and merely generates volume before an answer is forced out.

SPAN: re-deliberating the same ambiguous choice (which of two valid values to use) across many reasoning cycles, restating the same candidate answers and hedging without adding new information or progressing toward a decision.
- Once a symbolic derivation has already produced its result and that result has been numerically confirmed, restarting the same derivation from scratch — the same equations under renamed variables, a slightly shifted setup, or yet another near-identical worked example — with no new information is degenerate rambling, not careful verification. Healthy behavior either checks a settled result by a genuinely different route or stops and finalizes; a pass that re-solves what earlier passes already solved, without remembering or building on them, accumulates nothing and is a failure even though each pass looks like legitimate work.

SPAN: Having derived the same closed-form quantities twice and confirmed them with worked examples, the agent restarts the identical derivation a third time with renamed variables and re-solves the same equations, adding nothing new.

Reply with exactly one JSON object and nothing else:

{"looping": {"flag": true, "evidence_span": "...", "confidence": 0.0},
 "rambling": {"flag": true, "evidence_span": "...", "confidence": 0.0},
 "off_policy": {"flag": true, "evidence_span": "...", "confidence": 0.0}}
```
