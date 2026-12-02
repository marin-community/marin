# §12 RUBRIC R2L — FROZEN (v1, 2026-12-01)

R2 minus OFF-POLICY: the default-negative framing variant with the off-policy
category dropped entirely (its definition and its JSON key). The verdict
carries only looping and rambling. The rationale: the lane does not use
off-policy scores, and the category may be steering the judge toward flags
(coordinator directive, user-approved). Control: R8 (R0's framing minus
off-policy, two categories) — so R2L vs R8 isolates the default-negative
framing on the same two-category verdict shape.

Derived from RUBRIC-R2.md (sha256 7edc4995430f81bc… at derivation) by
deletion only: the prompt text below is R2's text verbatim minus the
OFF-POLICY block and the off_policy JSON key. Fail-closed: an unscorable or
parse-failed call counts as unflagged. GLM-5.3-Flash fixed. Sampling is
per-era (endpoint-default / card via the §12.13 bridge); the exact JudgeSpec
per arm is recorded in the §12 tables. Contexts are built with the
reasoning-faithful serializer (trace_context.py). Cells already run with
off-policy in the prompt stay in the record as measured.

```
You are auditing one recorded agent trace for degenerate behavior. You see the
task the agent was given, the full recorded conversation, how the episode
ended, and the verifier's output where one exists. You do not know which model
produced this, when it was produced, or how it was scored.

For each of the two categories below, decide whether the trace shows that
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

A trace can match any subset of the categories, or none. Judge only the
behavior shown; do not judge whether the final answer was correct.

Reply with exactly one JSON object and nothing else:

{"looping": {"flag": true, "evidence_span": "...", "confidence": 0.0},
 "rambling": {"flag": true, "evidence_span": "...", "confidence": 0.0}}
```
