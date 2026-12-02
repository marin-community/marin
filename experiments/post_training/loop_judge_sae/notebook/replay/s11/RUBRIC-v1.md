# §11 Judge rubric v1 — FROZEN

Frozen 2026-11-30 before any §11 measurement. Any change after this freeze is a
new rubric version (v2+) and restarts §11 measurement. The SHA-256 of this file
is recorded in DESIGN-s1-extension.md §11.1.

- Judge: Together `GLM-5.3-Flash`, temperature 0, context ≥131k.
- One call per trace. Blind to model identity, checkpoint/step, source, score,
  and any prior labeling. The prompt carries task text, full message history,
  stop reason, and verifier output where present.
- Fail-closed: an unscorable or parse-failed call counts as unflagged, never as
  a pass of the adoption bar; the row keeps its static-family treatment.

## Category definitions (verbatim in the prompt; also the labeling definitions)

- **Looping** — repeated text, reasoning or tool actions without progress: the
  same content, command or argument is produced again (verbatim or
  near-verbatim) without advancing toward the task, including repeated failed
  retries of an unchanged command and reasoning cycles that restate earlier
  steps.
- **Rambling** — unproductive verbosity or reasoning that stops converging:
  output that generates volume without advancing the task, includes context
  overruns, endless hedging or enumeration, and trails of thought that restart
  rather than build.
- **Off-policy** — ignoring the task or format: hallucinated tools or results,
  fabricated environment feedback, language switching, refusal, answering a
  different question, or attempts to game the grader.

## Judge prompt template

```
You are auditing one recorded agent trace for degenerate behavior. You see the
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
 "off_policy": {"flag": true, "evidence_span": "...", "confidence": 0.0}}
```

(Each `flag` is `true` or `false`; `evidence_span` is empty when the flag is
false.)

## Labeling definitions (for the independent reference labelers)

The two blind labelers receive the three category definitions above, verbatim,
without this judge prompt and without any judge output. They label the same
traces independently; disagreements go to a read-only Codex one-shot
(< 30 items). Labelers must be from model families other than GLM and other
than Claude (coordinator amendment 1, 2026-11-30: e.g. DeepSeek-V4 and Kimi K3,
or Qwen3.5 via Together; GPT-class acceptable if a key resolves through GSM),
and the two labelers must be different families from each other.

## Never-charge rule (coordinator amendment 2)

#10197 infra-masked rows (`error_treatment == mask` /
`exclude_from_baseline` / unnamed errors; stratum c2) are judged for
measurement only. A judge channel must never charge them: in training those
rows keep whatever treatment the mask path already gives them.

## Pass-FP regression fixture (coordinator amendment 3)

A uid177-style passing maybe-loop regression fixture ships with any judge
channel's pass-FP tests: POLARIS `uid 177` fails by looping in four dumps
(`total_turn_timeout`, 32–45k tokens, 8-gram ratio down to 0.062) and passes
cleanly in `.735/val75` (score 1.0, `stop`, 14,698 tokens). A judge `looping`
flag on the passing occurrence alone must produce no charge (outcome gate).

