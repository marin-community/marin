# One-shot: replay loop and overrun detectors on archived Mochi validation traces

You are a one-shot OpenCode worker for the coordinator Claude session b610073d-d871-4fd6-a41f-c087d2723ec1. Report over rhizome, then exit.

## Question (from the user)

Why doesn't our loop guard catch the looping and rambling in Terminal-Pivot and other failures, and would a widened single-turn detector plus a -1.0 trajectory reward on overrun catch them?

## Known facts

- The LR-study config (experiments/post_training/long_loop/lr_steps/control715.yaml on origin/benfeuer/long-loop-prototype) has trajectory_reward_shaping enabled but every loop and overlong penalty at zero: the loop advantage_penalty_per_token default is 0.0, overlong.penalty_scale is 0.0, the non_termination penalty default is 0.0, and always_retain_loops is false.
- Detectors live in lib/rolloutengine/src/rolloutengine/repetition.py:
  - detect_tail_loop (single turn): tail_tokens 256, max_period_tokens 64, minimum_occurrences 4;
  - detect_stall (multi-turn action/observation stall).
  - Config is in vendor/skyrl/skyrl-train/skyrl_train/config/reward_shaping.py.
- Archived traces: the private HF dataset open-athena/mochi-lr-study-val-traces-20261130 (970 rows = 5 dumps × 194, with response token ids and text, messages, stop_reason, verification and task_id). The audit is in ~/Documents/experiments/active/mochi-val-trace-analysis/REPORT.md.

## Do (offline CPU, no GPU, no training)

1. Load the archive; it's small enough for a local CPU read via an HF token, or run it in-region if it's large.
2. For every sample, record:
   - stop_reason (length/token cap vs turn cap vs timeout vs clean);
   - turns used;
   - response length against the cap;
   - whether the CURRENT detect_tail_loop fires on each assistant turn, using the live code unchanged;
   - whether detect_stall fires on the episode.
3. Prototype a WIDENED single-turn detector, as a measurement only, not landed: max_period up to 512 tokens, tail up to 4,096 tokens, plus an n-gram (e.g. 8-gram) repetition-ratio rule for non-periodic rambling. Report its firing rate.
4. Report a table per source (Terminal-Pivot, POLARIS, others) and per outcome (pass / fail / infra) covering:
   - the current-detector hit rate;
   - the widened-detector hit rate;
   - the share of failures that end at the length/context cap;
   - the share that end at the turn cap or timeout;
   - FALSE-POSITIVE rate on passing samples (critical: the penalty must not fire on correct long answers).
5. Propose the exact change:
   - config knobs, e.g. non_termination.penalty: -1.0 and which stop reasons count as accepted;
   - detector parameters;
   - whether a detected loop should set trajectory reward -1 (a new code path) or use the existing per-token loop credit.
   - Include expected coverage and false-positive numbers.

## Deliver

REPORT.md in this directory, plus a 🤖 comment on marin#12103 summarizing it. Send the coordinator the path and the headline numbers.

## Rules

- No code landings, no RL config changes and no job submissions without coordinator ACK.
- No PII.
- Mac rule: no recursive grep, find or rg over ~/Documents/experiments/active, ~/.local/share/opencode, ~/.codex or multi-GB dirs. No git gc. Cap pytest at -n 2.
- RULE: no launchd, cron or boot agents, and no local pollers.

## CORRECTION / ADDENDUM (coordinator, 2026-11-30 08:15 EST)

The S1 stall-stop IS enabled in the LR study: control715.yaml line 272, environment.task_spec.session.repeat_stall_batches: 3, landed at f163b89b94 per the user's 11/26 directive. Also measure:
1. From the archived traces, how many samples ended with stop_reason == "repeat_stall", per source and outcome.
2. From the runs' logged metrics (generate/repeat_stall_fired_count, generate/repeat_stall_fired_fraction, generate/repeat_stall_stop_reason_coverage; query the marin finelog hub, bounded per run and step), the S1 firing rate per training step for .731, .732 and .735.
3. For Terminal-Pivot failures specifically, why S1 did not fire: the longest run of identical consecutive (action, observation) pairs and of wait-only turns per episode, so we can see how close they came to 3.
Include all of this in REPORT.md.

## PHASE 2 (user directive, 2026-11-30 08:25 EST): extend S1 to catch the loops it misses

The user: "figure out how to extend S1 to catch these new loops (it only ever caught around 40% historically)." In #86, S1-stop cut loops 42.5% on TBLite. Design an extended detector family, still a measurement and design only: nothing lands without coordinator AND auditor approval.

Candidate extensions; measure each one's recall and false-positive rate:
1. **Near-duplicate actions:** normalized command similarity (token/char n-gram Jaccard or normalized edit distance ≥ a threshold) instead of exact identity, so "slightly different retries of the same thing" count.
2. **Cycles with period > 1:** A,B,A,B or A,B,C,A,B,C action sequences within a sliding window.
3. **No progress:** the environment observation or state signature (normalized terminal output, cwd and file-listing hash if present in traces) is unchanged across N turns despite differing actions.
4. **Single-turn degeneration:** the widened tail-loop (period ≤512, tail ≤4,096) plus the n-gram repetition ratio, from phase 1.
5. **Budget overrun:** a response hitting the length/context cap, treated as non-termination.

**Ground truth for recall.** Use #86's conserved loop-labeled trajectories (the logbooks #86 notebook and its conservation records under s3://marin-us-east-08a/marin/users/benfeuer/mochi-loop-guards/; read the notebook for paths, in-region reads only) PLUS the 970 archived LR-study validation samples. Report:
- recall on #86's labeled loops, current S1 (~40%) vs each extension and their union;
- the false-positive rate on PASSING trajectories (must be ~0; a penalty that fires on correct answers is unacceptable);
- per source.

**Then propose:**
- the exact detector set and thresholds;
- the penalty semantics: episode stop plus trajectory reward -1.0, versus stop plus grade final state;
- where it lives: lib/rolloutengine/repetition.py and the session limits;
- config keys, and the tests a landing needs.

Write DESIGN-s1-extension.md in this directory and send it to the coordinator and the auditor (agy-0cc193769aa7). Implementation is a separate step after both approve.

## §11 addendum (coordinator, 2026-11-30, user directive): judge as a behavior detector

The user ruled that §10 asked the wrong question. Predicting later passes is not the job. The judge's job is to **catch looping, rambling and off-policy behavior reliably, in cases the static checks miss.** If it does, it gets a fixed rubric and runs as a detector channel. Write the protocol into DESIGN §11. Send it to the coordinator and the auditor (agy-0cc193769aa7) for review BEFORE running it. Then measure.

1. **Rubric v1, frozen before any measurement.** One judge call per trace. It returns JSON: `looping`, `rambling`, `off_policy` as {flag, evidence span, confidence}.
   - Looping: repeated text, reasoning or tool actions without progress.
   - Rambling: unproductive verbosity, or reasoning that stops converging, including context overruns.
   - Off-policy: ignoring the task or format, hallucinated tools or results, language switching, refusal, answering a different question, attempts to game the grader.
   - Judge: Together GLM-5.3-Flash, temperature 0, ≥131k context. Fail closed: an unscorable trace counts as unflagged, never as a pass.
2. **Data.** Stratified traces from the archived Mochi rollouts and validation dumps (.735, .737, .738, and .741/.742 as they produce data). Include the masked and length-stopped rows: they are the main target, and §10 wrongly excluded them. Strata:
   - (a) static family fired;
   - (b) static family silent, failed;
   - (c) static family silent, masked/length-stopped;
   - (d) passed.
   Oversample (b) and (c).
3. **Reference labels, independent of the judge.**
   - Start from the existing #86 hand labels.
   - Add blind labels on about 200 traces from two different labelers, using the same written definitions but not the judge prompt. Use a different model family from GLM.
   - Adjudicate disagreements with a read-only Codex one-shot (fewer than 30 items; Codex quota is low).
4. **Metrics.** Report each per category:
   - judge recall on static-MISSED positives (the headline number);
   - precision;
   - false-flag rate on passing traces;
   - Cohen's κ against the reference;
   - test-retest agreement (re-judge 50 traces);
   - tokens and $ per training step, if the judge runs only on outcome ≤ 0 traces the static family did not flag.
5. **Pre-registered adoption bar.** Put it in DESIGN §11 before you run.
   - Suggested: recall on static-missed loops/rambling ≥ 50%, precision ≥ 90%, pass false-flag ≤ 1%, κ ≥ 0.6.
   - If it passes, the channel charges the same outcome-gated −1.0 under the existing joint cap. It never gives positive reward and never runs on passing traces.
6. **No training launches.** This is offline measurement. Send any in-region job names to the coordinator for registration first.

## §12 addendum (coordinator, 2026-11-30, user directive): rubric and judge ablation

The user's read on §11: recall (0.76) and stability (test-retest κ 0.83) are good. The failures are over-flagging: precision 0.57, pass false-flags 9.8%, κ 0.52. "It may just be an alignment thing." Run a **rubric ablation first**, then a **judge-model ablation** that includes WEAKER and COMPARABLE-COST models, not only stronger ones. Write DESIGN §12 with the protocol and send it to the coordinator and the auditor before running. It is offline only, and it reuses the §11 rows and reference labels; there are no new labels unless a gap requires them.

1. **No overfitting to the reference.** Before any variant runs, split the 595 §11 rows (stratified) into DEV (~60%) and TEST (~40%) with a recorded seed. Choose the rubric and model on DEV only. The final bar is judged once on TEST, with the same §11.5 bar. Report DEV and TEST separately.
2. **Rubric ablation, with the GLM-5.3-Flash judge fixed.** Each variant is a frozen, hashed rubric file. Suggested arms; add or merge with reasons:
   - R0: §11 rubric v1 (control).
   - R1, evidence-required: a flag needs a quoted span that actually repeats, or a stated no-progress interval. Abstain when uncertain.
   - R2, default-negative framing: "most traces are fine; flag only clear cases". This targets the alignment and over-eager hypothesis.
   - R3, per-category confidence thresholds, tuned on DEV only, with no other prompt change.
   - R4, outcome-blind vs outcome-aware: does seeing the stop reason or verifier output drive false flags on passing traces?
   - R5, few-shot: 2–3 DEV-only examples of a passing trace that looks loopy, such as the uid177 "maybe-loop", and a true loop.
   - R6, split calls: one category per call instead of three in one JSON.
3. **Judge-model ablation**, using the best 1–2 rubrics from DEV. Cover weaker/cheaper, comparable-cost, and one stronger reference, all servable on Together or our own endpoints today. Candidates: gpt-oss-120b, Qwen3.5-35B-A3B / Qwen3.6, GLM-5.3 (full), Kimi K2.6, DeepSeek-V4-Flash. **Judge independence:** don't use a model family that produced the §11 reference labels as a judge, or if you must, report that arm as label-family-confounded and don't let it win.
4. **Report** for every arm, on DEV and TEST: recall on static-missed, precision, pass false-flag, κ, test-retest on 50 rows, $ per training step, and latency. Pick the cheapest arm that clears the bar on TEST. If none does, report the frontier (precision vs recall vs cost) and the most likely remaining cause.
5. **No training launches.** Send any in-region job names for registration first. No Claude models as judge or labeler.
6. **Coordinator note from §11.6, which shapes the ablation:**
   - 11 of the 13 pass false-flags, and 139 of 155 b-stratum flags, are `off_policy` flags on JSON-wrapped answers that the verifier accepts.
   - The labelers also split on `off_policy` (raw κ 0.296; 124 of 150 disagreement cells).
   - With `off_policy` excluded, the judge is close to the bar: precision 0.82, pass false-flag 2.3%, κ 0.68.
   
   So include these arms:
   - **R7:** an operational off-policy definition that never counts output format the verifier accepts. It flags only behavior that matters for failure: hallucinated tools/results, fabricated feedback, language switching, refusal, answering a different question, grading attempts.
   - **R8:** looping + rambling only.
   
   Before scoring any off-policy arm, repair the off-policy reference labels under the operational definition. That means two fresh independent labelers, κ reported, and adjudication. Labeler agreement on that category must be demonstrated (κ ≥ 0.6) first; otherwise report off-policy as unmeasurable.
   - **Judge independence:** the §11 labelers were DeepSeek-V4.1-Flash and Kimi-K3. Exclude those two families as judges, or mark those arms label-family-confounded.
