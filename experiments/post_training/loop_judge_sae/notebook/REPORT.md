# Loop/overrun detector replay on archived Mochi LR-study validation traces

2026-11-30 · one-shot lane `mochi-loop-detector-replay` for coordinator session `b610073d` · measurement only, nothing landed.

## Question

Why doesn't our loop guard catch the looping and rambling in Terminal-Pivot and other failures, and would a widened single-turn detector plus a −1.0 trajectory reward on overrun catch them?

## Data and method

- **Archive:** `open-athena/mochi-lr-study-val-traces-20261130` (private HF), 970 rows = 5 dumps × 194 validation rows: `lr-3e-5-2026.11.28.732/val50`, `lr-3e-5-ratio-2026.11.29.735/{step0,val50,val75}`, `lr-s-150-2026.11.28.731/val100` (~31 MB parquet, read locally over HF with a token).
- **Live code, unchanged:** `lib/rolloutengine/src/rolloutengine/repetition.py` and its Terminus XML parser, extracted from `origin/benfeuer/long-loop-prototype` byte-identical (`shasum 593216ba9c5d50e852b149a0b75c55ee234d3a1f` verified against `git show`) and imported as-is. `detect_tail_loop` (tail 256 / max period 64 / min occurrences 4) and `detect_stall` run unmodified.
- **Fields:** `response_token_ids` is the *final turn's* raw generation ending `<|eot_id|>` (verified: decodes byte-identical to `output_response` on single-turn rows). Per-turn replay re-tokenizes earlier assistant messages with the adopted tokenizer (`marin-community/marin-tokenizer-tools@3f6879ac`); 58/61 Terminal-Pivot final turns re-tokenize exactly, the rest differ only by the `<|start_think|>` span the messages strip.
- **Outcome classes:** pass = `score > 0` (465); infra = `error_treatment=mask` or `TaskMachineError`/`VerifierRuntimeError` (53 = 45 machine + 8 grader crashes); fail = everything else (452). Unlike the audit — which parked POLARIS turn-timeouts in its infra-leaning class — timeouts sit in *fail* here because they are exactly what a non-termination penalty targets; stop reason is reported alongside so nothing is hidden.
- **Loss masks are not in the dumps**, so the replay uses an all-active mask. These rows are single-model-turn responses, so this matches production's "last trainable segment" semantics.

## Headline answers

1. **The current guard cannot see these failures, structurally.** `detect_tail_loop` fires on 7/452 failures (1.5%), `detect_stall` on 0/970 episodes. Widening period/tail (512/4096/4) lifts this to 12/452 (2.7%) and Terminal-Pivot stays at **0/247**.
2. **Terminal-Pivot loops are cross-turn and paraphrased.** Final-turn 8-gram distinct ratios: fails median 0.924, passes median 1.000 — there is *no within-turn repetition signal at all*. Each turn is one ~300-token JSON command batch; the "looping" is running similar commands across many turns with varying text. No exact or near-duplicate `(action, observation)` repetition ever reaches S1's window of 3 (longest identical run: 2, in 5/247 fails; longest near-duplicate run ≥0.8 Jaccard: 3, in 5/247).
3. **POLARIS overrun loops are real token loops — killed mid-period by the wall clock.** Timeouts show verbatim runaway tails ("What about 2+2+2+2+2+1? No." ×40; "1 1 1 1 …"; an alternating pair), 8-gram ratios ≤0.005. `detect_tail_loop` misses most of them because it requires the periodic suffix to **align exactly with the final token**, and `total_turn_timeout` truncates the last period mid-phrase. A non-anchored variant (a ≥4× periodic run *anywhere* in the last 4,096 tokens) catches 28/452 vs 12 — but fires on 22/465 *passes*, because correct long answers legitimately contain periodic runs.
4. **A −1.0 trajectory reward on overrun is clean and effective.** 85/452 failures (18.8%) end at `total_turn_timeout`; **zero** passes do (all 465 passes end `stop`). `non_termination.penalty: 1.0` (config stores the magnitude and applies −penalty) is false-positive-free *by construction* on this archive. In training it also flips RLOO's `rloo_n_filter_zero_reward_groups` behavior: all-fail groups that are currently dropped become trainable with negative advantage on the looping samples.
5. **Length penalties are not safe:** 24 POLARIS *passes* (6.5%) are ≥24,576-token correct single turns (one Ultra pass is 40,612 tokens of correct Hanoi with per-move stack tracking). `overlong.penalty_scale` must stay 0; no row in the archive ends at a hard token cap (no `length` stop reason exists — overruns end at the wall clock instead), and the 128-turn cap is never reached (max 46 turns).

**Runtime correction (2026-11-30, after this replay):** Terminal-Pivot runs **single-turn** in the runtime (routed `nonagentic`): the multi-turn conversations in the dumps are replayed dataset history, not live model turns, and each episode is one generation continuing the recorded prefix. Headline 2's "cross-turn looping" framing therefore describes replayed input, not live behavior — TP is not a live looping target, its stall near-miss runs are measurements of recorded content a live guard would never see, and the loop family's live targets are the POLARIS/Ultra single-turn overruns and the agentic sources. The TP measurements above stand as archive facts; their interpretation changes accordingly.

## Outcome × stop reason

| outcome | n | stop | total_turn_timeout | error |
|---|---:|---:|---:|---:|
| pass | 465 | 465 | 0 | 0 |
| fail | 452 | 367 | 85 | 0 |
| infra | 53 | 8 | 0 | 45 |

## Per-source, per-outcome detector table

"current" = `detect_tail_loop` as deployed (256/64/4, final turn); "widened" = 512/4096/4 end-anchored; "non-anchored" = ≥4× periodic run anywhere in the last 4,096 tokens (prototype); "8-gram<0.5" = distinct-8-gram ratio over the final turn (≥64 tokens); timeout / ≥24.5k = shares of rows ending at `total_turn_timeout` / with final turns ≥ 24,576 tokens; turn-cap = rows at 128 turns (0 everywhere).

| source | outcome | n | current | widened | non-anchored | 8-gram<0.5 | timeout | ≥24.5k tok | turn-cap |
|---|---|---:|---|---|---|---|---|---|---|
| POLARIS | pass | 371 | 0 (0.0%) | 0 (0.0%) | 16 (4.3%) | 0 (0.0%) | 0 (0.0%) | 24 (6.5%) | 0 |
| POLARIS | fail | 196 | 7 (3.6%) | 11 (5.6%) | 23 (11.7%) | 26 (13.3%) | 80 (40.8%) | 93 (47.4%) | 0 |
| POLARIS | infra | 8 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 2 (25.0%) | 0 |
| Terminal-Pivot | pass | 58 | 0 (0.0%) | 0 (0.0%) | 1 (1.7%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 |
| Terminal-Pivot | fail | 247 | 0 (0.0%) | 0 (0.0%) | 4 (1.6%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 |
| Ultra-Blends | pass | 36 | 0 (0.0%) | 0 (0.0%) | 5 (13.9%) | 4 (11.1%) | 0 (0.0%) | 1 (2.8%) | 0 |
| Ultra-Blends | fail | 4 | 0 (0.0%) | 1 (25.0%) | 1 (25.0%) | 4 (100.0%) | 3 (75.0%) | 3 (75.0%) | 0 |
| Ultra-Blends | infra | 45 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 |
| HARDMath | fail | 5 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 2 (40.0%) | 4 (80.0%) | 0 |
| **ALL** | **pass** | **465** | **0 (0.0%)** | **0 (0.0%)** | **22 (4.7%)** | **4 (0.9%)** | **0 (0.0%)** | **25 (5.4%)** | **0** |
| **ALL** | **fail** | **452** | **7 (1.5%)** | **12 (2.7%)** | **28 (6.2%)** | **30 (6.6%)** | **85 (18.8%)** | **100 (22.1%)** | **0** |
| **ALL** | **infra** | **53** | **0 (0.0%)** | **0 (0.0%)** | **0 (0.0%)** | **0 (0.0%)** | **0 (0.0%)** | **2 (3.8%)** | **0** |

Family unions on failures / false positives on passes:

| family | fail hits | pass FP |
|---|---|---|
| widened, end-anchored (512/4096/4) | 12/452 (2.7%) | 0/465 (0.00%) |
| widened + non-anchored | 28/452 (6.2%) | 22/465 (4.73%) |
| non-anchored ∪ 8-gram<0.5 | 47/452 (10.4%) | 26/465 (5.59%) |
| **timeout −1.0 (`non_termination`)** | **85/452 (18.8%)** | **0/465 (0.00%)** |
| timeout ∪ widened ∪ non-anchored ∪ 8-gram ∪ near-dup, **outcome-gated** | **98/452 (21.7%)** (110/452 = 24.3% with the non-anchored variant) | **0/465 (0.00% by gate; 8/465 ungated)** |

The four pass FPs of the 8-gram rule are all one task — Ultra `uid 16`, a **correct** 7-disk Tower-of-Hanoi answer (score 1.0 in 4 dumps; 8,261–40,612 tokens) whose per-move stack-tracking lines are legitimately near-periodic (distinct-8-gram ratio 0.185–0.364). The same uid *fails* in one dump (11,291 tokens) — n=1 per dump, but it is exactly the "correct long answer" the brief warns about. Outcome gating (only charge when the sample already failed) zeroes it by construction.

## Why the current guard misses — five structural reasons

1. **Single-turn scope.** Production charges only the final trainable segment of the trajectory's final row. Terminal-Pivot rambling lives *across* turns; a single turn is one short JSON command batch and contains no exact ≥4× repetition (0/247 even widened).
2. **End-anchored exact periodicity.** `detect_tail_loop` walks periods that must tile exactly back from the last token. Wall-clock timeouts truncate the last period mid-phrase, so the strongest loops in the archive (POLARIS timeouts, 8-gram ratios ≤0.005) mostly evade it (12/85 fired). This is a one-line-insight fix (non-anchored window search) — but see the FP cost above.
3. **Tail geometry.** 256 trainable tokens / period ≤64 / 4 occurrences requires the loop inside the last 256 tokens of the final segment. Median failing POLARIS responses are 6,410 tokens; any loop buried deeper than 256 tokens from the end is invisible, and a loop followed by even one fresh sentence breaks the suffix.
4. **S1's exactness.** `detect_stall` needs 3 identical `(action, observation)` pairs. In 970 episodes the longest identical run anywhere is 2 (5 Terminal-Pivot fails); near-duplicate runs (≥0.8 char-3-gram Jaccard on both sides) reach 3 in only 5/247. Terminal-Pivot varies both its commands and their outputs almost every turn — "looping" here is semantic (re-verifying, re-reading, re-attempting), not mechanical.
5. **Many failures aren't loops at all.** 185/247 Terminal-Pivot failures end with `task_complete: false` and a real pending command batch (217/247 end with real commands) — non-completion, not repetition. Terminal-Pivot has zero timeouts and never touches the turn cap: the model ends each turn cleanly and the episode terminates with `stop_reason=stop` after up to 46 turns (cap 128). No repetition detector can or should fire on most of this mass; it is a termination/completion-shape problem (see the audit's fix #7).

Near-miss detail for Terminal-Pivot failures (n=247; addendum item 3):

| longest run per episode | identical (action, obs) | near-dup ≥0.8 (action, obs) | wait-only turns | identical observations |
|---|---|---|---|---|
| 0 (too few pairs) | 30 | 30 | 225 | 30 |
| 1 | 212 | 203 | 10 | 205 |
| 2 | **5** | 9 | 8 | 3 |
| 3 | 0 | **5** | **4** | 4 |
| 4–5 | 0 | 0 | 0 | 5 |

S1 required 3: five fails are exactly one repeat short; four more have 3 consecutive wait-only turns (S1 excludes wait-only by design — correctly, since polling is legitimate, though a 3× wait-run ending an episode is a plausible "stuck" signal worth watching).

## Addendum: is S1 enabled and does it fire?

**In the archived traces: 0/970** samples ended with `stop_reason == "repeat_stall"` — zero in every source and every outcome. The stop-reason vocabulary across all five dumps is exactly `{stop, total_turn_timeout, error}`, and `generate/repeat_stall_stop_reason_coverage` was 1.0 at every logged training step, so absence is not a logging gap.

**In training it fires constantly.** Per-step trainer metrics on the finelog hub (`telemetry_v1.marinskyrl`, `training_metric_value`, `role=trainer`, deployment `marin`, rows bounded to the three runs' windows, 2026-11-27→30; batch = 512 trajectories):

| run | batches (steps) | batches with ≥1 stop | total stops | share of trajectories | max batch |
|---|---:|---:|---:|---:|---:|
| `mochi-lr-steps/lr-s-150-2026.11.28.731` (1e-5 control) | 116 | 68 (59%) | 156 | 0.26% | 9/512 (1.76%) |
| `mochi-lr-steps/lr-3e-5-2026.11.28.732` | 50 | 44 (88%) | 178 | 0.70% | 13/512 (2.54%) |
| `mochi-lr-steps/lr-3e-5-ratio-2026.11.29.735` | 109 | 92 (84%) | 988 | 1.77% | 30/512 (5.86%) |

On `.735` the firing rate climbs roughly tenfold over the run (≈1–2/batch before step 20, 15–30/batch from step 53 on) — the policy loops more as training progresses on the agentic training sources. So S1 is enabled, healthy, and catching exact stalls in training; it misses the validation failures because Terminal-Pivot/POLARIS episodes never produce three identical pairs — not because the guard is off. (#86 context: S1-stop cut repeat-turn share 59.62% on TB2 with 23 runtime stops, 42.48% on TBLite with 10 stops, and stopped 15 held-out episodes; its offline counterfactual fires on 61/823 baseline trials with 29/30 blind-review precision. S1 catches the mechanical tail of the loop distribution — exactly what this archive shows it cannot catch the semantic mass.)

## Proposed change (measurement only — nothing landed)

Config (`generator.trajectory_reward_shaping` in the LR-study YAML; the parser stores magnitudes and applies −penalty):

```yaml
trajectory_reward_shaping:
  enabled: true
  non_termination:
    penalty: 1.0            # shaped trajectory reward −1.0 on stop ∉ accepted
    # accepted_stop_reasons stays the default: [stop, complete, eos, end_turn]
  loop:
    max_period_tokens: 512  # widened detection for metrics/retention; credit stays off
    tail_tokens: 4096       # (validator: tail >= max_period * minimum_occurrences = 2048 ✓)
    minimum_occurrences: 4
    advantage_penalty_per_token: 0.0   # keep 0: see below
  overlong:
    penalty_scale: 0.0      # keep 0: 24 POLARIS passes (6.5%) are ≥24,576-token correct turns
```

- **Overrun → −1.0:** `non_termination.penalty: 1.0` alone covers 85/452 failures (18.8%) at **0/465 pass FP**. Error rows (`stop_reason=error`) are `error_treatment=mask` in training, so the −1 effectively lands on wall-clock timeout episodes — the model-effort × budget interaction the audit flags.
- **Detected loop → −1.0 (new, gated) — not per-token credit.** A detected loop should set the *trajectory* reward via a new shaping component charged only when `outcome == 0` and the detector fires. Reasons: (i) outcome gating makes pass FP identically zero (ungated the family fires on 8/465 passes: 4 benign Terminal-Pivot re-run sequences + 4 dumps of the correct Hanoi uid 16); (ii) with `rloo_n_filter_zero_reward_groups: true`, all-fail groups are currently dropped entirely — a −1 makes looping fail-groups trainable with negative advantage, which the existing per-token `loop_advantages` channel (post-normalization, capped at 0.2) cannot do; (iii) it cannot move pass-rate metrics (raw outcome channel untouched). Gated family (timeout ∪ widened ∪ 8-gram ∪ near-duplicate-chain): **98/452 failures (21.7%: 81 POLARIS + 11 Terminal-Pivot + 4 Ultra + 2 HARDMath), 0 pass FP under the gate**; adding the non-anchored variant lifts coverage to 110/452 (24.3%), still 0 gated.
- **Do not add any of the wider detectors to the live stop path.** Near-duplicate chains alone would stop-kill 4/58 (6.9%) of Terminal-Pivot *passes* (benign re-runs: `C-c\`, re-reading a file after an edit); non-anchored periodicity hits 16 correct POLARIS answers. Keep stopping exact (S1 as-is); measure everything else.
- **Keep `always_retain_loops`** false for now; with widened detection on, retention of loop-flagged val/train episodes becomes cheap and useful — coordinator's call.
- **Not addressed by any detector here:** HARDMath's long-but-non-repetitive derivations (0 hits on everything, 80% ≥24.5k tokens) and the 13 `task_complete: false`-with-claims fails — those need the completion-shape fixes in the audit (#2, #7), not loop shaping.

## Caveats

- All-active loss mask (dumps carry no masks); single-turn rows make this exact, multi-turn re-tokenization is approximate (58/61 exact on final turns).
- The archive is one validation split of one campaign; training-side S1 numbers come from finelog counters, not per-row training rollouts.
- "Fail" includes wrong-but-clean answers (POLARIS single-turn math errors, 111 rows) that no loop guard should fire on; that is why family recall saturates around 22% — the rest of the failure mass is non-completion, model error, and infra.
- Cross-region reads: the 31 MB HF dataset pull and sub-1 MB #86 label metadata (listed via fsutil, read where noted) are the only external data movement; no job submissions, no config or code changes.

## Evidence files (this lane)

`replay/replay.py` (phase-1 replay; writes `records.jsonl`), `replay/extensions.py` (E1–E5 + near-miss; `extensions.jsonl`), `replay/followup.py` (cross-turn identity sweeps), `replay/final_tables.py` (this report's tables + non-anchored variant), `replay/inspect_samples.py` (quotes), `replay/pkg/rolloutengine/repetition.py` (live code copy, sha-verified). Finelog queries are reproduced in the addendum section text.
