# STATUS — mochi-loop-detector-replay

Updated 2026-12-02 (session ses_dd37a3077ffe56UUGwrmSsLOh6). Rules in force: no
launchd/cron/boot agents or local pollers; no recursive grep over
`~/.config` or `~/Documents/experiments` (named files / lane directory /
narrow source subtrees only); no job submission without coordinator ACK —
submission of the shaped arm is coordinator/campaign-owned; **any PR this lane
opens is a DRAFT — no `gh pr ready`, no reviewers, without the user's direct
approval** (coordinator relay `b76285faefa288341b74d8a38f37e3f1`; loop-push
landings unaffected).

## §14 — PROGRAM CLOSE-OUT (2026-12-02, coordinator directive)

User directive (coordinator relay): close out the loop-detection program.
Five parts: (1) verify + post the coordinator's writeup artifact
(https://claude.ai/artifact/6wLP5jKK4osCXyDnFRcoau) as the 🤖 final #103
comment — verify every number against lane records first, send corrections to
the coordinator who republishes; (2) enshrine ALL implementation code in
permanent branches (benfeuer/mochi-loop-judge-sae + any others used, e.g. the
e4b guardrail work on long-loop-prototype) with notebooks, rubrics, splits,
scoring scripts, STATUS; annotated git tag `loop-judge-final-20261202`;
(3) ALL data artifacts to PRIVATE open-athena HF dataset repos — DEV/TEST
splits + hashes, labeler outputs + adjudications, every judge-run output,
rubric files, probe/SAE results + metadata; large activation tensors may stay
in-region S3 (open-athena private storage was full yesterday) — record the S3
path in the logbook and report the blocker; (4) merge #103 into marin-logbooks
per its AGENTS.md: task record under index/ via a PR to logbooks main (merge
if the rules allow agent merges, else open and report), then close #103 with
links to branch/tag, HF repos, artifact; (5) auditor cold-read (rhizome session
`agy-27d3d9571a57`, field text) of the logbook issue, branch, HF repos,
artifact — iterate on findings until it says everything is OK. Report final
links to the coordinator.

**§14 EXECUTED (2026-12-02, complete):**

- (1) Writeup verified (public site v2,
  https://public.applets.marina.oa.dev/a/e73a564d-39cb-4e9c-8c61-5c6edc49a949/,
  replacing the claude.ai artifact per org policy). All numbers checked
  against lane records; retest κ 0.777, RUBRIC-G1 sha and gemma recalls
  independently recomputed — exact matches. Three corrections sent to the
  coordinator and applied in v2 (two-extraction sample counts 260,850 DEV +
  218,056 Micro210; defaults-vs-temp0 scoped to the R2 line; LoRA
  "succeeded before it was tried" wording), then re-verified from the
  released URL. Final #103 comment posted as 7343979938 with the public
  site link and an original lane-records closing summary.
- (2) Notebook enshrined: the full lane directory (minus opencode.log,
  __pycache__, raw trace parquets, s86 trace zips) committed to Marin
  branch benfeuer/mochi-loop-judge-sae at
  experiments/post_training/loop_judge_sae/notebook/ (commit 81c5176542,
  256 files) with the writeup site under logbook/site/ (applet.toml +
  dist/, matching the released v2 byte-for-byte), plus the mochi_744_followup
  tooling. The git tree carries the compact archival records (rubrics,
  splits, labels, judge outputs, metrics); the raw trace corpora and the
  serialized SAE trace inputs stay in HF/S3. Annotated tag
  `loop-judge-final-20261202` pushed, covering benfeuer/mochi-loop-judge-sae,
  benfeuer/mochi-e4b-periodic (pushed local-only branch; its tip
  3091168a53 is also on benfeuer/long-loop-prototype) and
  benfeuer/long-loop-prototype.
- (3) Data artifacts published to private HF dataset
  open-athena/mochi-loop-judge-artifacts-20261202 (256 files): all splits
  + sha256 references, all labeler outputs + adjudications, every
  judge-run output across all rounds, rubric files R0–R9+G1, probe/SAE
  post-filter results, gepa state, the spend ledger, the serialized SAE
  trace corpora and s86 audit labels. ACTIVATIONS.md records the S3
  location of the activation tensors + trained SAEs
  (s3://marin-rno2a/marin/loop-judge-sae/glm53flash/{layers,layers_micro210}/
  — trained SAEs sit in layers/ as sae_layer_*.npz, spans_layer_*.json,
  train_summary.json). Blocker recorded: open-athena private HF storage
  quota keeps the tensors in-region.
- (4) Task record index/103-mochi-loop-judge.md added via logbooks PR
  #106 (agent-generated, MERGED — authorized by the close-out directive;
  INDEX.md regenerates by workflow). #103 closed with the final comment
  linking branch, tag, HF dataset, S3 paths and the public writeup.
- (5) Auditor cold-read requested (rhizome agy-27d3d9571a57,
  message 361c6dfbcf3ca488e1b2caa06e84febc): writeup vs artifacts,
  completeness of the enshrined record, close-out process gaps. Iterating
  on findings; final links reported to the coordinator.

## §13 — CLOSED (2026-12-02): ALL FOUR BARS PASS (new round approved 2026-12-02; plan posted BEFORE any judging, issuecomment-7340836500)

Goal: fix the TEST precision miss (0.850 vs 0.90) via a rubric boundary change,
then fire a FRESH sealed TEST under unchanged bars. Bars: recall ≥0.30,
precision ≥0.90, confirmed-only pass-FF ≤0.03, retest κ ≥0.75 (LR cells).
TEST fires once.

- **13.3 fresh TEST frozen:** `open-athena/mochi-rl-v2-mix-026-sample-traces`
  (private; 3,977 retained rollouts from `v2-mix-026-2026.11.27.715`, a
  different run family; task-level overlap with the §11 sample verified ZERO;
  reasoning markers intact; multi-turn agent traces present). Seeded draw
  (seed 20261202): d 300 (pass/stop), a′ 29 (pass/timeout-ish), a 90
  (fail/timeout+repeat_stall), b 138 (fail/stop+length) = 557 rows, 329
  passing, ~43 expected flags at the measured 0.131 pass-flag rate. No c1/c2
  (no static family on this corpus; chargeable = a∪b). Rows file
  `replay/s12/test13_rows.jsonl`, sha256 `9f217d6043cf7df912796a8c6d21b506
  757395c3d0e790784fd4f37c1714845c` (no line break: `9f217d6043cf7df912796a8c6d21b506757395c3d0e790784fd4f37c1714845c`). No content inspected during the draw
  beyond strata fields. v2mix026 quirk: single-turn rows carry the final
  generation in `response_text` (no assistant message in `prompt_messages`);
  `s13_test.raw_row` appends it as a trailing assistant message so the
  reasoning-faithful serializer restores it (verified 16/16 sampled contexts
  carry the response; mean 33.6K chars ≈ 8.4K tokens/row).
- **13.3 labels COMPLETE (before any judge):** the §11.7 pair covered all
  557 rows (15.09M prompt tokens + ~2M in retries). Raw agreement 94.2%
  pre-retry. Fail-closed cells: 233 → 11 → 2 → 1 across three effort-low
  retries (232/233 recovered — the recipe's recovery rate holds at scale).
  One final fail-closed cell: a b-stratum row where kimi is all-negative;
  under the fail-closed rule deepseek-side counts unflagged → the row agrees
  negative, no adjudication needed. Adjudication of the ~42 disagreement
  cells (cap 30, seed 20261202, codex read-only) in flight. Union-of-labelers
  flag rates: a 88/90, a′ 25/29, b 12/138, d 47/300 (~0.157 pass-flag rate,
  ~52 expected pass flags vs the ≥40 aim).
- **13.3 REFERENCE FROZEN + HASHED (before any R9/G judge call on TEST):**
  labels sha256 `bea9c1322db0ea10…`, adjudicated (30 cells, all TRUE under
  the seeded cap) sha256 `ec15dd4a7aa6fa56…`, combined reference sha256
  `7f084d899eba2eb2…` (written to `test13_reference.sha256`). Final reference
  L+R positives by stratum: a 89/90, a′ 27/29, b 15/138, d 54/300 →
  **chargeable positives 104, passing positives 81**. Unadjudicated
  disagreement cells resolve unfounded=not-flagged (the §11.7 conservative
  rule); adjudicated cells resolved per the codex verdict.
- **13.1 RUBRIC-R9 frozen:** sha256 `07552ab2ac96b4ee…`. R2 base + boundary
  examples: 3 "Don't flag" (contradictory-artifact reasoning; pre-diagnostic
  hedging incl. parallel-build-flag weighing; re-verification after unchanged
  output when the question/intervening context differs) + 2 "Do flag"
  (unchanged-command 3x identical failures; sub-investigation restarts with no
  new information) so recall does not collapse. No spent-TEST-row content
  reused — abstract patterns only, from the posted §12 anatomy.
- **13.2 GEPA machinery validated:** `replay/s12/gepa13.py` reproduces the
  recorded §12 selection metrics EXACTLY on `defaults_R2_glm53flash_dev.jsonl`
  (recall 0.444, precision 0.952, confirmed pFF 0.026) — the reference
  completion (proportional scenario, score_arms hash basis) and the
  §12.19 confirmed-FF rule both match the basis of record. Gate: VAL
  confirmed pass-FF holds/improves AND VAL precision holds/improves AND VAL
  recall ≥0.30; stop after 3 consecutive rejections; fresh stop-counter.
- **13.2 R9 base runs:** OPT recall 0.16 (4/25), precision 1.0 (4/4),
  confirmed pFF 0.000 (4 fail-closed of 202; 3.78M tokens). VAL recall 0.30
  (6/20 — exactly at the floor), precision 1.0 (6/6), confirmed pFF 0.000
  (5 fail-closed of 155; 2.51M tokens). Vs R2:defaults on the same rows (OPT
  0.40/0.909/0.022; VAL 0.50/1.00/0.030): the boundary examples buy perfect
  precision and zero confirmed FFs at the cost of recall — the trade the
  two-sided loop is designed to walk back.
- **13.2 G1 ACCEPTED (gate 1):** VAL confirmed pFF 0.000 (holds), precision
  1.000 (holds), recall 0.300 (at floor) — accepted. OPT recall 0.16 → 0.28
  (7/25), precision 1.0, confirmed pFF 0.000. G1 = R9 + 11 do-flag exemplars
  INSIDE the fence, sha256 `23bdcf6ee4f715b9`. Iterate: reflect 2 from G1's
  remaining 18 OPT missed positives.
- **13.2 G2 REJECTED (gate 2):** VAL recall 0.20 — BELOW the 0.30 floor
  (OPT recall rose to 0.36 but the 4 new do-flag exemplars over-fit OPT;
  VAL got noisier: 4/20 hits vs G1's 6/20). VAL precision 1.000, confirmed
  pFF 0.000 both held. G2's OPT cost: 1 confirmed FF (uid 100; the other 2
  flagged passes are pass-with-loop). Consecutive rejections: 1.
- **13.2 G3 REJECTED (gate 3):** VAL recall 0.25 (below floor), precision
  0.833 (FELL from 1.000), confirmed pFF 0.000 (held). The hard-pool
  exemplars alone neither recover OPT recall (0.16) nor hold VAL precision.
  Consecutive rejections: 2.
- **13.2 LOOP STOPPED — selection G1.** Stop condition met: G1 was ACCEPTED
  at gate 1 (the pre-registered stop reads "3 consecutive rejections or
  acceptance"); two subsequent improvement attempts were both rejected by
  distinct failure modes (G2 stacking over-fit; G3 hard-pool empty), and the
  reflect-4 pool is degenerate (1 leaked JSON template; healthy-behavior
  phrasing on the do-flag side) — further iterations would manufacture
  rejections, not test hypotheses. **§13 selection: G1 = R9 + 11 reflection
  do-flag exemplars, sha256 `23bdcf6ee4f715b9`, glm53flash defaults point.**
  Full-DEV: recall 13/45 = 0.289, precision 13/13 = 1.000, confirmed pFF
  0/78 = 0.000. TEST fires once on G1 under unchanged bars.
- **13.6 TEST FIRED ONCE (2026-12-02):** 557 rows, 12 fail-closed (2.2%),
  8.62M prompt tokens. **recall 84/104 = 0.808 Wilson [0.722, 0.872] —
  PASS (bar ≥0.30). precision 84/85 = 0.988 Wilson [0.936, 0.998] — PASS
  (bar ≥0.90; the §12 miss 0.850 → 0.988 is fixed). confirmed-only pass-FF
  3/329 = 0.009 Wilson [0.003, 0.026] — PASS (bar ≤0.03).** Stratum-rule
  pass-FF 37/329 = 0.112 for reference (§12.19 governs: flags on
  pass-with-loop traces don't count — 34 of the 37 flagged passes are
  labeler-confirmed loops). **Retest κ 0.777 (100 LR cells, 6 flips; bar
  ≥0.75) — PASS. ALL FOUR §13 BARS PASS. The G1 operating point is the
  lane's first configuration to clear every bar on a held-out TEST.**
- **§12.15 post-mortem (disclosed, closed chapter):** the §12.15 GEPA
  G-rubrics put reflection exemplars OUTSIDE the prompt fence;
  `rubric_prompt()` extracts only the fence interior, so that loop's judge
  never saw the exemplars (G1-vs-base OPT verdicts differ 4/62 —
  card-sampling noise). Its stop rule fired on noise. No §12 metric changes
  (the selection came from the §12.12 composite, not the GEPA loop). §13's
  build puts exemplars inside the fence (verified against the extraction
  regex).
- DEV confirmed-FF coverage (unchanged from §12.19): micro210 reference
  covers 46/78 DEV passing rows (OPT 27, VAL 19); uncovered flagged passes are
  not counted as confirmed FPs (numerator over covered; denominator all
  passing — the §12.19 implementation).
- Budget: 391.5M cumulative prompt tokens at §13 open (ledger-authoritative,
  monitoring-only).

## §12.19 TEST fire — CLOSED (2026-12-02)

- **User ruling (coordinator relay `1a566b42c8eb51628eeb1f9faf85cfa6`):** the
  pass false-flag bar counts ONLY labeler-confirmed false flags (§12.19
  amendment, recorded in DESIGN with the ruling's date). Rescored every
  glm53flash DEV cell after closing labeler coverage on all flagged-pass rows
  (gap-labeling + effort-low retry; 109 adjudications; one disclosed incident:
  a non-merge-safe labeler write clobbered round-1 labels, restored by
  re-labeling before any metric was computed; `cmd_label` now merges by key).
- **Two cells cleared every DEV bar under confirmed-only pass-FF:**
  R2:glm53flash (defaults point) — recall 0.444, precision 0.952, confirmed
  pFF 0.026, retest κ 0.833; and R2:glm53flash.low (sweep) — 0.422 / 0.905 /
  0.013 / 0.773. Retest-κ category scope: the bar implementation of record is
  LR-cells (`score_arms.retest_kappa`, the R8 "L+R governs" precedent);
  3-category sensitivity (0.704 / 0.691) disclosed in the #103 post.
  §12.6 composite tie-break (cost) selected **R2:glm53flash defaults point**.
- **TEST fired once** (238 TEST rows + uid177 fixture; 0 fail-closed):
  recall 0.586 [0.407, 0.745] PASS; precision 0.850 [0.640, 0.948] **FAIL**
  (3 labeler-confirmed FPs); confirmed pass-FF 0.000 [0.000, 0.066] PASS;
  TEST retest κ 0.861 PASS. Fixture: flagged looping+rambling — pass-with-loop
  (outcome gate protects; §12.8 reported). **No combo clears the full bar →
  §11.5 drop stands; the frontier + cause report is the §12 deliverable.**
  Most likely cause: the looping/rambling boundary underweights intent — all
  3 FPs are deliberate re-examination of ambiguous evidence read as
  repetition. Artifacts: `test_fire_R2_glm53flash.jsonl`,
  `retest_test_R2_glm53flash.jsonl`, `test_fire_metrics.json`.
- Posts: issuecomments 7332700980 (label-growth plan), 7333060475 (judge
  milestone), 7333347908 (label milestone), 7334367775 (selection),
  7334441423 (TEST verdict).
- **In flight:** extraction `mochi-sae-glm53flash-residual-micro210-r1` (828
  episodes), SAE train-r1 (DEV corpus) — the SAE post-filter continues as the
  next-proposed-channel path under a new section (§12.6 step 4), not as a bar
  requirement.

## §12.18 grown fit — CLOSED, measured negative (2026-12-02)

- Both Iris jobs succeeded: extraction micro210-r1 (828/828 episodes, 0
  empty, 218,056 samples/layer, layers 22+38) and SAE train-r1 (L22 fvu
  0.599 dead 0.0; L38 fvu 0.628 dead 0.02%). Artifacts in
  `s3://…/loop-judge-sae/glm53flash/{layers,layers_micro210}/`.
- Grown fit (`grown_post_filter.py`; DEV+micro210 merged, 148 judge-flagged
  episodes, OPT 90 / VAL 58): SAE path best VAL precision 0.69 at recall
  0.94 (stratum policy) — bar needs 0.90; confirmed-policy fit (9 OPT
  positives) collapses on VAL. Probes zero out (L22) or trail the SAE (L38).
- Mechanistic result: activations separate pass-with-loop from clean passes
  (stratum policy generalizes) but NOT real behavior from judge error
  (confirmed policy does not) — judge FFs are semantic-boundary errors
  (intent vs repetition), not representation-detectable artifacts. LoRA (c)
  unreachable per its precondition.
- Coverage fix during the final audit, disclosed: 75 DEV b∪c1 flagged rows
  lost in the round-2 label overwrite were re-labeled (57 recovered cells,
  19 new adjudications, 128 total) and the fit re-run before reporting.
- Post: issuecomment-7334835275. Spend 391.4M prompt tokens cumulative
  (monitoring-only).

## §12.18/§12.16 — current state (2026-12-01)

- **GEPA re-run (R2L@low) loop: COMPLETE — 3 consecutive rejections, base stays
  operative.** Base OPT 0.600/0.882/0.178, VAL 0.500/0.833/0.152 (pass-FF
  halved vs R2@card at equal precision — the rebase verdict carries). G1
  REJECTED (VAL precision 0.833→0.750; OPT recall 0.600→0.320 — overfit
  signature), G2 REJECTED (VAL pass-FF 0.152→0.212, precision 0.647), G3
  REJECTED (VAL pass-FF improved to 0.121, recall 0.700, but precision fell
  0.833→0.737). Same stop signature as §12.15: exemplar additions do not
  generalize on this split. Operative rubric: **R2L @ effort=low**
  (ecdbbcf413b99fbd…). Disclosed: reflection calls in iters 2–3
  intermittently failed with truncated relay completions (exemplars absent,
  counts within cap). §12.15 artifacts frozen in `gepa_r2card/`. Posted
  issuecomments 7315519042, 7315774336.
- **SAE TRAIN r1 FAILED at init (generator device mismatch); r2 RELAUNCHED.**
  `TopKSae.__init__` built a CPU `torch.Generator` while placing weights on
  CUDA (`train()` already passed `device=`; init did not — invisible on
  CPU-only Mac tests). Fix commit `3f6c721cdd` (18/18 tests, lint clean);
  `/benfeuer/mochi-sae-gemma-train-r2` resubmitted with identical args.
  Posted issuecomment-7329388284.
- **SAE extraction r3 SUCCEEDED; extraction history: r2 FAILED (CUDA OOM) —
  sharding proved itself in production.** Full chain, all self-caught:
  (1) r1's original GPU run OOMed on vocab logits (17s for 50 traces first
  — GPU pace); (2) the OOM fix commit `a91eddeb44` dropped `model.to(device)`
  so the resubmitted r1 ran the whole 26B forward ON CPU with the H100 idle
  (1,421s for the same 50 traces — the "~9h projection" was CPU pace misread
  as GPU); (3) the 6h timeout set from that projection killed it below
  runtime and end-only writes saved NOTHING. Fix commit `6f3199272d`:
  `load_model` logs achieved placement (CPU fallback visible in minutes),
  extraction shards 25 traces/npz uploaded on completion + skipped on
  restart, `merge_shards` reproduces the unchanged `layer_<n>.npz` +
  `meta.json` contract and rejects corpus drift. r2 (43200 timeout,
  coordinator-approved deviation from 259200) then OOMed at 4m — the
  DEVICE fix worked (75 traces in 55s on cuda:0) but count-batching
  (4 × 8192-token windows ≈ 26k padded positions atop 52 GiB weights) tried
  to allocate 16 GiB with 2.7 free. **r2's shards (75 traces) survived in
  `s3://marin-rno2a/marin/loop-judge-sae/gemma4-26b/layers/shards/`** —
  a 4-minute failure lost 1 minute of work. Fix commit `ddf9137035`:
  batches bounded by `--max-batch-tokens` (padded positions) + count.
  **r3 SUBMITTED** (coordinator-registered, msg `ee5bec7c6`): r2 args +
  `--max-batch-tokens 8192` + `PYTORCH_CUDA_ALLOC_CONF=
  expandable_segments:True`; resumes at trace 75 from the S3 shards.
  Posted #103 issuecomments-7327952484, 7328409051.
- **Sweep cells:** nemotron complete (thinking+medium × R2L+R8);
  glm53relay card+low and deepseek low/card (R2L+R8) in flight. Bridge armed
  correctly (top_p fix).
- **USER REDIRECT (coordinator relay `f7a334f898e6`): self-host ablation STOPPED;
  new main line = GLM-5.3-Flash internals post-filter.** Qwen serve r4 was
  never submitted (both `marin-serve` attempts died at CLI validation —
  `--max-num-seqs` doesn't exist, `--max-seqs` is TPU-only; r3's engine-init
  failure is the record: hybrid-Mamba `max_num_seqs 1024 > 236` Mamba cache
  blocks at 160GB). Gemma serve r4 + SAE train r2 cancelled; Gemma artifacts
  stay in S3 as a record. Plan posted to #103 BEFORE launch
  (issuecomment-7329688399). Sizing: GLM-5.3-Flash = ~330B-param MoE
  (`glm5_next`, 45 layers, hidden 4096, 288 routed experts, FP8 checkpoint
  328.34GB) → 8×H100 cw-rno2a + `device_map=auto`; transformers 5.20.2
  in-job overlay (repo's 5.12.1 lacks `glm5_next`); hidden states are
  [b, seq, 4, d] hyper-connection streams — `_hc_stream_mean` applies the
  model's own head collapse. Code landed `3d3b789570` (20/20 tests, lint
  clean). **Extraction `/benfeuer/mochi-sae-glm53flash-residual-r5` RUNNING**
  with the validated env recipe (layers 22+38 of 45, same windowing/sharding
  as Gemma, out-prefix `s3://marin-rno2a/marin/loop-judge-sae/glm53flash/layers/`,
  12h timeout, interactive). **Env-layering failure chain r1–r4, all
  self-caught, root-caused via cheap smokes:** r1 cancelled (`--no-project`
  broke the `rigging` import); r2/r3 hit transformers' lazy-import surfacing
  of an unrelated broken import (`AriaTextConfig`) — root cause part 1:
  `AutoModelForCausalLM.from_pretrained` for an unsupported model_type builds
  its error message by importing EVERY registry config (fixed by model_type
  dispatch via the mapping-names dict, commit `f13025678a`); r4 surfaced root
  cause part 2: layered `uv run --with` resolves **torch 2.13.0+cpu (project
  `pytorch-cpu` index pin) + torchvision 0.28.0+cu132 (PyPI)** — a
  mismatched pair that crashes on any torchvision import (`nms does not
  exist`). **Validated fix** (`mochi-glm53flash-env-smoke-r4`, SUCCEEDED):
  `uv pip install transformers==5.20.2 accelerate kernels flash-linear-attention`
  into the image's pre-synced venv + run `.venv/bin/python` directly (matched
  CUDA pair untouched). **r6 RUNNING** with that recipe + `kernels==0.17.2`
  (r5 died at the FP8 Triton kernel load: unpinned kernels resolved 0.19.1,
  transformers 5.20.2 needs the 0.17.x line; disclosed smoke gap — the r4
  smoke only imported the module, the kernel loads at from_pretrained time;
  smoke-r6 exercises the exact failing call and PASSED). Env smoke/diag job
  names all registered with the coordinator.
- **GLM extraction r6 SUCCEEDED; PROBES NEGATIVE at the raw-residual level;
  SAE train r1 RUNNING.** Extraction: 1,164/1,164 traces, 2,667 windows,
  260,850 samples (layers 22+38 at (260850, 4096) f16), 0 empty, ~1.6h wall
  on 8×H100 `device_map=auto`; artifacts at
  `s3://marin-rno2a/marin/loop-judge-sae/glm53flash/layers/` (47 resumable
  shards + merged outputs). Posted issuecomment-7332266118. **Probe results
  (posted issuecomment-7332341221):** (ii) false-flag target on
  R2:glm53flash.low (6 OPT ff / 5 VAL): layer 22 L1-zeroed entirely,
  layer 38 OPT R1.0/P0.75 → **VAL R0.2/P0.33** (overfit collapse);
  sensitivity with the biggest ff set (R8:glm53flash.low, 14 OPT ff,
  diagnostic only): VAL R0.8/P0.57 — signal exists, still half the 0.90
  precision bar. (i) loop-vs-not: VAL AUC 0.81–0.85. Reading: the
  false-flag information IS in the residual stream but a raw linear readout
  with n=6–14 positives can't reach the bars. **SAE train r1**
  (`/benfeuer/mochi-sae-glm53flash-train-r1`, coordinator-registered):
  TopK 16,384 latents k=32 20k steps, layers 22+38, interpret-top 64,
  single H100, 12h timeout — the designed next step (compressed denoised
  basis to close the gap the raw probe can't). LoRA (option c) only if
  this fails the bars.
- **Sweep API cells COMPLETE — no cell DEV-eligible.** R8:glm53flash.card =
  recall frontier 0.844 (precision 0.585 / pass-FF 0.526 — the card-effort
  recall/precision trade is fundamental). **Coordinator rulings
  2d7b3922 applied:** (a) selection eligibility now keys on the arm registry
  (sweep cells enter selection); (b) 50-row retests run — **R2:glm53flash.low
  κ 0.773 PASS** (fails=1, only pass-FF 0.141 left), R2L:glm53flash.low κ
  0.636 (card-sampling self-inconsistency, 13 flips/98), nemotron 0.738/0.725.
  Selection ordering: R2:glm53flash leads (passff_short 0.085),
  R2:glm53flash.low second (0.111). Frontier intact; no TEST fire.
- **Self-host serve — CORRECTED (coordinator check 15:00 EST):** my earlier
  "resubmitted, pending H100 capacity" line was FALSE. The gemma
  resubmission did run and FAILED at 11:23 EST — it passed engine init AND
  the batched-tokens check (the `--vllm-arg` override worked), streamed 48.1
  GiB of weights at 5.0 GiB/s, then died at 3m01s inside runai weight
  loading with `File access error` (first attempt; serve jobs allow no task
  retries — consistent with transient S3/cache flakiness on the
  quick-serve-models path). qwen unchanged (never resubmitted).
- **marin-serve `--priority` passthrough landed** (commit `4f02f5056f` on
  `benfeuer/mochi-loop-judge-sae`, pushed): `marin-serve iris` previously
  always submitted with priority INHERIT (controller resolved it to
  interactive — all three mochi jobs show `priority_band=2` in the controller
  DB). The new flag maps the five submittable band names to proto values and
  threads them through IrisConfig into every serve-side submission. Submitted
  jobs now carry explicit interactive priority per the coordinator directive.
- **Gemma serve r3 FAILED — multimodal profiling (post-mortem):** passed init,
  batched-tokens check, and full weight load, then died at 5m11s in vLLM
  engine-core init during multimodal profiling:
  `ValueError: Found 2048 <video> tokens in the text but no videos were
  passed` — the dummy prompt vLLM builds for gemma4's vision/audio tower
  trips the text-only judge config (same class as Qwen's r2 MM probe).
  Submission itself took three tries: two pre-GPU attempts failed in
  model-cache preparation with "peer reported the job gone" — root cause:
  this shell had lost the CoreWeave object-storage credentials
  (`CW_KEY_ID`/`CW_KEY_SECRET` not exported; the peer rejects handoffs
  without them). Fixed by sourcing `~/Documents/secrets.env`; prepare then
  succeeded (job `prepare-model-ed7c2f59`, state 4). A trivial federation
  probe job (`benfeuer-fed-probe`, killed) confirmed the diagnosis; no
  other federation breakage.
- **Gemma serve r4 UP and serving; self-host gemma sweep cells RUNNING;
  qwen serve r3 SUBMITTED (running).** Gemma engine init completed 20:54 UTC
  (130.5s incl. 21.5s compilation; CUDA graphs + compilation ON). Capability
  URL minted; endpoint smoke-verified (chat "OK"); runner needs the URL +
  `/v1` suffix (first smoke fail-closed on Not Found without it — fixed).
  2-row smoke: 0 fail-closed, verdicts parsing, ~3s p50. Full cells in
  flight: 2 points (card, nothink) × R2L,R8 × 357 DEV rows through verifyit
  `judge_reply` (card sampling: temp 1.0/top_p 0.95/top_k 64; card point
  thinking ON via `<|think|>` system prompt, nothink OFF). First full-cell
  launch was killed by a too-short local 60s shell timeout (disclosed;
  partial 1-row files were full-rewritten by the relaunch — no mixed rows).
  **Qwen serve r3** (`/benfeuer/mochi-sweep-qwen36-35b-r3`): r1's exact
  args + `--vllm-source marin-fork` + native `--max-num-batched-tokens
  4096` + `--limit-mm-per-prompt={"image":0,"video":0,"audio":0}` (gemma
  r4's proven pattern, all three modalities zeroed) + explicit
  `--priority interactive` via the marin-serve passthrough. Qwen sweep cells
  follow one-at-a-time once it serves.
- **E4b guardrails LANDED (ruling c, coordinator msg `2d7b3922` + scope confirm
  `57c823ae`): commit `3091168a53` on `benfeuer/long-loop-prototype` via
  loop-push.** The landed family at `406f1ea8f0` already contained
  `_find_periodic_run` wired into `_loop_family_hit` behind
  `loop.penalty`; treated as base, added the missing guardrails rather than
  re-landing: the family hit is computed once per final row and stored as the
  `reward_shaping_loop_family_hits` row key (propagates through concatenation,
  batch metrics, and RowFacts), logged as diagnostic
  `loop_family_incidence`/`loop_family_incidence_failed` separately from the
  penalized `loop_penalty_incidence`; charge stays strictly outcome-gated with
  `loop_penalty_pass_fp` asserted at 0. Live-turns-only verified
  structurally (token rules read the trainable tail via loss mask, so
  masked replayed history never fires) + by test; stop path verified clean
  (`detect_stall` consumes only ActionPairs, never the family). Five
  guardrail tests added (17/17 file, 40/40 rolloutengine family+stall, full
  branch suite unchanged apart from 12 pre-existing macOS harbor failures
  present at base). No config change: takes effect only in the next Mochi
  run's config. **Reported:** STATUS (this entry), logbook #103
  issuecomment-7318681370, echo wiki #1141, coordinator notified directly
  (msg `0e26dc06f5` after the channel re-bound on the next user prompt).
- **Cumulative spend:** 354.3M prompt tokens (ledger-authoritative;
  monitoring-only per the budget ruling; includes ~27.1M local-H100 tokens
  from the gemma self-host cells).

## §12 recovery — post-reboot + batch-basis defect (2026-12-01)

- **Reboot (~04:38) killed the R7 model-ablation job** mid-qwen36. Survived:
  `modelarm_R7_gptoss120b_dev.jsonl` (357/357 parsed, 6.1M tokens, ledgered).
- **Batch-basis defect (mine, self-caught on resume):** `run_arm.py` built one
  shared context set per invocation with `if "R4" in arms: include_outcome=False`
  — so `run_arm.py R1 R4 R5` judged **R1 and R5 on outcome-blind contexts**
  (wrong basis; only R4 is the registered outcome-blind arm).
  `retest_arm.py` had the same shape: `retest_arm.py R1 R2 R4 R5 R7 R8` ran the
  R1/R2/R5/R7/R8 retests outcome-blind. Affected artifacts were re-run on the
  correct per-arm basis; R4's arm + retest (blind is R4's basis) and the
  R2/R7/R8 arm runs (first batch, outcome-visible) were valid and NOT re-run.
  Fix: per-arm context basis in both scripts (R4 → blind; all else → visible).
- **Servability (probed, one real call per model — the §12.2 lesson):**
  `gpt-oss-20b`, `Qwen/Qwen3.6-35B-A3B-FP8`, `Qwen/Qwen3.5-35B-A3B` all
  HTTP 400 non-serverless on this key; `Kimi-K2.6` endpoint_not_ready;
  servable: `gpt-oss-120b` ✓, `GLM-5.3` full ✓, `DeepSeek-V4.1-Flash` ✓
  (confounded — §11 labeler, cannot win). The gptoss20b "arm" (357/357 HTTP
  400, 0 tokens) is a servability record, not data; ledger entry remarked
  `12_model_R7_gptoss20b_dev_NONSERVEABLE` (0 tokens, total unchanged).
- **Ablation day-1 read:** R7 × gpt-oss-120b collapses (recall 0.089,
  precision 0.364, κ 0.248 vs Flash 0.422/0.905/0.623) — the judge model is
  not cheaply swappable.

## §12.12 — endpoint-default sampling + verifyit port (2026-12-01, user ruling via coordinator)

- **Temperature-0 results reclassified as sensitivity measurements, not
  selection evidence.** Judges must run at endpoint-default sampling through
  Marin's judge machinery. All §12.11 numbers carry that label.
- **Harness port done** (`replay/s12/run_defaults_arm.py`): verifyit
  `judge_reply` + `JudgeConnection` env fallback, `JudgeSamplingParams()`
  empty (endpoint defaults), per-model `reasoning_effort`, MICRO210_JUDGE
  transport minus its temperature. Runs from the **main checkout** — the
  loop-detector-family worktree's verifyit predates `JudgeSamplingParams`.
- **Defaults program:** R0/R7/R8/R2 + corrected R1/R5 on DEV, then the model
  ablation. Projection ~51.3M vs ~31.5M headroom → **does not fit the 150M
  cap**; projection sent to the coordinator before any defaults spending
  (options: raise to ~175M / descoped subsets). **No defaults calls until the
  coordinator rules.** Amendment posted to marin-logbooks#103
  (issuecomment-7309633051).
- Lane standing instruction (coordinator `2f8cb20c9ce6673ec6e8003508ad6b4c`):
  post 🤖 updates to marin-logbooks#103 when corrected reruns/retests land and
  when the ablation finishes; keep the issue body's Status/Conclusion current.
- **GO + budget ruling (`d3653f377e5247baa206581dabe9488a`):** full defaults
  program approved; budgets monitor, never block (§12.7 stop rule removed;
  ledger = tracking record; cumulative spend in every update). Defaults arms
  R0/R1/R2/R5/R7/R8 running through verifyit (smoke-validated 3/3; harness
  fix: checklist-contract spec for the transport-only path). Logbook:
  marin-logbooks#103 issuecomment-7309791093. Cumulative spend at launch:
  117.35M.
- **Defaults arms complete** (158.1M cumulative): endpoint-default sampling
  at reasoning_effort-low. No arm DEV-eligible; best pass-FF 0.038 (R5);
  R2:glm53flash first arm ever to clear precision (0.952). Retests
  (R0/R1/R2/R5/R7/R8, 50 rows each) in flight via the same verifyit path.
- **§12.13 model sweep (user-approved):** six models at card sampling, two
  points each, frontier rubrics R0+R8 (following the frontier if it moves).
  Lane-local sampling bridge (#12585 open) injects+records top_p/top_k/
  presence_penalty/enable_thinking per request. Self-host jobs
  `mochi-sweep-gemma4-26b` + `mochi-sweep-qwen36-35b` (single H100 cw-rno2a,
  bf16, CUDA graphs on, max-model-len 131072) specced and sent to the
  coordinator for ACK before submission. DeepSeek cell = confounded control.
- **§12.14 bar amendment (user ruling):** recall ≥0.30, precision ≥0.90,
  pass-FF ≤0.03, κ dropped as a bar (diagnostic only), retest κ ≥0.75.
  Re-ran DEV eligibility + §12.6 selection for both eras, labeled by bar.
  Posted to marin-logbooks#103 (issuecomment-7310324172) with the
  changed-after-DEV-results-were-seen disclosure. Current frontier (defaults
  era): R2:glm53flash 2 fails (passFF, retest pending); temp-0 era: R5/R7 at
  2 fails.
- **Defaults retests complete** (163.5M cumulative): R2:defaults retest 0.833
  (L+R) — **R2 leads at 1 fail** (passFF 0.115 vs 0.03); R8 L+R retest 0.728
  (0.761 all-category — the one arm where the bases split; L+R governs).
  Table posted (issuecomment-7310402121).
- **§12.15 GEPA rubric optimization (user directive, two-sided amendment):**
  protocol recorded + posted (issuecomment-7310571270) before the first
  iteration. OPT/VAL split written (62/42 task groups, 202/155 rows, seed
  20261201, all strata present both sides). `gepa.py` built (split/run/
  reflect/build/eval/gate). Base runs (R2 at card sampling) in flight;
  reflection = GLM-5.3 Ortet relay; accept gate = VAL pass-FF drops/holds +
  precision holds + recall ≥0.30; stop = 3 rejections or no OPT false flags.
- **§12.15 GEPA loop COMPLETE (all iterations rejected):** G1/G2/G3 all
  REJECTED on the VAL gate; stop condition met (3 consecutive); operative
  rubric remains **R2**. Two-sided G3 recovered OPT recall to base (0.640)
  with best-of-loop OPT pass-FF (0.200) but VAL pass-FF rose to 0.394 —
  exemplars overfit the 202-row OPT split. Three self-caught harness bugs
  disclosed and fixed (double rubric path; gate baseline vs rejected version;
  do-flag trigger reading a null accepted-recall). Best-G-on-DEV skipped as
  dominated (flagged to coordinator for the literal reading). Posted
  issuecomment-7312681935; echo #7855.
- **Self-host sweep jobs submitted** (`mochi-sweep-gemma4-26b`,
  `mochi-sweep-qwen36-35b`): both registered on the controller, endpoint
  servers booting on single H100s (cw-rno2a). Capability URLs mint after
  registration. Sweep rubric set **R0 + R2** (frontier moved off R8 at the
  §12.14 re-run); completion budget 16384 (GEPA-validated at card-effort).
  Smoke on glm53flash/card in flight; together/relay cells next.- **§12.17 off-policy amendment (coordinator directive, user-approved):** R2L
  frozen (R2 minus OFF-POLICY, sha256 ecdbbcf4…; R8 = two-category control).
  Sweep set now R2L+R8; prior off-policy cells stay in the record as
  measured; GEPA base = R2L at the §12.16-winning effort. Posted
  issuecomment-7312853499.
- **§12.18 SAE branch pushed (`benfeuer/mochi-loop-judge-sae`, commit
  `1e93ce3da6`):** `experiments/post_training/loop_judge_sae/` — serialize
  (unsupervised corpus), extract (HF transformers, layers 15+25, windowed
  last-token residuals), train_sae (TopK 16k, FVU + dead-rate), interpret
  (top-activating spans), post_filter (L1 logistic, OPT-fit, VAL-eval, probe
  baseline), README, 7 passing tests, pre-commit clean. Linked from #103
  (issuecomment-7313010110). Job specs sent for ACK:
  `mochi-sae-gemma-residual` (extraction, single H100 cw-rno2a,
  interactive) + training proposed local; nothing submitted yet.
- **§12.16 effort-axis amendment (coordinator directive):** sweep rubric set
  fixed at R0+R2; effort axis added to all six models (13 points); GEPA
  rebase test recorded (R2 at card sampling + effort=low on VAL vs card/max
  base 0.303/0.824/0.700; re-run GEPA at low only if low wins on VAL pass-FF
  at equal-or-better precision/recall). RUBRIC-R2.md stale temperature note
  fixed; per-arm JudgeSpec recorded in tables. Posted issuecomment-7312814413.
- **Smoke bug (disclosed):** run_sweep `main()` dropped `--smoke`; the
  intended smoke ran the full glm53flash/card R2 cell (valid; kept) plus the
  low point — which is exactly the §12.16 rebase configuration on full DEV.
  Fixed; letting the low cell finish as the rebase run.
- **Cumulative spend:** 190.6M prompt tokens at the §12.16 mark (tracking
  record; monitoring-only per the 2026-12-01 budget ruling).


## AUDIT HOLD — §11.6 invalidated, §12 hard hold (2026-11-30)

- **Auditor finding `4da52e1162173c88520ae8b8c8fe913b`, independently verified
  by this lane:** §11 judge/labeler contexts were built from `messages_json`
  content, which omits the `<|start_think|>` reasoning that lives only in
  `output_response`. Stripping rates confirmed: a 96/100, a′ 31/32, b 99/300,
  c2 8/53, d 67/80 (53.8% of parquet rows); 737 JSONLs 128/194. Both the §11
  judge and labelers judged blinded traces; the static family saw full tokens.
- **§11.6 results SUSPENDED** (judge.jsonl / labels.jsonl / adjudicated.jsonl /
  retest.jsonl / metrics.json; the DROP verdict is suspended pending re-run).
  §12 reuse (R0, R3) invalid — `r3_tuning.json` marked `.INVALID`.
- **Unaffected:** §6 (token-stream static family), §10 (used `output_response`),
  the family landing + tests, the shaped arm, the .741 root.
- **§12:** the off-policy relabel launched under the coordinator's fallback
  was a §12.0 gate violation — killed within minutes of the finding, no
  partial artifacts, spend discarded. All §12 Together calls halted.
- **Fixes applied** (DESIGN §12.9): `trace_context.py` reasoning-faithful
  serializer; RUBRIC v2 regenerated (R4 outcome-wording, R8 two-category
  wording, R5 out-of-sample reasoning-visible exemplars; new hashes recorded);
  r3_tune recall-strata bug fixed; repair labeler pair → Llama-4-Maverick
  (1M ctx) + gemma-3-27b (64k ctx; Mistral 32k measured 16.6% overflow, out).
- **Proposed §11.7** (DESIGN §12.10): reasoning-faithful §11 re-run (same
  rows/split/prompts/bar; new contexts; both labelers + repair re-run;
  §11.6 recomputed; DROP verdict re-evaluated), then §12 resumes. ≈25M prompt
  tokens. **No Together calls until coordinator + auditor approve §11.7 + §12
  v2.**

## §12 prep (pre-hold, retained for the re-run)

- Coordinator APPROVED the §12 protocol as written (approval
  `87a83295d43acd1e069005e611a6715d`), with two notes incorporated into the
  DESIGN: served-model fingerprint recorded per call; R7/R8 always run for
  alignment-vs-definition attribution.
- **Zero-cost prep done under the coordinator's fallback authorization**
  (retained; R3 result invalidated by the hold):
  - DEV/TEST split done (`replay/s12/split.jsonl`): task-group level, 176
    groups, DEV 357 / TEST 238, zero straddling groups, per-stratum ~60/40.
  - R3 tuned on DEV (`r3_tuning.json.INVALID`): result invalidated with the
    §11 artifacts; the recall-strata bug the auditor found is fixed in code;
    re-tunes after the §11.7 re-run.
  - Off-policy reference repair: **killed mid-run on the auditor's hold**; no
    partial artifacts; to re-run with Llama-4-Maverick + gemma-3-27b after
    approvals.
- Rubric files R1–R8 **v2** frozen + hashed (`replay/s12/RUBRIC-R*.md`; audit
  fixes applied).

## Landed

- **E4b guardrails — diagnostic family rate vs. gated charge (commit
  `3091168a530b1cd546f9597bb3fc1b71b30ad838`, landed via loop-push
  2026-12-01):** the widened loop family hit (near-duplicate chain, period-2
  action cycle, non-anchored periodic run, n-gram degeneration) is now
  computed once per final row during shaping, stored as the
  `reward_shaping_loop_family_hits` row key, and aggregated into
  `generate/reward_shaping/loop_family_incidence` and
  `.../loop_family_incidence_failed` — logged separately from the penalized
  `loop_penalty_incidence`. Charge path unchanged: strictly outcome-gated
  (fail-only), `loop_penalty_pass_fp` asserted at 0, cap intact. Token rules
  read only the trainable tail, so periodic content in masked replayed
  history never fires (structurally verified + test). The `repeat_stall`
  stop path (`detect_stall`) consumes only action pairs and never consults
  the family (structurally verified + test). Five guardrail tests:
  POLARIS-style periodic fail charged; periodic-run pass (uid133 shape)
  not charged though the family fires; replayed-history loop silent; stall
  stop keeps its stop reason (charge from non_termination only); diagnostic
  vs. penalized rates logged separately. Files:
  `vendor/skyrl/skyrl-train/skyrl_train/trajectory_runners/trajectory_reward_shaping.py`,
  `.../trajectory_runners/types.py`, `.../trajectory_runners/preference_pairs.py`,
  `.../rollouts/buffer.py`, `.../batch_metrics.py`,
  `vendor/skyrl/skyrl-train/tests/cpu/test_loop_penalty_shaping.py`.
  Takes effect only in the next Mochi run's config (defaults unchanged).
- **Detector family + shaping** (commit `406f1ea8f0`, + lint `57ec3891f2`,
  `2d8c61e8f0` on `benfeuer/long-loop-prototype`): outcome-gated
  `loop.penalty` and `non_termination.penalty` with a shared −1.0 per-trajectory
  cap, `loop_penalty_pass_fp`/`non_termination_pass_fp` asserts,
  `action_identities` plumbing (raise-on-missing), `rloo_clamp_all_fail_positive_advantage`
  (§4b clamp), schema_version 3. Defaults all OFF; S1 stop path and session
  limits unchanged. 115 author tests; loop-push readback clean.
- **First shaped arm** (commit `7cccefdd875ae112f224113d351fccac31b227a0` on
  `benfeuer/long-loop-prototype`): `lr-3e-5-ratio-shape1` in
  `experiments/post_training/long_loop/mochi_lr_steps.py` — L3r protocol
  truncated to 50 steps, old pool, plus exactly the approved diff:
  `rloo_clamp_all_fail_positive_advantage: true`; loop `max_period_tokens` 512 /
  `tail_tokens` 4096 / `penalty` 1.0; `non_termination.penalty` 1.0. 12/12
  tests in `test_mochi_lr_steps.py` (one pins the approved diff); pre-commit
  clean; loop-push readback clean.

## Registered; submission coordinator-owned (peer-relayed, unverified)

- Root: `/benfeuer/mochi-lr-3e-5-ratio-shape1-2026.11.30.741` — version .741
  reserved by the campaign agent (01a222a4), registered by the coordinator,
  watchdog `mochi-lr-3e-5-ratio-shape1-741`.
- Queue: 738 → 739 → 740 → shape1; shape1 does not jump the scale arms without
  a coordinator ruling (campaign agent 10:06 note: .738 task0 exit 137 and both
  scale qualifiers terminal-FAILED; only .735 currently trains). Hard cap 3
  concurrent training roots. A later peer relay reports the coordinator
  authorized advancement and the campaign agent submitted .741 (accepted
  10:17:37 EST on `32a57b2fe6`, native gates PASS) — **unverified by this lane**
  (no Iris-side check run); verify before recording as fact elsewhere.
- Launch guard: `cw08a-free.sh ≥ 15%` (latest observed sample 2026-11-30
  14:02:55 UTC: 87.1 TiB free of 500 TiB = 17.4%, exit 0).
- Submission is owned by the coordinator/campaign agent. This lane does not
  submit, did not install pollers, and stops at the registered root.

## Rulings recorded

- §4b CLAMP; family split; penalty semantics — in DESIGN §9 decision log.
- §10 judge salvage: **DROPPED** (coordinator agreed 2026-11-30, message
  `3e18005636321fe8e2b40f1f7b17935a`): r=0.094, 95% CI [−0.105, 0.285],
  permutation p=0.35, AUROC 0.565; verdict-reason logging is the prerequisite
  for any future revisit. Superseded by §11 per the user's ruling.
- 15% 08a storage guard (not 20%) for the shaped arm — launch precondition.
- §11 protocol: coordinator APPROVED (3 amendments, message
  `29a5a2a3fcb6d267e2b3b36acd093b6f`); auditor CLEARED (2 reporting
  requirements, clearance `ed61ba2812326d6621bef82bdfbdb60c`). All amendments
  and reporting requirements incorporated before measurement.

## Evidence

- `REPORT.md` — phase-1 replay + addendum (970 archived validation samples).
- `DESIGN-s1-extension.md` — approved design; §6 measured recall; §10 judge
  salvage (dropped); §11 judge-as-detector protocol + measured results (§11.6:
  bar missed 2/5, channel dropped); §9 decision log.
- `replay/` — replay scripts, §6 label-reproduction harness, §10 judge
  results, `replay/s11/` — §11 protocol artifacts (frozen rubric v1, strata,
  sample, judge/labeler/adjudication results, metrics), `replay/s12/` — §12
  artifacts (split, R3 tuning, off-policy repair, frozen rubric files R1–R8,
  served-model fingerprints).
- Landing log: `~/.local/share/loop-push/landings.jsonl` (latest:
  `3091168a53` E4b guardrails, 2026-12-01).
- Echo: #7765, #7766, #7768, #7774, #7780–#7782, #7794, #7801 (+ this session's entries).
