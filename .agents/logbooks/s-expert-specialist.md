# S-Expert Specialist MoE: Research Logbook

Branch `research/s-expert-specialist` (off `marin_belay_v1_recipe`). Experiment prefix `SX`.

## Scope
- Goal: find a setup where **pretraining with extra experts and cutting to a subset S at midtraining** gives lower
  final midtrain-distribution perplexity than **training a model with only |S| experts through pretraining and
  midtraining** (same active compute).
- Method: sigmoid/QB-routed MoE; S = every 4th expert (25%, a quarter of each EP shard). Every pretraining batch
  carries probe tokens (Dolmino pool documents not in the midtrain mix) at its tail. Probe tokens get the LM loss plus
  `L_aux = mean_probe sum_{e not in S} softplus(z_e + b_e - a_S)` per MoE layer, summed over layers; `b` is the QB
  bias, `a_S` the biased logit of the K-th best S expert (stop-gradient), router input stop-gradient by default.
  Probe tokens are excluded from the QB thresholds. At midtraining, routing is restricted to S (`expert_keep`), which
  trains and scores like deleting the other experts.
- Adaptation note: Belay's QB router always selects exactly K=8, so "expert e's selection threshold" is the fixed-K
  form `a_S - b_e` (the logit e must clear to displace an S expert); the spec's variable-k fallback term does not apply.
- Primary metric: final loss on the held-out probe split (`sexpert/dolmino-probe-val`) and Dolmino mix val; general:
  Paloma macro. Routing: probe leak rate, S experts per probe token, S share of other tokens (train-time, per layer).
- Constraints: perplexity only (no OLMES for now). d512 speedrun shape first.

## Setup
- Recipe: `belay_s7 --ladder s7n-muonc --size d512 --num-steps 3030` (speedrun d512: batch 128 x 4096, cosine LR).
  80/20 split: data switches to Dolmino at step 2424; the cosine schedule runs over all 3030 steps.
- Data (staged 2026-12-06 by `experiments/sexpert/stage_olmo3.py`, tokenized by `experiments/sexpert/data.py`):
  - pretrain: 1.6% ingredient-stratified file sample of `allenai/dolma3_mix-150B-1025` (128 files, 1.8 GB zst, ~3B tokens)
  - midtrain: 1.2% stratified sample of `allenai/dolma3_dolmino_mix-100B-1125` (1830 files; 2% of files held out as val)
  - probe: `allenai/dolma3_dolmino_pool` shards whose (ingredient, file) is not in the mix, weighted by the mix's
    ingredient bytes; docs whose id or exact text is in the staged midtrain sample dropped; 5% val by id hash.
- Code: `model.py` (`SExpertMode`, `sexpert_*`, `expert_keep`), `qb_balancing.py` (token weights),
  `probe_injection.py`, `train.py` (`probe_tokens_per_batch`), `launch.py` (`--sexpert-midtrain-start`,
  `--sexpert-probe-frac`, `--expert-keep-file`). CPU smoke test passed (aux enters the loss exactly; with stopgrad only
  router grads change; hard mask gives zero leak; no-probe eval unchanged; expert_keep zeroes non-S traffic).

## Experiment Log
### 2026-12-06 - kickoff
- Plan (phase 1, d512): SX-001 96-expert baseline (pretrain+midtrain, same probe tokens); SX-002 method (384 experts,
  aux, cut to S at 2424) with aux coef sweep; SX-003 384-expert uncut reference; SX-004 hard-mask probe routing then cut.
- 2026-12-06: probe fraction default raised from 0.1% to 1% (Larry: 0.1% likely too small to steer routing);
  5,243 probe tokens per 128x4096 batch, given to every run including the 96-expert baseline. 0.1% / 5% become ablations.

### 2026-12-06 23:10 - SX phase-1 pretraining (to step 2424, 1% probe)
- Command: scratchpad `launch_pretrain.sh all` = `belay_s7 --ladder s7n-muonc --size d512 --num-steps 3030
  --sexpert-midtrain-start 2424 --stop-after-steps 2424 --sexpert-probe-frac 0.01 --checkpoint-keep 606 --seed 0`
  + per-run `--model-set` (runs `sx0*-r2`, W&B marin-community/marin_moe; first attempt failed: zero-weight probe
  component skipped by `train_sets`, fixed in train.py).
- Result at step 2424 (pre-cut; probe-val = held-out Dolmino pool):

  | run | train CE | probe-val | dolmino-val | paloma macro | probe leak L0-5 | S/probe token |
  |---|---|---|---|---|---|---|
  | sx001 e96 | 2.697 | 2.487 | 2.914 | 3.276 | 0 (S = all) | 8 |
  | sx003 e384 | 2.572 | 2.444 | 2.878 | 3.252 | 1.0 | 1.6-2.5 |
  | sx002 aux 0.01 | 2.711 | 2.514 | 2.937 | 3.296 | 0.44-0.74 | 2.3-4.8 |
  | sx002 aux 0.1 | 2.817 | 2.588 | 3.014 | 3.364 | 0.47-0.71 | 2.4-4.4 |
  | sx002 aux 1 | 2.819 | - | - | - | 0.69-0.80 | 1.8-2.6 |
  | sx004 mask | 2.552 (step 2422) | | | | 0 | 8 |
- Interpretation: the summed aux loss is 14k-40k per probe token (288 non-S experts x 6 layers) and never converges;
  likely it fights QB (lowering non-S logits through the shared router lowers them for ordinary tokens too, and QB
  raises those experts' biases back) while consuming the router's Adam updates -> worse LM loss at every coefficient,
  leak only ~50%. Hard mask is free in pretraining.
- Next: midtrains (2424->3030, no probe): sx001-e96-mid, sx003-e384-mid (uncut), sx003-e384-cut (naive cut to S),
  sx002-aux0p01-cut, sx004-mask-cut.

### 2026-12-06 23:20 - SX phase-1 midtraining results (step 3030)
- Command: scratchpad `launch_midtrain.sh NAME SRC ...` = resume SRC's step-2424 checkpoint, `--sexpert-probe-frac 0`,
  cut runs add `--expert-keep-file s3://marin-us-east-02a/marin/raw/olmo3_sexpert/keep/s_stride4_d512.json`.

  | run | probe-val | dolmino-val | paloma macro | vs e96 (probe) |
  |---|---|---|---|---|
  | sx001-e96-mid (baseline) | 2.2685 | 2.2180 | 3.1649 | - |
  | sx003-e384-mid (uncut ceiling) | 2.2069 | 2.1125 | 3.1148 | -0.062 |
  | sx003-e384-cut (naive cut) | 2.3491 | 2.2962 | 3.2651 | +0.081 |
  | sx002-aux0p01-cut | 2.3853 | 2.3283 | 3.3122 | +0.117 |
  | sx004-mask-cut | 2.3198 | 2.2585 | 3.2516 | +0.051 |
- Interpretation (exploratory, single seed): no cut beats the 96-expert baseline. Hard mask recovers ~40% of the naive
  cut's gap; the aux loss is worse than no steering. 1% probe shapes only a sliver of S, which otherwise serves 25% of
  general traffic and must take everything at the cut with 606 steps to adapt.
- Next (round 2, launched 23:18): earlier cut of sx003 (all tokens restricted to S from step 1818 / 1212; resumed
  from copies at `s3://marin-us-east-02a/tmp/ttl=14d/sexpert-resume/`), hard mask with 5% / 10% probe. Then:
  S-only routing for a random fraction of all tokens (needs code).
- Artifact: https://claude.ai/artifact/ELppB7FNXZM5L2aUyFmTWL

### 2026-12-06 23:55 - Separability of the midtrain mix (`routing_analysis.py`, report `.../sexpert/analysis/routing_v1.json`)
- Command: `python -m experiments.sexpert.routing_analysis s3://marin-us-east-02a/marin/tmp/ttl=30d/sexpert/analysis/routing_v1.json
  sx003-e384-r2:2424,606,1212,1818 sx004-mask-r2:2424 sx001-e96-r2:2424` (H100x8, dropless local, ~196k tokens per category).
- Composition (zst bytes): Dolma 73% web / 21% sci PDF / 4% code / 1% math; Dolmino 28% HQ web / 21% math / 17% code /
  17% synth QA / 5% sci PDF / 4% STEM crawl / 4% reasoning.
- Routing (free, sx003@2424): Dolmino's own top-96 experts take 0.32-0.36 of its selections per layer (0.33-0.40 over
  steps 606-2424; mask run same); all-8-in-top-96 0.4-4%. Usage JS vs Dolma per layer 0.017-0.051; per category (L4):
  code 0.28, reasoning 0.20, math 0.11, synth QA 0.11, sci PDF 0.09, HQ web 0.04 (Dolma code 0.32).
- Untrained restriction cost (sx003@2424): any 96 experts ~+0.8 nats per category; Dolmino-top-96 helps only code
  (+0.29 vs +0.75 random). S and random 96 are equivalent.
- Interpretation: Dolmino is a broad mix (a third routes like pretrain web); QB spreads every topic over all experts, so
  no subset holds it. Favors training S as a standalone general sub-model (s-only, remap) over topic steering.
- Caveats: analysis docs lacked BOS; first text classifier undertrained (0.67 acc), not used.

### 2026-12-07 00:50 - Full-mix rounds 2-3 (cut midtrains, step 3030; baseline sx001-e96-mid probe-val 2.2685)
| run | probe-val | dolmino-val | paloma | vs e96 |
|---|---|---|---|---|
| sx006-mask-p10-cut | 2.2263 | 2.1721 | 3.2003 | -0.042 (unmatched probe; sx001-e96-p10-mid pending) |
| sx006-mask-p5-cut | 2.2666 | 2.2096 | 3.2203 | -0.002 (unmatched; sx001-e96-p5-mid pending) |
| sx007-sonly50-cut | 2.2712 | 2.2194 | 3.1701 | +0.003 |
| sx005-cut1212-mid | 2.2750 | 2.2267 | 3.1756 | +0.006 |
| sx007-sonly25-cut | 2.2765 | 2.2207 | 3.1826 | +0.008 |
| sx008-remap50-cut | 2.2782 | 2.2234 | 3.1785 | +0.010 |
| sx008-remap25-cut | 2.2861 | 2.2288 | 3.1932 | +0.018 |
| sx005-cut1818-mid | 2.2922 | 2.2413 | 3.1967 | +0.024 |
| sx003-e384-remapcut | 2.3605 | 2.3084 | 3.2774 | +0.092 |
- Training S to stand alone (S-only routing, earlier cut) closes the gap to < 0.01; more S-only tokens help.
- Ops: background hand-off loops stalled inside `iris job list` (no output); replaced with `watch_domain.sh`
  (timeout on every iris call, prints status changes).
- Launched single-domain rounds (`--sexpert-domain math|code`, scratchpad `launch_domain.sh`): baselines e48/e96/e192,
  e384 (cut to 48/96/192 + uncut), aux 0.01/0.1 for 200 steps, aux 0.01 always, mask 1%, mask 10% vs e96 10%,
  remap 25%, S-only 50%; every pretrain dumps per-step per-layer probe(=domain)-token expert counts to
  `<output>/probe_routing.npz`.

### 2026-12-07 02:40 - Math round results (sxm2-*, midtrain = Dolmino math, eval = held-out math probe)
| run | math-probe | vs matched baseline | paloma |
|---|---|---|---|
| sxm2-e96-mid (1% probe) | 1.1878 | - | 3.4819 |
| sxm2-e96-p10-mid (10% probe) | 1.1449 | - | 3.4382 |
| **sxm2-mask-p10-cut** | **1.1259** | **-0.019 vs e96-p10** (math-mid -0.020) | 3.6556 |
| sxm2-sonly50-cut | 1.1844 | -0.003 vs e96 | 3.4862 |
| sxm2-remap25-cut | 1.1968 | +0.009 | 3.5220 |
| sxm2-mask-cut | 1.1978 | +0.010 | 3.6771 |
| sxm2-aux1-s200-cut | 1.1991 | +0.011 | 3.6520 |
| sxm2-aux01-s200-cut | 1.2032 | +0.015 | 3.7001 |
| sxm2-aux01-cut | 1.2118 | +0.024 | 3.7221 |
| sxm2-e384-cut96 / 48 / 192 | 1.2190 / 1.2582 / 1.1805 | +0.031 / +0.045 (e48 1.2130) / +0.020 (e192 1.1608) | |
| sxm2-e384-mid (uncut) | 1.1424 | -0.045 | 3.4281 |
- Routing (probe_routing.npz): aux for only 200 steps leaves math S share 47-75% at step 2424 (free 22-32%).
- Full-mix probe-matched baselines: sx001-e96-p5-mid 2.2359 (mask-p5-cut +0.031), sx001-e96-p10-mid 2.2084
  (mask-p10-cut +0.018): the full-mix 10% "win" was the extra Dolmino-like data. Narrow domain flips the sign.
- Interpretation (exploratory, 1 seed; d512 seed noise ~0.0067): first matched win = math, hard mask, 10% probe,
  cut to 96 (-0.019), at a large general-loss cost (paloma +0.22). S-only 50% ties on math without general cost.
- Next: seed-1 replication of mask-p10 vs e96-p10; mask-p10 at S=48 vs e48-p10; small-S sweep (e16/e24, aux st8/16/24)
  running; code round midtrains running.

### 2026-12-07 05:00 - Code round + math small-S results
Code (midtrain/probe = Dolmino code; code-probe-val; baselines sxc-e96-mid 1.2691, sxc-e96-p10-mid 1.2317):
| run | code-probe | vs matched | paloma |
|---|---|---|---|
| **sxc-mask-p10-cut** | **1.2134** | **-0.018 vs e96-p10** | 3.6036 |
| sxc-aux1-s200-cut | 1.2660 | -0.003 | 3.5817 |
| sxc-aux01-s200-cut | 1.2703 | +0.001 | 3.6441 |
| sxc-mask-cut | 1.2724 | +0.003 | 3.6047 |
| sxc-aux01-cut | 1.2735 | +0.004 | 3.6364 |
| sxc-sonly50-cut | 1.2740 | +0.005 | 3.3947 |
| sxc-remap25-cut | 1.2747 | +0.006 | 3.4210 |
| sxc-e384-cut96 / 48 / 192 | 1.2957 / 1.3229 / 1.2650 | +0.027 / +0.028 (e48 1.2949) / +0.018 (e192 1.2468) | |
| sxc-e384-mid (uncut) | 1.2388 | -0.030 | 3.3411 |
Math small S (aux 0.1 first 200 steps, cut to S of 48/24/16 vs same-size baselines): st8 1.2334 vs e48 1.2130 (+0.020),
st16 1.2737 vs e24 1.2464 (+0.027), st24 1.2830 vs e16 1.2588 (+0.024); naive cuts 48/24/16: +0.045/+0.058/+0.055.
- Interpretation: the 10% hard mask + cut wins on both narrow domains (math -0.019, code -0.018) vs probe-matched
  96-expert baselines; on the full mix it loses (+0.018). At 1% probe, every steering method lands within +-0.006 of the
  baseline on code. Smaller S does not help the 1%-aux method on math.
- Ops: background watchers stalled (iris job list truncation with broad prefixes, then silent hangs); midtrains now
  launched by hand and tracked with a Monitor.

### 2026-12-07 06:10 - Math 10% hard mask: replication and S=48
| run | math-probe | matched baseline | gap | paloma |
|---|---|---|---|---|
| sxm2-mask-p10-cut (seed 0, 96) | 1.1259 | e96-p10 1.1449 | -0.019 | 3.6556 |
| sxm2-mask-p10-seed1-cut (seed 1, 96) | 1.1218 | e96-p10-seed1 1.1370 | -0.015 | 3.6642 |
| sxm2-mask-p10-st8-cut (48) | 1.1445 | e48-p10 1.1712 | -0.027 | 3.7407 |
- Replicated (2 seeds, mean -0.017; math-mid -0.020 / -0.018). Smaller S widens the win; 48-expert specialist ties the
  96-expert 10% baseline. Next: S = 24 / 16 (strides 16 / 24) vs e24-p10 / e16-p10; aux 0.1 200 steps at 10% (math, code).

### 2026-12-07 16:50 - Math 10% hard mask vs kept-expert count; aux at 10%
| kept | hard mask 10% -> cut | same-size baseline (10% probe) | gap | paloma (mask / base) |
|---|---|---|---|---|
| 96 | 1.1259 / 1.1218 (seeds 0/1) | 1.1449 / 1.1370 | -0.019 / -0.015 | 3.66 / 3.43 |
| 48 | 1.1445 | 1.1712 | -0.027 | 3.74 / 3.48 |
| 24 | 1.1765 | 1.2027 | -0.026 | 3.81 / 3.52 |
| 16 | 1.1798 | 1.2172 | -0.037 | 3.82 / 3.53 |
- The specialist's advantage grows as the kept set shrinks; the 16-expert specialist (1.180) beats the 24-expert
  baseline (1.203). Aux 0.1 for 200 steps at 10%: math 1.1461 (+0.001), code 1.2236 (-0.008); weaker than the mask.
- Compute equivalence: e96-p10 at 1.5x / 2x steps (4545 / 6060, midtrain from 3636 / 4848) midtraining now.

### 2026-12-07 17:30 - Round sxm3 (math, 10% probe, hard mask): core-vs-sink ideas
- Document sink experts (`sexpert_sink_groups`): non-S experts split into G groups; each training document may route
  only to S + one random group, so document-specific learning lands in sinks and shared structure in S / attention /
  shared experts (after "memorization sinks"). QB thresholds count each expert only on tokens allowed to use it
  (per-(token, expert) weights). Runs: G=18 (16 sink experts/doc) and G=36 (8/doc) cut to 96; G=23 with S=16 cut to 16.
- Whole-document S-only routing (`--sexpert-s-only-doc-frac` 0.25 / 0.5): every token of a sampled document routes to
  S only, matching the post-cut condition better than per-token S-only.
- Warmup-stable-decay (Larry): `--opt-set decay=606 --opt-set muonc_anneal_air=false` keeps LR and the LR-tied MuonC
  decay at peak until the midtrain switch, then cosine over the 606 midtrain steps; matched pairs at 96 and 16 kept.
- Compute equivalence: e96-p10 at 1.5x / 2x steps midtraining.
- Ops: midtrains now launched from a registry (`pending.sh`), run by hand at each check.
