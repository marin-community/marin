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
