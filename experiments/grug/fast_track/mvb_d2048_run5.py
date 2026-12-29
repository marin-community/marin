# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run 5 of the Mochi-vs-Belay d2048 comparison (#13705): run 4 (``mvb_d2048_run4``) with a simplified architecture.

On top of run 4: no MoE latent (experts read the full hidden state), 512 routed experts at width ``3 * HIDDEN / 8``
with 12 active and no shared expert, GQA (16 query heads, 4 KV heads, qk-norm, qk_mult 1.3) in place of MLA on the
global layers, no gated norms, RMS-normalized AttnRes values, AttnRes queries at 0.05x the Adam LR, and a matrix LR
warmup that ramps into the AIR peak, a transient early LM loss after layer 2
(weight 0.1 annealed to 0 over the first 2,000 steps; LLAL, arXiv 2612.17604), and 8-step Polar Express
Newton-Schulz with NorMuon on the routed experts' neuron axis after it. The gradient-norm clip is split: the AttnRes
pseudo-queries clip at 0.5 on their own norm and every other gradient at 1.0 on the rest (in run 4 the queries were
almost all of the global norm); the queries take Adam betas 0.95 / 0.99.

    # plan only
    uv run python -m experiments.grug.fast_track.mvb_d2048_run5 --run-id <id>
    # a smoke of the same program: N steps, no checkpoints, no eval
    uv run python -m experiments.grug.fast_track.mvb_d2048_run5 --run-id <id>-smoke --smoke 200 --run
    uv run python -m experiments.grug.fast_track.mvb_d2048_run5 --run-id <id> --run

Arguments after these are passed to ``experiments.grug.fast_track.launch`` and override it.
"""

import sys

from experiments.grug.fast_track import mvb_d2048, mvb_d2048_run4

EXPERT_WIDTH = 3 * mvb_d2048.HIDDEN // 8
KV_HEADS = 4
# The early LM aux loss decays to zero over the first 2,000 steps (~2.5% of the run).
AUX_LM_STEPS = 2000

RUN5_MODEL_SETTINGS = (
    "latent_dim=none",
    f"intermediate_dim={EXPERT_WIDTH}",
    "shared_expert_intermediate_dim=0",
    "num_experts_per_token=12",
    "mla=false",
    "qk_norm=true",
    "qk_mult=1.3",
    f"global_kv_heads={KV_HEADS}",
    f"num_kv_heads={KV_HEADS}",
    "sublayer_gated_norm=false",
    "embed_gated_norm=false",
    "final_gated_norm=false",
    "attn_res_normalize_values=true",
    "aux_lm_layers=2",
    "aux_lm_weight=0.1",
    f"aux_lm_frac={AUX_LM_STEPS / mvb_d2048.NUM_STEPS}",
)
RUN5_OPT_SETTINGS = (
    "attn_res_query_lr_scale=0.05",
    "muonc_anneal_air_warmup_to_peak=true",
    "coefficient_type=polar_express",
    "backend_steps=8",
    "attn_res_max_grad_norm=0.5",
    "attn_res_query_beta1=0.95",
    "attn_res_query_beta2=0.99",
    "normuon_experts=true",
    "normuon_axis=neuron",
)


def recipe_args() -> list[str]:
    """Launcher arguments for run 5 without the run id and ``--run``."""
    args = mvb_d2048_run4.recipe_args()
    for setting in RUN5_MODEL_SETTINGS:
        args += ["--model-set", setting]
    for setting in RUN5_OPT_SETTINGS:
        args += ["--opt-set", setting]
    return args


if __name__ == "__main__":
    mvb_d2048.launch_recipe(recipe_args(), sys.argv[1:])
