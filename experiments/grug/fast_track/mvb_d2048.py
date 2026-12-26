# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run 3 of the Mochi-vs-Belay d2048 comparison (#13705): the Belay architecture on the Mochi optimizer and data.

Runs 1-2 are the Mochi hero recipe (bf16, then MXFP8) on ``experiments.grug.moe_hero_ep.launch_scaling_ladder``.
This run keeps their shape (d2048 x 32 layers, 16 heads, 512 experts top-8, two shared experts, latent MoE at half
width), token budget (80,680 steps of 4096 x 4096), MXFP8 coverage and MuonH optimizer settings, and swaps in the
Belay S7 architecture: ungated ReLU^2 routed and shared experts of width 0.75 d, Block AttnRes over 8 blocks, KDA
local layers, and MLA global layers (512-dim KV latent) with the Inkling relative-position bias. It reads the Harrier
cells without the Harrier phase and with each cell fully permuted (``TrainData.HARRIER_MAIN_COOLDOWN``).

    # plan only
    uv run python -m experiments.grug.fast_track.mvb_d2048 --run-id <id>
    # seed the XLA autotune cache (one GPU), then the run
    uv run python -m experiments.grug.fast_track.mvb_d2048 --run-id <id>-seed --seed-xla-autotune-cache --run
    uv run python -m experiments.grug.fast_track.mvb_d2048 --run-id <id> --run
    # a smoke of the same program: N steps, no checkpoints, no eval
    uv run python -m experiments.grug.fast_track.mvb_d2048 --run-id <id>-smoke --smoke 200 --run

Arguments after these are passed to ``experiments.grug.fast_track.launch`` and override it.
"""

import sys

from experiments.grug.fast_track import launch

VERSION = "2026.12.23"
NUM_STEPS = 80680
# Permanent checkpoints every 20% of the run, as runs 1-2.
CHECKPOINT_EVERY = 16136
# Runs 1-2 eval every 5% of the run.
EVAL_EVERY = 4034
HIDDEN = 2048
WIDTH = 3 * HIDDEN // 4

MODEL_SETTINGS = (
    "num_experts=512",
    f"intermediate_dim={WIDTH}",
    f"shared_expert_intermediate_dim={WIDTH}",
    f"mla_num_heads={HIDDEN // 128}",
    # Runs 1-2 route with the hero's capacity factor.
    "capacity_factor=1.15",
    # Belay S7 architecture.
    "moe_ungated_relu2=true",
    "shared_ungated_relu2=true",
    "attn_res=true",
    "attn_res_num_blocks=8",
    "attn_res_plain_sum=false",
    "local_mixer=kda",
    "mla=true",
    "inkling_relpos=true",
    "mla_kv_latent_dim=512",
    "qk_norm=false",
    "mla_q_norm=true",
    "mla_k_norm=true",
    "rel_extent=512",
    # MXFP8 as run 2: routed experts (with their weight gradients) and dense projections.
    "fp8_recipe=mxfp8",
    "mxfp8_expert_wgrad=true",
    "mxfp8_fused_grad_quant=true",
    "moe_mxfp8_dispatch=false",
    # GB200 kernels of the Belay hero-mfu stack.
    "moe_implementation=ragged_all_to_all",
    "moe_shared_placement=overlap",
    "moe_ungated_kernel=true",
    "sconv_impl=triton_gpu",
    "gpu_attention=gpu_fa4_cute_sm100",
    "gated_norm_implementation=fused",
    "attn_res_fused_block_mix=true",
    "attn_res_fused_source_grads=true",
    "kda_chunk_size=32",
    "kda_onchip_decay_gate=true",
    "kda_state_block_v=64",
    "kda_state_primal_block_v=64",
    "kda_state_num_stages=3",
    "kda_state_grads=pallas",
    "scan_layers=true",
    "scan_save_routed_output=true",
)
OPT_SETTINGS = (
    # Runs 1-2 clip the global gradient norm at 1.0.
    "max_grad_norm=1.0",
)
SLOP_FACTOR = 100
MEM_FRACTION = 0.78


def recipe_args() -> list[str]:
    """Launcher arguments for run 3 without the run id and ``--run``."""
    xla_flags = " ".join(
        (
            "--xla_gpu_enable_latency_hiding_scheduler=true",
            "--xla_gpu_enable_command_buffer=",
            f"--xla_gpu_memory_limit_slop_factor={SLOP_FACTOR}",
        )
    )
    args = ["--size", "gb200-d2048", "--recipe", "baseline", "--version", VERSION]
    args += ["--train-data", launch.TrainData.HARRIER_MAIN_COOLDOWN.value, "--num-steps", str(NUM_STEPS)]
    args += ["--eval-every", str(EVAL_EVERY), "--save-checkpoints", "--checkpoint-keep", str(CHECKPOINT_EVERY)]
    args += ["--resume-save-minutes", "60", "--ragged-transport", "device", "--pipeline-depth", "1"]
    args += ["--max-retries", "100", "--job-env", f"XLA_FLAGS={xla_flags}"]
    args += ["--job-env", f"XLA_PYTHON_CLIENT_MEM_FRACTION={MEM_FRACTION}"]
    for setting in MODEL_SETTINGS:
        args += ["--model-set", setting]
    for setting in OPT_SETTINGS:
        args += ["--opt-set", setting]
    return args


def launch_recipe(args: list[str], argv: list[str]) -> None:
    """Run the launcher on the recipe ``args`` followed by the command line ``argv`` (``--smoke N`` included)."""
    if "--smoke" in argv:
        # A short run of the same program: no checkpoints, no eval, stop after N steps of the full schedule.
        i = argv.index("--smoke")
        steps, argv = argv[i + 1], argv[:i] + argv[i + 2 :]
        args = [a for a in args if a != "--save-checkpoints"] + ["--no-eval", "--stop-after-steps", steps]
    args = [*args, *argv]
    sys.argv = [sys.argv[0], *args]
    launch.main.main(args=args)


if __name__ == "__main__":
    launch_recipe(recipe_args(), sys.argv[1:])
