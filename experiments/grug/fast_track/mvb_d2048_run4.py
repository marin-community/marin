# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run 4 of the Mochi-vs-Belay d2048 comparison (#13705): run 3 (``mvb_d2048``) plus the Belay optimizer.

The Belay Ckpt Dec 05 2026 optimizer (``belay_s7 --ladder s7n-muonc``, Belay X0281) on run 3's model, data and step
count: a cosine LR schedule with MuonH decay power 0.7, MuonC matrices with the LR-annealed decay at the per-rung
``lambda`` rule (``lambda = 0.2 * 145.16 / (lr_max N)``, about 0.051 at d2048) and a 5% decay floor, the
control-matched AIR matrix LR path, and AdamC on the head, router and token embedding. The peak LRs stay those of
``MoeHeuristic``, as in runs 1-3.

    # plan only
    uv run python -m experiments.grug.fast_track.mvb_d2048_run4 --run-id <id>
    # a smoke of the same program: N steps, no checkpoints, no eval
    uv run python -m experiments.grug.fast_track.mvb_d2048_run4 --run-id <id>-smoke --smoke 200 --run
    uv run python -m experiments.grug.fast_track.mvb_d2048_run4 --run-id <id> --run

Arguments after these are passed to ``experiments.grug.fast_track.launch`` and override it.
"""

import sys

from experiments.grug.fast_track import mvb_d2048

# belay_s7.S7N_MUONC_ARGS at belay-ckpt-2026-12-05. muonc_anneal_decay_lr_steps is lr_max * N of the d512 rung.
BELAY_OPT_SETTINGS = (
    "lr_schedule=cosine",
    "muonh_decay_power=0.7",
    "muonc_anneal_decay=0.2",
    "muonc_anneal_decay_lr_steps=145.16257629560624",
    "muonc_anneal_decay_floor_frac=0.05",
    "muonc_anneal_air=true",
    "muonc_anneal_adamc=12.5",
    "adamc_adam_decay=0.3",
)


def recipe_args() -> list[str]:
    """Launcher arguments for run 4 without the run id and ``--run``."""
    args = mvb_d2048.recipe_args()
    for setting in BELAY_OPT_SETTINGS:
        args += ["--opt-set", setting]
    return args


if __name__ == "__main__":
    mvb_d2048.launch_recipe(recipe_args(), sys.argv[1:])
