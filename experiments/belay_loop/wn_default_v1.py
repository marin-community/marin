# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn WN default v1: the weight-normalized MuonH recipe the optimizer campaign improves on.

Tracking issue: https://github.com/marin-community/marin/issues/11785 ("Better optimizer for Belay ladder").
W&B: https://wandb.ai/marin-community/belay-wn

What the recipe is
------------------
Matrices (every attention/MLP/expert matrix)
    MuonH on the sphere with a learned log-radius ("radial MuonH", variant ``softcap-tld-*``): each matrix's
    direction is updated by Muon's Newton-Schulz direction and retracted to its radius; the radius is a learned
    scalar with a soft log-bound of +/-2 around its start (``RADIAL_CAP=2``). Start radius r0 x 2*sqrt(2)
    (``--r0-mult 2.8284271247461903``).
Matrix step size (angle per step)
    AIR, the angular step-size path built for the run's step count (``ELR_AIR=air``) with alpha = K/4
    (``AIR_ALPHA_DIV=4``) and cumulative angle x1.05 (``AIR_CUM_MULT=1.05``); the recipe's warmup and its last value.
Radii
    Family pin (``RADIAL_PIN=family``): within each stacked matrix family (the per-layer slices of one parameter)
    the squared radii keep their initial total, so radius only moves between slices. Bounded (``RADIAL_PIN_RHO=1.25``):
    each slice's share is clipped so an average slice can grow to at most 1.25x its starting radius.
Adam side
    Belay X0281's Adam side (``ADAM_ALIGN=muonc``): AdamW 0.05 on the rank >= 2 leaves of every Adam group, router
    weights and token_embed on AdamC 0.3. Adam peak LR x1 (``ADAM_LR_MULT=1``).
Head
    AdamH head with the learned logit temperature s(t)^2 (tl-d) and the head logit multiplier c from the closed-form
    head law (``hlw_law.training_c``, the ``-hlw-`` in the variant name).

Ladder (2026-12-06 update): Block AttnRes uses two layers per block at every rung (``belay_s7.ATTN_RES_LAYERS_PER_BLOCK``;
d512 3 blocks, d768 4, d1024 6, d1280 8, d1536 10) instead of a fixed 8 blocks. Commands from this branch build the
updated ladder. The control runs listed in ``RUNGS`` predate the update (8 blocks) except d1280, whose 16 layers already
formed 8 blocks of two; new default-v1 controls on the updated ladder replace them as they finish.

Logging-only settings (no effect on the update): ``PSN_SLICE_NORMS``, ``KEEP_TRAIN_LOSS``,
``LOOP_HIDDEN_NORM_EVERY``, ``LOOP_ANGLE_EVERY``. ``LOOP_CHIPS`` is the GPU count of the host gang.

Where it comes from
-------------------
Settled 2026-12-06 from r13947 (d1536). The speedrun, d512 and d768-d1280 controls below ran this exact environment
at ``REFERENCE_COMMIT`` (speedrun/d512) or its parent line (d768-d1280, commit 9fc36501c). d1536 runs through its own
runner (``experiments/belay/historical_center.py``), which is on the ``D1536_BRANCH`` line, not this one.

Usage
-----
    python -m experiments.belay_loop.wn_default_v1 speedrun          # the arm command (run from the repo root)
    python -m experiments.belay_loop.wn_default_v1 d768 --rloop NAME # wrapped in an rloop arm submission
    python -m experiments.belay_loop.wn_default_v1 --list
"""

import argparse
import dataclasses
import shlex
import sys

RECIPE = "wn-default-v1"
REFERENCE_COMMIT = "756178993e9585cb2a590c1d47f047f365e4de5e"
D1536_BRANCH = "belay-wn/d1536-runner"
D1536_COMMIT = "ea3f8b2582337602e23eb792872cec9389a5cead"  # r13947's commit; the branch head only adds W&B routing
R0_MULT = "2.8284271247461903"  # 2 sqrt(2)

ENV = {
    "PSN_SLICE_NORMS": "1",
    "KEEP_TRAIN_LOSS": "1",
    "LOOP_HIDDEN_NORM_EVERY": "10",
    "LOOP_ANGLE_EVERY": "10",
    "ADAM_LR_MULT": "1",
    "ELR_AIR": "air",
    "AIR_ALPHA_DIV": "4",
    "AIR_CUM_MULT": "1.05",
    "RADIAL_CAP": "2",
    "RADIAL_PIN": "family",
    "RADIAL_PIN_RHO": "1.25",
    "ADAM_ALIGN": "muonc",
}
"""The recipe's environment for ``experiments/belay_loop/arm.sh ... ladder`` (``speedrun_arm.py`` reads every key)."""


@dataclasses.dataclass(frozen=True)
class Rung:
    args: tuple[str, ...]
    chips: int
    device: str
    reference_run: str
    steps: int
    mode: str = "gpu"


RUNGS = {
    "speedrun": Rung(
        ("--rung", "d512", "--num-steps", "3030", "--variant", "softcap-tld-hlw-speedrun", "--seed", "408"),
        8, "h100", "r14007", 3030,
    ),
    "speedrun-tpu": Rung(
        ("--rung", "d512", "--num-steps", "3030", "--variant", "softcap-tld-hlw-speedrun", "--seed", "408"),
        0, "v4-512", "r13998", 3030, mode="tpu",
    ),
    "d512": Rung(("--rung", "d512", "--variant", "softcap-tld-hlw-d512", "--seed", "8"), 8, "h100", "r14006", 10767),
    "d768": Rung(("--rung", "d768", "--variant", "softcap-tld-hlw-d768", "--seed", "8"), 8, "h100", "r13944", 30389),
    "d1024": Rung(("--rung", "d1024", "--variant", "softcap-tld-hlw-d1024", "--seed", "2"), 8, "h100", "r13945", 39210),
    "d1280": Rung(("--rung", "d1280", "--variant", "softcap-tld-hlw-d1280", "--seed", "1"), 32, "h100", "r13946", 20023),
}
"""Per-rung ladder arguments, host size and the default-v1 control run on the campaign's W&B project."""

D1536 = Rung((), 32, "h100", "r13947", 35568)
D1536_ENV = {"KEEP_TRAIN_LOSS": "1", "RADIAL_PIN": "family", "RADIAL_PIN_RHO": "1.25", "ADAM_ALIGN": "muonc"}
"""d1536 (seed 0): ``historical_center.build`` fixes softcap cap 2, AIR alpha K/4 x1.05 and r0 x 2 sqrt(2) itself."""


def env_for(rung: str) -> dict[str, str]:
    if rung == "d1536":
        return {**D1536_ENV, "LOOP_CHIPS": str(D1536.chips), "ARM_MODULE": "experiments.belay.historical_center"}
    r = RUNGS[rung]
    env = dict(ENV)
    if r.mode == "gpu":
        env = {"LOOP_CHIPS": str(r.chips), **env}
    return env


def command(rung: str, lad_index: str | None = None) -> str:
    """The arm command for ``rung``, run from the repository root (``LAD_INDEX`` names the run's result index)."""
    env = env_for(rung)
    if lad_index and rung != "d1536":  # the d1536 runner keeps its own store
        env = {"LAD_INDEX": lad_index, **env}
    words = ["env", *(f"{k}={v}" for k, v in env.items()), "bash", "experiments/belay_loop/arm.sh"]
    if rung == "d1536":
        words.append("gpu")
    else:
        r = RUNGS[rung]
        accum = "8" if r.mode == "tpu" else "1"
        words += [r.mode, "ladder", *r.args, "--r0-mult", R0_MULT, "--grad-accum", accum]
    return shlex.join(words)


def rloop_command(rung: str, name: str, lad_index: str) -> str:
    r = D1536 if rung == "d1536" else RUNGS[rung]
    chips = ["--chips", str(r.chips)] if r.chips else []
    return shlex.join(["rloop", "arm", "--dir", ".", "--name", name, "--device", r.device, *chips, "--no-wait",
                       "--question", f"{RECIPE} {rung}", "--"]) + " " + command(rung, lad_index)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("rung", nargs="?", choices=[*RUNGS, "d1536"])
    p.add_argument("--lad-index", default=None, help="LAD_INDEX for the run's index entry (default: unset)")
    p.add_argument("--rloop", metavar="NAME", default=None, help="print an rloop arm submission with this name")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.list or a.rung is None:
        for name, r in [*RUNGS.items(), ("d1536", D1536)]:
            print(f"{name:13s} {r.device:7s} chips={r.chips:<3d} steps={r.steps:<6d} control={r.reference_run}")
        return
    if a.rung == "d1536":
        print(f"# run from a checkout of {D1536_BRANCH} (r13947: {D1536_COMMIT[:9]})", file=sys.stderr)
    if a.rloop:
        print(rloop_command(a.rung, a.rloop, a.lad_index or f"s3://BUCKET/index-{RECIPE}-{a.rung}"))
    else:
        print(command(a.rung, a.lad_index))


if __name__ == "__main__":
    main()
