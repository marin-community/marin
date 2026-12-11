# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sweep the SFT learning rate over Mochiko rungs, to forecast the best rate for the hero.

Each run SFTs one rung from its 262K checkpoint at a multiple of the Mochi rule (1% of the rung's peak Muon
rate). The grid is rungs x multipliers x data seeds; the budget, replay share and SFT stores are the same for
every run, so one invocation is one data mix:

    python -m experiments.grug.moe_hero_ep.sft_lr_sweep --size d512 --size d768 \
        --lr-multiplier 1 --lr-multiplier 8 --lr-multiplier 16 --budget-fraction 0.1 --replay-fraction 0.1 \
        --version 2026.12.12 --run

A rung starts from its Mochiko 262K stage, which trains first if it has not run. ``--initialize-from`` starts
a rung from a finished 262K run stored under another name. Score the final checkpoints with
``score_held_out.py`` and fit the forecast with ``sft_lr_forecast.py``.
"""

import dataclasses
import itertools
from pathlib import Path

import click
from marin.execution.lazy import ArtifactStep
from marin.experiment.cli import build_options

from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_h100_ladder_sft import (
    SFT_REPLAY_FRACTION,
    LadderSftVariant,
    build_h100_ladder_sft_run,
)
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import H100_LADDER_SIZES, adopted_run
from experiments.grug.moe_hero_ep.launch_hero_sft import SFT_STORES_MANIFEST
from experiments.grug.moe_hero_ep.mochiko import MOCHIKO_LAYOUTS, mochiko_stages

# The stage before SFT in ``mochiko_stages``: the 262K phase.
LCE_262K_STAGE = -2


def sweep_run_id(size: str, variant: LadderSftVariant) -> str:
    return f"mochiko-{size}-sft-{variant.tag}" if variant.tag else f"mochiko-{size}-sft"


def sft_lr_sweep(
    sizes: tuple[str, ...],
    lr_multipliers: tuple[float, ...],
    data_seeds: tuple[int | None, ...],
    base: LadderSftVariant,
    initialize_from: dict[str, str],
) -> list[ArtifactStep[HeroThroughputResult]]:
    """One SFT run per rung, multiplier and data seed; every other field of ``base`` is shared.

    ``initialize_from`` maps a rung to the output root of a finished 262K run to start from instead of the
    rung's Mochiko stage.
    """
    runs = []
    for size in sizes:
        layout = MOCHIKO_LAYOUTS[size].sft
        start = (
            adopted_run(f"mochiko-{size}-sft", initialize_from[size])
            if size in initialize_from
            else mochiko_stages(size)[LCE_262K_STAGE]
        )
        for lr_multiplier, data_seed in itertools.product(lr_multipliers, data_seeds):
            variant = dataclasses.replace(base, lr_multiplier=lr_multiplier, data_seed=data_seed)
            runs.append(
                build_h100_ladder_sft_run(
                    run_id=sweep_run_id(size, variant),
                    size=size,
                    initialize_from=start,
                    variant=variant,
                    nodes=layout.nodes,
                    context_axis_size=layout.context_axis_size,
                )
            )
    return runs


def _initialize_from(values: tuple[str, ...]) -> dict[str, str]:
    roots = {}
    for value in values:
        size, separator, root = value.partition("=")
        if not separator or size not in H100_LADDER_SIZES:
            raise click.BadParameter(f"expected SIZE=RUN_ROOT with SIZE in {H100_LADDER_SIZES}, got {value!r}")
        roots[size] = root
    return roots


@click.command()
@click.option(
    "--size", "sizes", required=True, multiple=True, type=click.Choice(H100_LADDER_SIZES), help="Rung; repeatable."
)
@click.option(
    "--lr-multiplier",
    "lr_multipliers",
    required=True,
    multiple=True,
    type=click.FloatRange(min=0, min_open=True),
    help="Muon learning rate as a multiple of the Mochi rule; repeatable.",
)
@click.option(
    "--data-seed",
    "data_seeds",
    multiple=True,
    type=int,
    help="Data-order seed; repeatable. Default: one run per point in the trainer seed's order.",
)
@click.option(
    "--adam-muon-ratio",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
    help="Adam learning rate over the Muon learning rate.",
)
@click.option(
    "--budget-fraction",
    type=click.FloatRange(min=0, max=1, min_open=True),
    default=1.0,
    show_default=True,
    help="Share of each rung's Mochi-scaled SFT updates to train.",
)
@click.option(
    "--replay-fraction",
    type=click.FloatRange(min=0, max=1, max_open=True),
    default=SFT_REPLAY_FRACTION,
    show_default=True,
    help="Share of each mixture block drawn from long-context replay.",
)
@click.option(
    "--stores-manifest",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=SFT_STORES_MANIFEST,
    help=f"Manifest of the packed SFT stores to pool: the SFT data mix. Default: {SFT_STORES_MANIFEST.name}.",
)
@click.option(
    "--initialize-from",
    "initialize_from",
    multiple=True,
    metavar="SIZE=RUN_ROOT",
    help="Start a rung from this finished 262K run instead of its Mochiko stage; repeatable.",
)
@build_options
def main(
    sizes: tuple[str, ...],
    lr_multipliers: tuple[float, ...],
    data_seeds: tuple[int, ...],
    adam_muon_ratio: float,
    budget_fraction: float,
    replay_fraction: float,
    stores_manifest: Path,
    initialize_from: tuple[str, ...],
) -> list[ArtifactStep[HeroThroughputResult]]:
    base = LadderSftVariant(
        adam_muon_ratio=adam_muon_ratio,
        budget_fraction=budget_fraction,
        replay_fraction=replay_fraction,
        stores_manifest=stores_manifest,
    )
    return sft_lr_sweep(sizes, lr_multipliers, data_seeds or (None,), base, _initialize_from(initialize_from))


if __name__ == "__main__":
    main()
