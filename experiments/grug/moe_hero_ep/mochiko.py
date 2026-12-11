# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mochikos: H100 ladder rungs taken through every stage of Mochi's recipe, scaled to the rung.

Each rung runs five stages, each initialized from the previous stage's final checkpoint:

    4K pretraining -> 16K -> 65K -> 262K -> SFT at 262K

Pretraining is the H100 scaling ladder (791 tokens per active parameter) with the Harrier-to-September
mixture switch at 25% of training, as on the Mix25 ladder. The context phases are
``launch_h100_scaling_ladder.py --lce-phase`` and the SFT is ``launch_h100_ladder_sft.py``.

The layouts are the ones each stage trained with on 8-H100 nodes. Some long-context layouts stall in their
first update (marin-community/marin#11440), so the 262K stages split sequences over a context axis of 4 or 8.
d1536 at 262K does not fit on 2 nodes and stalls on 4, where it needs the #11440 workaround: submit with
``-e CUDA_LAUNCH_BLOCKING 1`` and ``--xla_gpu_disable_async_collectives=ALLCOLLECTIVES`` in ``XLA_FLAGS``.

    python -m experiments.grug.moe_hero_ep.mochiko --size d512 --version 2026.12.11 --run
"""

import dataclasses

import click
from marin.execution.lazy import ArtifactStep
from marin.experiment.cli import build_options

from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_h100_ladder_sft import build_h100_ladder_sft_run
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import (
    H100_LADDER_SIZES,
    LCE_PHASES,
    build_h100_ladder_run,
)

# The Mix25 ladder's Harrier-to-September switch.
MOCHIKO_MIXTURE_SWITCH_FRACTION = 0.25


@dataclasses.dataclass(frozen=True)
class Layout:
    nodes: int
    context_axis_size: int


@dataclasses.dataclass(frozen=True)
class RungLayouts:
    pretrain: Layout
    lce: tuple[Layout, ...]
    """One layout per LCE phase."""
    sft: Layout


MOCHIKO_LAYOUTS = {
    "d512": RungLayouts(Layout(1, 1), (Layout(1, 1), Layout(1, 1), Layout(1, 4)), Layout(1, 4)),
    "d768": RungLayouts(Layout(2, 1), (Layout(2, 1), Layout(1, 1), Layout(2, 8)), Layout(2, 8)),
    "d1024": RungLayouts(Layout(4, 1), (Layout(4, 1), Layout(1, 1), Layout(2, 8)), Layout(2, 8)),
    "d1536": RungLayouts(Layout(8, 1), (Layout(8, 1), Layout(4, 4), Layout(4, 8)), Layout(4, 8)),
}


def mochiko_stages(size: str, *, seed: int = 0) -> list[ArtifactStep[HeroThroughputResult]]:
    """The five stages of one Mochiko rung, in training order."""
    layouts = MOCHIKO_LAYOUTS[size]
    tag = f"mochiko-{size}" if seed == 0 else f"mochiko-{size}-seed{seed}"
    stage = build_h100_ladder_run(
        run_id=f"{tag}-ctx4k",
        size=size,
        seed=seed,
        mixture_switch_fraction=MOCHIKO_MIXTURE_SWITCH_FRACTION,
        nodes=layouts.pretrain.nodes,
        context_axis_size=layouts.pretrain.context_axis_size,
    )
    stages = [stage]
    for phase_number, (phase, layout) in enumerate(zip(LCE_PHASES, layouts.lce, strict=True), start=1):
        stage = build_h100_ladder_run(
            run_id=f"{tag}-ctx{phase.seq_len // 1000}k",
            size=size,
            seed=seed,
            mixture_switch_fraction=MOCHIKO_MIXTURE_SWITCH_FRACTION,
            lce_phase=phase_number,
            initialize_from=stage,
            nodes=layout.nodes,
            context_axis_size=layout.context_axis_size,
        )
        stages.append(stage)
    stages.append(
        build_h100_ladder_sft_run(
            run_id=f"{tag}-sft",
            size=size,
            initialize_from=stage,
            nodes=layouts.sft.nodes,
            context_axis_size=layouts.sft.context_axis_size,
        )
    )
    return stages


@click.command()
@click.option(
    "--size",
    "sizes",
    required=True,
    multiple=True,
    type=click.Choice(H100_LADDER_SIZES),
    help="Rung to build; repeatable. Each rung's stages run in order.",
)
@click.option("--seed", type=int, default=0, show_default=True, help="Trainer seed for pretraining and LCE.")
@build_options
def main(sizes: tuple[str, ...], seed: int) -> list[ArtifactStep[HeroThroughputResult]]:
    return [mochiko_stages(size, seed=seed)[-1] for size in sizes]


if __name__ == "__main__":
    main()
