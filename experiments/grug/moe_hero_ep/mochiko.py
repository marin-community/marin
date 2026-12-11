# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mochikos: H100 ladder rungs taken through every stage of Mochi's recipe, scaled to the rung.

Each rung runs five stages, each initialized from the previous stage's final checkpoint:

    4K pretraining -> 16K -> 65K -> 262K -> SFT at 262K

Pretraining is the H100 scaling ladder (791 tokens per active parameter) with the Harrier-to-September
mixture switch at 25% of training, as on the Mix25 ladder. The context phases are
``launch_h100_ladder_lce.py`` and the SFT is ``launch_h100_ladder_sft.py``.

The layouts are the ones each stage trained with on 8-H100 nodes. The 262K stages split each sequence over a
context axis. d1536 at 262K runs out of memory on 2 nodes with context axis 8 and stalls in its first update
on 4 nodes with context axis 8, as in marin-community/marin#11440.

The pretraining and context stages have a fixed version, ``CONTEXT_STAGE_VERSION``; ``--version`` sets the
SFT's. The seed-0 stages at that version already exist under ``s3://marin-us-east-02a/marin``: they hold the
final checkpoints of the Mix25 ladder's runs of the same recipe, copied there once. Run with
``MARIN_PREFIX=s3://marin-us-east-02a/marin`` on every cluster, so those stages are served from cache and
only the SFT trains. ``--stop-after ctx262k`` builds the stages before the SFT.

    python -m experiments.grug.moe_hero_ep.mochiko --size d512 --version 2026.12.11 --run
"""

import dataclasses

import click
from marin.execution.lazy import ArtifactStep
from marin.experiment.cli import build_options

from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import (
    LCE_PHASES,
    build_h100_ladder_lce_run,
)
from experiments.grug.moe_hero_ep.launch_h100_ladder_sft import build_h100_ladder_sft_run
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import (
    H100_LADDER_SIZES,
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
    "d1536": RungLayouts(Layout(8, 1), (Layout(8, 1), Layout(4, 4), Layout(4, 4)), Layout(4, 4)),
}


CONTEXT_STAGES = ("ctx4k", *(f"ctx{phase.seq_len // 1000}k" for phase in LCE_PHASES))
STAGES = (*CONTEXT_STAGES, "sft")
# The pretraining and context stages' version. Seed 0's artifacts at this version are the Mix25 ladder's runs.
CONTEXT_STAGE_VERSION = "2026.12.11"


def _run_tag(size: str, seed: int) -> str:
    return f"mochiko-{size}" if seed == 0 else f"mochiko-{size}-seed{seed}"


def _context_stages(size: str, seed: int) -> list[ArtifactStep[HeroThroughputResult]]:
    """``size``'s pretraining and context stages, in ``CONTEXT_STAGES`` order."""
    layouts = MOCHIKO_LAYOUTS[size]
    tag = _run_tag(size, seed)
    stage = build_h100_ladder_run(
        run_id=f"{tag}-{CONTEXT_STAGES[0]}",
        size=size,
        seed=seed,
        mixture_switch_fraction=MOCHIKO_MIXTURE_SWITCH_FRACTION,
        nodes=layouts.pretrain.nodes,
        context_axis_size=layouts.pretrain.context_axis_size,
        version=CONTEXT_STAGE_VERSION,
    )
    stages = [stage]
    for name, phase, layout in zip(CONTEXT_STAGES[1:], LCE_PHASES, layouts.lce, strict=True):
        stage = build_h100_ladder_lce_run(
            run_id=f"{tag}-{name}",
            size=size,
            phase=phase,
            initialize_from=stage,
            seed=seed,
            mixture_switch_fraction=MOCHIKO_MIXTURE_SWITCH_FRACTION,
            nodes=layout.nodes,
            context_axis_size=layout.context_axis_size,
            version=CONTEXT_STAGE_VERSION,
        )
        stages.append(stage)
    return stages


def mochiko_stages(
    size: str, *, seed: int = 0, stop_after: str = STAGES[-1]
) -> list[ArtifactStep[HeroThroughputResult]]:
    """One Mochiko rung's stages through ``stop_after``, in ``STAGES`` order."""
    stages = _context_stages(size, seed)
    if stop_after in CONTEXT_STAGES:
        return stages[: CONTEXT_STAGES.index(stop_after) + 1]
    layout = MOCHIKO_LAYOUTS[size].sft
    sft = build_h100_ladder_sft_run(
        run_id=f"{_run_tag(size, seed)}-sft",
        size=size,
        initialize_from=stages[-1],
        nodes=layout.nodes,
        context_axis_size=layout.context_axis_size,
    )
    return [*stages, sft]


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
@click.option(
    "--stop-after", type=click.Choice(STAGES), default=STAGES[-1], show_default=True, help="Last stage to build."
)
@build_options
def main(sizes: tuple[str, ...], seed: int, stop_after: str) -> list[ArtifactStep[HeroThroughputResult]]:
    return [stage for size in sizes for stage in mochiko_stages(size, seed=seed, stop_after=stop_after)]


if __name__ == "__main__":
    main()
