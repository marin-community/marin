# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mochikos: scaling-ladder rungs taken through every stage of Mochi's recipe, scaled to the rung.

Each rung runs five stages, each initialized from the previous stage's final checkpoint:

    4K pretraining -> 16K -> 65K -> 262K -> SFT at 262K

Pretraining is the scaling ladder of ``launch_h100_scaling_ladder.py`` (791 tokens per active parameter) with
the Harrier-to-September mixture switch at 25% of training, as on the Mix25 ladder. The context phases are
``launch_h100_ladder_lce.py`` and the SFT is ``launch_h100_ladder_sft.py``.

d512 through d1536 train on 8-H100 nodes, with the layouts each of their stages trained with. d2048 trains every
stage on 16 GB200 nodes, one NVLink domain. The 262K stages split each sequence over a context axis. d1536 at
262K runs out of memory on 2 nodes with context axis 8 and stalls in its first update on 4 nodes with context
axis 8, as in marin-community/marin#11440.

The pretraining and context stages have a fixed version, ``CONTEXT_STAGE_VERSION``; ``--version`` sets the
SFT's. The seed-0 stages at that version already exist under ``s3://marin-us-east-02a/marin``: they hold the
final checkpoints of the Mix25 ladder's runs of the same recipe, copied there once. Run with
``MARIN_PREFIX=s3://marin-us-east-02a/marin`` on every cluster, so those stages are served from cache and
only the SFT trains. d2048 has no cached stages and trains all five on GB200, so it runs with
``MARIN_PREFIX=s3://marin-us-east-08a/marin`` to keep its checkpoints next to the GB200 cluster.
``--stop-after ctx262k`` builds the stages before the SFT.

    python -m experiments.grug.moe_hero_ep.mochiko --size d512 --version 2026.12.11 --run
"""

import dataclasses

import click
from marin.execution.lazy import ArtifactStep
from marin.experiment.cli import build_options

from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import (
    LCE_16K,
    LCE_65K,
    LCE_262K,
    LCEPhase,
    build_h100_ladder_lce_run,
)
from experiments.grug.moe_hero_ep.launch_h100_ladder_sft import build_h100_ladder_sft_run
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import (
    LADDER_SIZES,
    build_h100_ladder_run,
)
from experiments.post_training.mochi_sft import MOCHI_SFT

# The Mix25 ladder's Harrier-to-September switch.
MOCHIKO_MIXTURE_SWITCH_FRACTION = 0.25


@dataclasses.dataclass(frozen=True)
class Layout:
    nodes: int
    context_axis_size: int


@dataclasses.dataclass(frozen=True)
class RungLayouts:
    ctx16k: Layout
    ctx65k: Layout
    ctx262k: Layout
    sft: Layout


MOCHIKO_LAYOUTS = {
    "d512": RungLayouts(ctx16k=Layout(1, 1), ctx65k=Layout(1, 1), ctx262k=Layout(1, 4), sft=Layout(1, 4)),
    "d768": RungLayouts(ctx16k=Layout(2, 1), ctx65k=Layout(1, 1), ctx262k=Layout(2, 8), sft=Layout(2, 8)),
    "d1024": RungLayouts(ctx16k=Layout(4, 1), ctx65k=Layout(1, 1), ctx262k=Layout(2, 8), sft=Layout(2, 8)),
    "d1536": RungLayouts(ctx16k=Layout(8, 1), ctx65k=Layout(4, 4), ctx262k=Layout(4, 4), sft=Layout(4, 4)),
    "d2048": RungLayouts(ctx16k=Layout(16, 1), ctx65k=Layout(16, 1), ctx262k=Layout(16, 4), sft=Layout(16, 4)),
}

STAGES = ("ctx4k", "ctx16k", "ctx65k", "ctx262k", "sft")
# The pretraining and context stages' version. Seed 0's artifacts at this version are the Mix25 ladder's runs, for
# d512 through d1536.
CONTEXT_STAGE_VERSION = "2026.12.11"


def mochiko_stages(size: str, *, seed: int = 0, stop_after: str = "sft") -> list[ArtifactStep[HeroThroughputResult]]:
    """One Mochiko rung's stages through ``stop_after``, in ``STAGES`` order."""
    layouts = MOCHIKO_LAYOUTS[size]
    tag = f"mochiko-{size}" if seed == 0 else f"mochiko-{size}-seed{seed}"

    def context_phase(
        stage: str, phase: LCEPhase, previous: ArtifactStep[HeroThroughputResult], layout: Layout
    ) -> ArtifactStep[HeroThroughputResult]:
        return build_h100_ladder_lce_run(
            run_id=f"{tag}-{stage}",
            size=size,
            phase=phase,
            initialize_from=previous,
            seed=seed,
            mixture_switch_fraction=MOCHIKO_MIXTURE_SWITCH_FRACTION,
            nodes=layout.nodes,
            context_axis_size=layout.context_axis_size,
            version=CONTEXT_STAGE_VERSION,
        )

    ctx4k = build_h100_ladder_run(
        run_id=f"{tag}-ctx4k",
        size=size,
        seed=seed,
        mixture_switch_fraction=MOCHIKO_MIXTURE_SWITCH_FRACTION,
        version=CONTEXT_STAGE_VERSION,
    )
    ctx16k = context_phase("ctx16k", LCE_16K, ctx4k, layouts.ctx16k)
    ctx65k = context_phase("ctx65k", LCE_65K, ctx16k, layouts.ctx65k)
    ctx262k = context_phase("ctx262k", LCE_262K, ctx65k, layouts.ctx262k)
    stages = [ctx4k, ctx16k, ctx65k, ctx262k]
    if stop_after != "sft":
        return stages[: STAGES.index(stop_after) + 1]
    sft = build_h100_ladder_sft_run(
        run_id=f"{tag}-sft",
        size=size,
        recipe=MOCHI_SFT,
        initialize_from=ctx262k,
        nodes=layouts.sft.nodes,
        context_axis_size=layouts.sft.context_axis_size,
    )
    return [*stages, sft]


@click.command()
@click.option(
    "--size",
    "sizes",
    required=True,
    multiple=True,
    type=click.Choice(LADDER_SIZES),
    help="Rung to build; repeatable. Each rung's stages run in order.",
)
@click.option("--seed", type=int, default=0, show_default=True, help="Trainer seed for pretraining and LCE.")
@click.option("--stop-after", type=click.Choice(STAGES), default="sft", show_default=True, help="Last stage to build.")
@build_options
def main(sizes: tuple[str, ...], seed: int, stop_after: str) -> list[ArtifactStep[HeroThroughputResult]]:
    return [stage for size in sizes for stage in mochiko_stages(size, seed=seed, stop_after=stop_after)]


if __name__ == "__main__":
    main()
