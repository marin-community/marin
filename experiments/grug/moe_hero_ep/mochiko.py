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

The Mix25 ladder already trained the seed-0 pretraining and context stages. For seed 0 those stages copy the
matching Mix25 run's final checkpoint into the Mochiko artifact, so only the SFT trains. Other seeds train
every stage. ``--stop-after ctx262k`` builds the stages before the SFT.

Run with ``MARIN_PREFIX=s3://marin-us-east-02a/marin`` on every cluster: the copied stages and the built
validation caches live under that prefix.

    python -m experiments.grug.moe_hero_ep.mochiko --size d512 --version 2026.12.11 --run
"""

import dataclasses

import click
from fray.types import ResourceConfig
from marin.execution.build_context import resolve_version
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.execution.remote import remote
from marin.experiment.cli import build_options
from marin.experiment.namespacing import user_namespaced_name
from rigging.filesystem.transfer import execute_sync, sync_plan

from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import (
    LCE_PHASES,
    build_h100_ladder_lce_run,
    lce_continuation,
)
from experiments.grug.moe_hero_ep.launch_h100_ladder_sft import build_h100_ladder_sft_run
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import (
    H100_LADDER_SIZES,
    _h100_ladder_rung,
    build_h100_ladder_run,
    final_checkpoint_path,
    ladder_schedule,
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
# Output roots of the finished Mix25 runs, by context stage. They trained with seed 0.
_MIX25_RUN_ROOTS = {
    "ctx4k": "s3://marin-us-east-02a/marin/users/held/grug/h100-mix25-20260912-{size}/dev",
    "ctx16k": "s3://marin-us-east-08a/marin/grug/hinted-lce25-{size}-ctx16k/2026.12.01",
    "ctx65k": "s3://marin-us-east-08a/marin/grug/hinted-lce25-{size}-ctx65k/2026.12.01",
    "ctx262k": "s3://marin-us-east-02a/marin/grug/hinted-lce25-{size}-ctx262k/2026.12.11",
}
MIX25_SEED = 0


def copy_final_checkpoint(source_run: str, step: int, output_path: str) -> None:
    """Copy the final checkpoint of the run at ``source_run`` to the same place under ``output_path``."""
    # A sync leaves the same tree on a retry; a copy would nest it inside the directory the first try made.
    plan = sync_plan(
        final_checkpoint_path(source_run, step),
        final_checkpoint_path(output_path, step),
        delete=False,
        checksum=False,
    )
    execute_sync(plan)


def _final_steps(size: str) -> list[int]:
    """The final step of each context stage of ``size``, in ``CONTEXT_STAGES`` order."""
    pretrain_steps = ladder_schedule(_h100_ladder_rung(size)).steps
    return [pretrain_steps, *(lce_continuation(pretrain_steps, phase).stop_step for phase in LCE_PHASES)]


def _mix25_stages(size: str) -> list[ArtifactStep[HeroThroughputResult]]:
    """``size``'s context stages as copies of the Mix25 runs' final checkpoints."""
    stages = []
    for stage, step in zip(CONTEXT_STAGES, _final_steps(size), strict=True):
        name = f"grug/mochiko-{size}-{stage}"
        version = resolve_version(name, None)
        stages.append(
            apply(
                user_namespaced_name(name, version),
                remote(copy_final_checkpoint, resources=ResourceConfig(cpu=4, ram="16g", disk="8g")),
                version=version,
                artifact_type=HeroThroughputResult,
                source_run=_MIX25_RUN_ROOTS[stage].format(size=size),
                step=step,
                output_path=OUT,
            )
        )
    return stages


def _trained_stages(size: str, seed: int) -> list[ArtifactStep[HeroThroughputResult]]:
    """``size``'s context stages trained from scratch with ``seed``."""
    layouts = MOCHIKO_LAYOUTS[size]
    tag = f"mochiko-{size}-seed{seed}"
    stage = build_h100_ladder_run(
        run_id=f"{tag}-{CONTEXT_STAGES[0]}",
        size=size,
        seed=seed,
        mixture_switch_fraction=MOCHIKO_MIXTURE_SWITCH_FRACTION,
        nodes=layouts.pretrain.nodes,
        context_axis_size=layouts.pretrain.context_axis_size,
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
        )
        stages.append(stage)
    return stages


def mochiko_stages(
    size: str, *, seed: int = MIX25_SEED, stop_after: str = STAGES[-1]
) -> list[ArtifactStep[HeroThroughputResult]]:
    """One Mochiko rung's stages through ``stop_after``, in ``STAGES`` order."""
    stages = _mix25_stages(size) if seed == MIX25_SEED else _trained_stages(size, seed)
    if stop_after in CONTEXT_STAGES:
        return stages[: CONTEXT_STAGES.index(stop_after) + 1]
    layout = MOCHIKO_LAYOUTS[size].sft
    tag = f"mochiko-{size}" if seed == MIX25_SEED else f"mochiko-{size}-seed{seed}"
    sft = build_h100_ladder_sft_run(
        run_id=f"{tag}-sft",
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
@click.option(
    "--seed",
    type=int,
    default=MIX25_SEED,
    show_default=True,
    help="Trainer seed for pretraining and LCE. Seed 0 copies the Mix25 runs; other seeds train every stage.",
)
@click.option(
    "--stop-after", type=click.Choice(STAGES), default=STAGES[-1], show_default=True, help="Last stage to build."
)
@build_options
def main(sizes: tuple[str, ...], seed: int, stop_after: str) -> list[ArtifactStep[HeroThroughputResult]]:
    return [stage for size in sizes for stage in mochiko_stages(size, seed=seed, stop_after=stop_after)]


if __name__ == "__main__":
    main()
