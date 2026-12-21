# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the production Mochi SFT recipe at eleven, three, or one rack, and on published SFT mixes."""

import math
from dataclasses import replace
from pathlib import Path

import click
from fray.types import ANY_REGION, ResourceConfig
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, lower
from marin.execution.step_runner import StepRunner
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep import launch_hero_sft
from experiments.grug.moe_hero_ep.expert_placement import ExpertPlacement
from experiments.grug.moe_hero_ep.hero_recipe import hero_rack_batch_size
from experiments.grug.moe_hero_ep.heuristic import MoeHeuristic
from experiments.grug.moe_hero_ep.sft_recipe import MochiSFT
from experiments.grug.moe_hero_ep.train import RouterBiasMode
from experiments.post_training.mochi_assets import (
    MOCHI_STEP_400407_NATIVE_CHECKPOINT,
    MOCHI_TOKENIZER_REVISION,
    MOCHI_TOKENIZER_URI,
)
from experiments.post_training.sft_mixes import SFT_MIX_TOKENIZER, V10_1, V10_1_SEQUENCES
from experiments.sft.launcher import PreparedData, SFTPreset
from experiments.sft_new_mix.mochi_sft2_manifest import DEFAULT_OUTPUT_ROOT as MOCHI_SFT2_MANIFEST_ROOT
from experiments.sft_new_mix.mochi_sft2_manifest import ReplayVariant

# The v2 run's transport: the most capacity that fit in HBM, without shadowing.
V2_CAPACITY_FACTOR = 1.625

# 1% of Mochi's peak pretraining Muon rate. The Adam rate keeps pretraining's Muon-to-Adam ratio.
MOCHI_SFT_MUON_LR = 3.2905e-5

# Whole mixture blocks put the 10% replay at 11.06% over 6188 updates.
MOCHI_SFT = MochiSFT(
    run_id="mochi-sft",
    initialize_from=(
        "s3://marin-us-east-02a/marin/grug/hero-lce-log65536sq-step390k/2026.08.19.2/checkpoints/step-393491"
    ),
    muon_lr=MOCHI_SFT_MUON_LR,
    adam_lr=MOCHI_SFT_MUON_LR / MoeHeuristic().muonh_ratio,
    max_grad_norm=1.0,
    replay_fraction=0.10,
    dp_racks=11,
    router_bias_mode=RouterBiasMode.FROZEN,
    capacity_factor=V2_CAPACITY_FACTOR,
    shadow_experts=None,
    eval_every=500,
    checkpoints="periodic",
    expert_placement=ExpertPlacement.from_json(
        Path(launch_hero_sft.__file__).with_name("hero_sft_expert_placement_step393491.json").read_text()
    ),
    version="2026.12.08",
    # Not trained yet, so the export records the submitting commit. Pin it to that commit once the run trains.
    source_revision=None,
    export_resources=ResourceConfig.with_cpu(cpu=64, ram="256g", disk="512g", regions=(ANY_REGION,)),
    # The pinned Hub tokenizer, config, and chat template match the training copy at S3 version 2026.09.18 by SHA-256.
    tokenizer_uri=MOCHI_TOKENIZER_URI,
    tokenizer_revision=MOCHI_TOKENIZER_REVISION,
)


def _preset(recipe: MochiSFT) -> SFTPreset[MochiSFT]:
    resources = launch_hero_sft.sft_resources(recipe.dp_racks)
    # The coordinator selects the Iris cluster where its child jobs run.
    return SFTPreset(
        f"mixture-262k-{resources.replicas}node",
        recipe,
        replace(resources, regions=(ANY_REGION,)),
    )


def _short_preset(racks: int) -> SFTPreset[MochiSFT]:
    return _preset(
        replace(
            MOCHI_SFT,
            run_id=f"mochi-sft-{racks}-rack",
            dp_racks=racks,
            capacity_factor=launch_hero_sft.SFT_CAPACITY_FACTOR,
            shadow_experts=launch_hero_sft.SFT_SHADOW_EXPERTS,
            stop_after_steps=3,
            checkpoints="none",
        )
    )


MIXTURE_262K_176NODE = _preset(MOCHI_SFT)
MIXTURE_262K_16NODE = _short_preset(1)
MIXTURE_262K_48NODE = _short_preset(3)


def _updates_for(recipe: MochiSFT, sequences: int) -> int:
    """Updates that read at least ``sequences`` at the recipe's rack count."""
    seq_len = launch_hero_sft.sft_model_config(recipe.capacity_factor, recipe.shadow_experts).max_seq_len
    return math.ceil(sequences / (hero_rack_batch_size(seq_len) * recipe.dp_racks))


# The same sequences as Snowball's V10.1 preset: 524 updates at eleven racks. Like the production
# run, it keeps periodic checkpoints under a shared name; the export records the submission's commit.
V10_1_262K_176NODE = replace(
    _preset(
        replace(
            MOCHI_SFT,
            run_id="mochi-sft-v10-1",
            prepared_data=V10_1,
            updates=_updates_for(MOCHI_SFT, V10_1_SEQUENCES),
            replay_fraction=0.0,
            source_revision=None,
            version="2026.12.01",
        )
    ),
    name="v10-1-262k-176node",
)
# Continued SFT of Mochi step-400407 on the SFT2 mix (80% Phase3+Phase1+Lean+Repair, 10% 10/05,
# 10% swappable replay) at 2 GB200 racks (128 GB200s, batch 32, 8.39M tok/step).
# 5,240 updates = 44.0B positions (~6.4 passes on the 5.5B new-SFT pool), with a permanent
# checkpoint at update 2,455 (3 passes). Peak LR scales by 1/sqrt(5.5) for the 5.5x smaller batch
# (32 vs 176) with a 2% linear warmup from step-400407's 0.1x final LR before the 10% linear decay.
MOCHI_SFT2_VERSION = "2026.12.19"
MOCHI_SFT2_DEFAULT_UPDATES = 5240
MOCHI_SFT2_MIDPOINT_CHECKPOINT_UPDATE = 2455
MOCHI_SFT2_RICARDO_VERSION = "2026.12.21"
MOCHI_SFT2_RICARDO_UPDATES = 3240
MOCHI_SFT2_RICARDO_MIDPOINT_UPDATE = 1620
MOCHI_SFT2_FINAL_UPDATES = 4324
MOCHI_SFT2_FINAL_MIDPOINT_UPDATE = 2162
MOCHI_SFT2_MUON_LR = MOCHI_SFT_MUON_LR / math.sqrt(11 / 2)
MOCHI_SFT2_WARMUP_FRACTION = 0.02


def mochi_sft2_data(replay: ReplayVariant, *, version: str = MOCHI_SFT2_VERSION) -> PreparedData:
    """Published Mochi SFT2 manifest for the selected mix/replay variant."""
    step = ArtifactStep.adopt(
        f"documents/mochi-sft2/manifest-{replay.value}",
        version,
        f"{MOCHI_SFT2_MANIFEST_ROOT}/{replay.value}",
        kind=Artifact,
        read_only=True,
    )
    return PreparedData(step, "data.json", SFT_MIX_TOKENIZER)


def mochi_sft2_preset(
    replay: ReplayVariant,
    *,
    updates: int = MOCHI_SFT2_DEFAULT_UPDATES,
    midpoint_checkpoint_update: int = MOCHI_SFT2_MIDPOINT_CHECKPOINT_UPDATE,
    version: str = MOCHI_SFT2_VERSION,
) -> SFTPreset[MochiSFT]:
    """Build the 128-GB200 (2-rack) Mochi SFT2 preset for the selected mix/replay variant."""
    recipe = replace(
        MOCHI_SFT,
        run_id=f"mochi-sft2-{replay.value}",
        initialize_from=MOCHI_STEP_400407_NATIVE_CHECKPOINT,
        muon_lr=MOCHI_SFT2_MUON_LR,
        adam_lr=MOCHI_SFT2_MUON_LR / MoeHeuristic().muonh_ratio,
        dp_racks=2,
        prepared_data=mochi_sft2_data(replay, version=version),
        updates=updates,
        replay_fraction=0.0,
        reseed_special_tokens=False,
        warmup_fraction=MOCHI_SFT2_WARMUP_FRACTION,
        warmup_start_lr_ratio=launch_hero_sft.SFT_MIN_LR_RATIO,
        permanent_checkpoint_updates=(midpoint_checkpoint_update,),
        source_revision=None,
        version=version,
    )
    return replace(_preset(recipe), name=f"mochi-sft2-{replay.value}-262k-32node")


MOCHI_SFT2_V10_2_262K_32NODE = mochi_sft2_preset(ReplayVariant.V10_2)
MOCHI_SFT2_CLEAN_BOOKS_262K_32NODE = mochi_sft2_preset(ReplayVariant.CLEAN_BOOKS)
MOCHI_SFT2_RICARDO_CLEAN_BOOKS_262K_32NODE = mochi_sft2_preset(
    ReplayVariant.RICARDO_CLEAN_BOOKS,
    updates=MOCHI_SFT2_RICARDO_UPDATES,
    midpoint_checkpoint_update=MOCHI_SFT2_RICARDO_MIDPOINT_UPDATE,
    version=MOCHI_SFT2_RICARDO_VERSION,
)
MOCHI_SFT2_RICARDO_LEAN_REPAIR_BOOKS_262K_32NODE = mochi_sft2_preset(
    ReplayVariant.RICARDO_LEAN_REPAIR_BOOKS,
    updates=MOCHI_SFT2_FINAL_UPDATES,
    midpoint_checkpoint_update=MOCHI_SFT2_FINAL_MIDPOINT_UPDATE,
    version=MOCHI_SFT2_RICARDO_VERSION,
)

MOCHI_SFT_PRESETS = (
    MIXTURE_262K_176NODE,
    MIXTURE_262K_16NODE,
    MIXTURE_262K_48NODE,
    V10_1_262K_176NODE,
    MOCHI_SFT2_V10_2_262K_32NODE,
    MOCHI_SFT2_CLEAN_BOOKS_262K_32NODE,
    MOCHI_SFT2_RICARDO_CLEAN_BOOKS_262K_32NODE,
    MOCHI_SFT2_RICARDO_LEAN_REPAIR_BOOKS_262K_32NODE,
)
_BY_NAME = {preset.name: preset for preset in MOCHI_SFT_PRESETS}


@click.command()
@click.option("--preset", type=click.Choice(tuple(_BY_NAME)), required=True)
@click.option("--steps", type=click.IntRange(min=1), help="Stop after this many SFT updates.")
@click.option("--export", is_flag=True, help="Save the final native checkpoint and export it to Hugging Face format.")
@click.option("--prefix", help="Output storage URI or absolute directory. Bounded runs default to three-day storage.")
@click.option("--run", is_flag=True, help="Launch the selected workflow.")
def main(preset: str, steps: int | None, export: bool, prefix: str | None, run: bool) -> None:
    configure_coreweave_s3()
    chosen = _BY_NAME[preset]
    try:
        if export:
            terminal = chosen.recipe.trained(chosen.resources, steps=steps, prefix=prefix).step
        else:
            terminal = chosen.recipe.train_artifact(chosen.resources, steps=steps, prefix=prefix)
    except ValueError as error:
        raise click.UsageError(str(error)) from error
    StepRunner().run([lower(terminal)], dry_run=not run)


if __name__ == "__main__":
    main()
