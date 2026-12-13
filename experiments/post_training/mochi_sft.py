# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the production Mochi SFT recipe at eleven, three, or one rack, and on published SFT mixes."""

import math
from dataclasses import replace
from pathlib import Path

import click
from fray.types import ANY_REGION, ResourceConfig
from marin.execution.lazy import lower
from marin.execution.step_runner import StepRunner
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep import launch_hero_sft
from experiments.grug.moe_hero_ep.expert_placement import ExpertPlacement
from experiments.grug.moe_hero_ep.hero_recipe import hero_rack_batch_size
from experiments.grug.moe_hero_ep.launch_hero_sft import FinalTurnPasses
from experiments.grug.moe_hero_ep.sft_recipe import MochiSFT
from experiments.grug.moe_hero_ep.train import RouterBiasMode
from experiments.post_training.mochi_assets import MOCHI_TOKENIZER_REVISION, MOCHI_TOKENIZER_URI
from experiments.post_training.sft_mixes import V10_1, V10_1_SEQUENCES
from experiments.sft.launcher import SFTPreset

# The v2 run's transport: the most capacity that fit in HBM, without shadowing.
V2_CAPACITY_FACTOR = 1.625

# Whole mixture blocks put the 10% replay at 11.06% over 6188 updates.
MOCHI_SFT = MochiSFT(
    run_id="mochi-sft",
    initialize_from=(
        "s3://marin-us-east-02a/marin/grug/hero-lce-log65536sq-step390k/2026.08.19.2/checkpoints/step-393491"
    ),
    muon_lr=3.2905e-5,
    adam_lr=3.2905e-5,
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
# The production recipe on four racks with 13% replay and a 10x MuonH rate on the routed expert banks, on the
# 10.05 stores with the #12738 data fixes. Whole mixture blocks put the replay at 13.47% over 15,000 updates.
MIXTURE_1208_262K_64NODE = replace(
    _preset(
        replace(
            MOCHI_SFT,
            run_id="mochi-sft-1208-4-rack",
            dp_racks=4,
            replay_fraction=0.13,
            expert_bank_lr_multiplier=10.0,
            stores_manifest=launch_hero_sft.SFT_STORES_MANIFEST_2026_12_08,
            version="2026.12.09",
        )
    ),
    name="mixture-1208-262k-64node",
)
# The first tenth of that epoch, with its own 1,500-update horizon and decay over the last 150 updates.
MIXTURE_1208_1500_262K_64NODE = replace(
    MIXTURE_1208_262K_64NODE,
    recipe=replace(MIXTURE_1208_262K_64NODE.recipe, run_id="mochi-sft-1208-4-rack-1500", updates=1500),
    name="mixture-1208-1500-262k-64node",
)
# The four-rack recipe on the 12.10 stores, with the filtered Harrier slice as replay. Fourteen 65,024-sequence blocks
# put the replay at 13.07% over 14,224 updates; 64,000-sequence blocks would give 11.68%.
MIXTURE_1210_262K_64NODE = replace(
    MIXTURE_1208_262K_64NODE,
    recipe=replace(
        MIXTURE_1208_262K_64NODE.recipe,
        run_id="mochi-sft-1210-4-rack",
        stores_manifest=launch_hero_sft.SFT_STORES_MANIFEST_2026_12_10,
        target_block_size=65_024,
        replay_store=launch_hero_sft.HARRIER_REPLAY_FILTERED,
        replay_length_stats=launch_hero_sft.HARRIER_REPLAY_FILTERED_LENGTH_STATS,
        version="2026.12.10",
    ),
    name="mixture-1210-262k-64node",
)
# Its first 1,500 updates, with their own horizon and decay over the last 150 updates.
MIXTURE_1210_1500_262K_64NODE = replace(
    MIXTURE_1210_262K_64NODE,
    recipe=replace(MIXTURE_1210_262K_64NODE.recipe, run_id="mochi-sft-1210-4-rack-1500", updates=1500),
    name="mixture-1210-1500-262k-64node",
)
# The 1,500-update 12.08 run with the filtered Harrier slice as its replay: the 199 stores and 64,000-sequence blocks of
# that run, so the replay stays at 13.47%.
MIXTURE_1212_FILTERED_REPLAY_1500_262K_64NODE = replace(
    MIXTURE_1208_1500_262K_64NODE,
    recipe=replace(
        MIXTURE_1208_1500_262K_64NODE.recipe,
        run_id="mochi-sft-1212-filtered-replay-4-rack-1500",
        replay_store=launch_hero_sft.HARRIER_REPLAY_FILTERED,
        replay_length_stats=launch_hero_sft.HARRIER_REPLAY_FILTERED_LENGTH_STATS,
        version="2026.12.12",
    ),
    name="mixture-1212-filtered-replay-1500-262k-64node",
)
# The filtered-replay run with the MRCR anti-recency caches at 9.9% of its SFT sequences. Their draws lengthen the
# epoch to 17 blocks of 62,656 sequences, which keeps replay at that run's share. The first 1,500 updates read 2.8
# passes of Pillar 1 (0.44% of SFT) and 2.0 of Pillars 2 (6.7%) and 3 (2.8%); the 199 stores give 90.1% of SFT.
MIXTURE_1213_BRIDGE_MRCR_1500_262K_64NODE = replace(
    MIXTURE_1212_FILTERED_REPLAY_1500_262K_64NODE,
    recipe=replace(
        MIXTURE_1212_FILTERED_REPLAY_1500_262K_64NODE.recipe,
        run_id="mochi-sft-1213-bridge-mrcr-4-rack-1500",
        target_block_size=62_656,
        final_turn_caches=(
            FinalTurnPasses("mrcr/pillar1-denovo", launch_hero_sft.MRCR_PILLAR1_DENOVO, passes=32, packed_sequences=130),
            FinalTurnPasses("mrcr/30k/pillar2", launch_hero_sft.MRCR_30K_PILLAR2, passes=22, packed_sequences=2776),
            FinalTurnPasses("mrcr/30k/pillar3", launch_hero_sft.MRCR_30K_PILLAR3, passes=22, packed_sequences=1178),
        ),
        version="2026.12.13",
    ),
    name="mixture-1213-bridge-mrcr-1500-262k-64node",
)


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
MOCHI_SFT_PRESETS = (
    MIXTURE_262K_176NODE,
    MIXTURE_262K_16NODE,
    MIXTURE_262K_48NODE,
    MIXTURE_1208_262K_64NODE,
    MIXTURE_1208_1500_262K_64NODE,
    MIXTURE_1210_262K_64NODE,
    MIXTURE_1210_1500_262K_64NODE,
    MIXTURE_1212_FILTERED_REPLAY_1500_262K_64NODE,
    MIXTURE_1213_BRIDGE_MRCR_1500_262K_64NODE,
    V10_1_262K_176NODE,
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
