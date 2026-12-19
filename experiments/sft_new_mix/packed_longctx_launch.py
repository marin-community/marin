# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate and launch the replay swap from the historical Packed runtime."""

from dataclasses import replace

import click
import draccus
import jax.numpy as jnp
from levanter.config import register_codecs
from marin.execution.lazy import Artifact, ArtifactStep, lower, materialized_config
from marin.execution.step_runner import StepRunner
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.provenance import Provenance

from experiments.post_training.snowball_sft import PACKED_SNOWBALL_262K_16NODE
from experiments.sft_new_mix.packed_longctx_manifest import json_text, write_diff

ARTIFACT_NAMES = {
    "longctx": "checkpoints/snowball/packed-longctx-swap-262k-16node",
    "eot": "checkpoints/snowball/packed-1005-eot-262k-16node",
}
MANIFEST_NAMES = {
    "longctx": "documents/snowball/packed-longctx-swap",
    "eot": "documents/snowball/packed-1005-eot",
}
VERSION = "2026.12.19.1"
CONTROL_COMMIT = "698d61ca13b890625de1c0c5acc7aa7025f432d7"


@click.command()
@click.option("--manifest", required=True, help="Released replacement manifest directory.")
@click.option("--arm", type=click.Choice(list(ARTIFACT_NAMES)), default="longctx")
@click.option("--run", is_flag=True, help="Submit the original Packed recipe with the replacement data.")
def main(manifest: str, arm: str, run: bool) -> None:
    """Write the full resolved config diff and check it before submitting training."""
    provenance = Provenance.capture()
    if not provenance.base_commit or not CONTROL_COMMIT.startswith(provenance.base_commit):
        raise ValueError(f"Use the historical Packed training runtime at {CONTROL_COMMIT}")
    prefix = marin_prefix()
    control_preset = PACKED_SNOWBALL_262K_16NODE
    control_step = control_preset.model().step
    prepared_data = control_preset.recipe.prepared_data
    if prepared_data is None:
        raise ValueError("The Packed preset must point to the original prepared manifest")
    replacement = ArtifactStep.adopt(
        MANIFEST_NAMES[arm],
        VERSION,
        manifest,
        kind=Artifact,
        read_only=True,
    )
    variant_preset = replace(
        control_preset,
        recipe=replace(
            control_preset.recipe,
            name=ARTIFACT_NAMES[arm],
            version=VERSION,
            prepared_data=replace(prepared_data, step=replacement),
        ),
    )
    variant_step = variant_preset.model().step
    register_codecs()
    draccus.encode.register(type(jnp.dtype("bfloat16")), lambda value, _: value.name)
    control = draccus.encode(materialized_config(control_step, prefix))
    variant = draccus.encode(materialized_config(variant_step, prefix))
    training = control["train_config"]
    if training.get("token_weighted_accumulation"):
        raise ValueError("Use the original Packed training runtime with equal-weight microbatch accumulation")
    reverted = {
        **variant,
        "output_path": control["output_path"],
        "train_config": {**variant["train_config"], "data": training["data"]},
    }
    if reverted != control:
        raise ValueError("Training settings changed outside the dataset and output identity")
    StoragePath(prefix_join(manifest, "packed-control.launch.json")).write_text(json_text(control))
    StoragePath(prefix_join(manifest, "packed-longctx.launch.json")).write_text(json_text(variant))
    write_diff(prefix_join(manifest, "launch.diff"), json_text(control), json_text(variant))
    StepRunner().run([lower(variant_step)], dry_run=not run)


if __name__ == "__main__":
    main()
