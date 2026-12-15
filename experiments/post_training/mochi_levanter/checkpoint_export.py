# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert committed Mochi learner weights into a portable HF export."""

import logging

import click
from levanter.checkpoint import load_checkpoint_metadata
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.log_setup import configure_logging

from experiments.grug.moe_hero_ep.ops.export_cpu import CpuExportConfig, ExportRouterBias
from experiments.grug.moe_hero_ep.ops.upload_hf import export_portable_hf
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.post_training.mochi_levanter.initialization import MOCHI_MODEL
from experiments.post_training.mochi_levanter.recovery import learner_model_identity


def export_checkpoint(
    checkpoint: str, destination: str, *, step: int, revision: str, tokenizer_uri: str, tokenizer_revision: str
) -> None:
    metadata = load_checkpoint_metadata(checkpoint)
    identity = learner_model_identity(MOCHI_MODEL)
    if metadata["step"] != step or any(metadata["learner"].get(key) != value for key, value in identity.items()):
        raise ValueError(f"Checkpoint does not contain the requested Mochi model at step {step}: {checkpoint}")
    export_portable_hf(
        CpuExportConfig(
            checkpoint, digest(metadata), MOCHI_MODEL, destination, revision, router_bias=ExportRouterBias.STORED
        ),
        tokenizer_uri=tokenizer_uri,
        tokenizer_revision=tokenizer_revision,
        publish_manifest=True,
    )


@click.command()
@click.option("--checkpoint", required=True)
@click.option("--destination", required=True)
@click.option("--step", type=click.IntRange(min=1), required=True)
@click.option("--revision", required=True)
@click.option("--tokenizer-uri", required=True)
@click.option("--tokenizer-revision", required=True)
def main(**options) -> None:
    configure_coreweave_s3()
    configure_logging(logging.INFO)
    export_checkpoint(**options)


if __name__ == "__main__":
    main()
