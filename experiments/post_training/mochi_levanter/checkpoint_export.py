# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert committed Mochi learner weights into a portable HF export."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import click
import draccus
from levanter.checkpoint import load_checkpoint_metadata
from levanter.compat.hf_export import write_export_json
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.grug.moe_hero_ep.ops.export_cpu import CpuExportConfig, export
from experiments.grug.moe_hero_ep.ops.export_metadata import INDEX_FILENAME, MANIFEST_FILENAME
from experiments.grug.moe_hero_ep.ops.upload_hf import write_tokenizer_metadata
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.post_training.mochi_levanter.initialization import MOCHI_MODEL
from experiments.post_training.mochi_levanter.recovery import LEARNER_CHECKPOINT_FORMAT
from vendor.skyrl.marinskyrl.model_files import MODEL_MANIFEST_FILENAME
from vendor.skyrl.marinskyrl.model_manifest import ModelManifestFile, build_model_manifest


def export_checkpoint(
    checkpoint: str,
    destination: str,
    *,
    step: int,
    revision: str,
    tokenizer_uri: str,
    tokenizer_revision: str,
    model: GrugModelConfig = MOCHI_MODEL,
) -> None:
    """Check the learner identity, export its tensors, and publish the model manifest last."""
    configure_coreweave_s3()
    metadata = load_checkpoint_metadata(checkpoint)
    learner = metadata["learner"]
    if (
        metadata["step"] != step
        or learner["format"] != LEARNER_CHECKPOINT_FORMAT
        or learner["model"] != digest(draccus.encode(model))
    ):
        raise ValueError(f"Checkpoint does not contain the requested Mochi model at step {step}: {checkpoint}")
    export(
        CpuExportConfig(checkpoint, digest(metadata), model, destination, revision),
        accept_completed=True,
        use_stored_router_bias=True,
    )
    root = StoragePath(destination)
    shards = json.loads((root / MANIFEST_FILENAME).read_text())["shards"]
    files = [ModelManifestFile(path=shard["filename"], size=shard["bytes"], sha256=shard["sha256"]) for shard in shards]
    with TemporaryDirectory() as temporary:
        tokenizer = Path(temporary)
        write_tokenizer_metadata(tokenizer, repo_id=tokenizer_uri, revision=tokenizer_revision)
        for file in sorted(tokenizer.rglob("*")):
            name = file.relative_to(tokenizer)
            if file.is_file() and ".cache" not in name.parts:
                data = file.read_bytes()
                target = root / name.as_posix()
                target.write_bytes(data)
                files.append(
                    ModelManifestFile(path=name.as_posix(), size=len(data), sha256=hashlib.sha256(data).hexdigest())
                )
    for name in ("config.json", INDEX_FILENAME):
        data = (root / name).read_bytes()
        files.append(ModelManifestFile(path=name, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
    manifest = build_model_manifest(tuple(files), None, None)
    write_export_json(root / MODEL_MANIFEST_FILENAME, manifest.model_dump(mode="json"))


@click.command()
@click.option("--checkpoint", required=True)
@click.option("--destination", required=True)
@click.option("--step", type=click.IntRange(min=1), required=True)
@click.option("--revision", required=True)
@click.option("--tokenizer-uri", required=True)
@click.option("--tokenizer-revision", required=True)
def main(
    checkpoint: str, destination: str, step: int, revision: str, tokenizer_uri: str, tokenizer_revision: str
) -> None:
    export_checkpoint(
        checkpoint,
        destination,
        step=step,
        revision=revision,
        tokenizer_uri=tokenizer_uri,
        tokenizer_revision=tokenizer_revision,
    )


if __name__ == "__main__":
    main()
