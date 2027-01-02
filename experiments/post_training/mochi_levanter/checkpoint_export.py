# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert committed Mochi learner weights into a portable HF export."""

import hashlib
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import click
from levanter.checkpoint import load_checkpoint_metadata
from levanter.compat.hf_export import write_export_json
from levanter.compat.hf_generation_config import GENERATION_CONFIG_FILENAME
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.log_setup import configure_logging

from experiments.grug.moe_hero_ep.ops import upload_hf
from experiments.grug.moe_hero_ep.ops.export_cpu import CpuExportConfig, export
from experiments.grug.moe_hero_ep.ops.export_metadata import INDEX_FILENAME, MANIFEST_FILENAME
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.post_training.mochi_levanter.initialization import MOCHI_MODEL
from experiments.post_training.mochi_levanter.recovery import learner_model_identity
from vendor.skyrl.marinskyrl.checkpoint_paths import (
    MOCHI_LEARNER_EXPORT_HOST_BUDGET_BYTES,
    MOCHI_LEARNER_READ_HOST_BUDGET_BYTES,
)
from vendor.skyrl.marinskyrl.hf_model import (
    TOKENIZER_CONFIG_NAME,
    TOKENIZER_JSON_NAME,
    normalize_fast_tokenizer_metadata_bytes,
)
from vendor.skyrl.marinskyrl.model_files import MODEL_MANIFEST_FILENAME
from vendor.skyrl.marinskyrl.model_manifest import ModelManifestFile, build_model_manifest


def export_checkpoint(
    checkpoint: str, destination: str, *, step: int, source_revision: str, tokenizer_uri: str, tokenizer_revision: str
) -> None:
    metadata = load_checkpoint_metadata(checkpoint)
    identity = learner_model_identity(MOCHI_MODEL)
    if metadata["step"] != step or any(metadata["learner"].get(key) != value for key, value in identity.items()):
        raise ValueError(f"Checkpoint does not contain the requested Mochi model at step {step}: {checkpoint}")
    root = StoragePath(destination)
    with TemporaryDirectory() as directory:
        tokenizer = Path(directory)
        generation_config = upload_hf.write_tokenizer_metadata(
            tokenizer, repo_id=tokenizer_uri, revision=tokenizer_revision
        )
        config = CpuExportConfig(
            checkpoint=checkpoint,
            metadata_digest=digest(metadata),
            model=MOCHI_MODEL,
            destination=destination,
            source_revision=source_revision,
            generation_config=generation_config,
            read_host_budget_bytes=MOCHI_LEARNER_READ_HOST_BUDGET_BYTES,
            export_host_budget_bytes=MOCHI_LEARNER_EXPORT_HOST_BUDGET_BYTES,
            stored_router_bias=True,
        )
        export(config, accept_completed=True)
        tokenizer_files = []
        for path in sorted(tokenizer.rglob("*")):
            relative = path.relative_to(tokenizer)
            if path.is_file() and ".cache" not in relative.parts:
                (root / relative.as_posix()).upload_from(str(path))
                tokenizer_files.append(relative.as_posix())
    shards = json.loads((root / MANIFEST_FILENAME).read_text())["shards"]
    entries = [ModelManifestFile(path=s["filename"], size=s["bytes"], sha256=s["sha256"]) for s in shards]
    for name in ("config.json", INDEX_FILENAME, GENERATION_CONFIG_FILENAME, *tokenizer_files):
        path = root / name
        data = path.read_bytes()
        if name == TOKENIZER_CONFIG_NAME:
            normalized = normalize_fast_tokenizer_metadata_bytes(
                data, has_tokenizer_json=TOKENIZER_JSON_NAME in tokenizer_files, source=str(path)
            )
            if normalized != data:
                path.write_bytes(normalized)
                data = normalized
        entries.append(ModelManifestFile(path=name, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
    manifest = build_model_manifest(tuple(entries), None, None)
    write_export_json(root / MODEL_MANIFEST_FILENAME, manifest.model_dump(mode="json"))


@click.command()
@click.option("--checkpoint", required=True)
@click.option("--destination", required=True)
@click.option("--step", type=click.IntRange(min=1), required=True)
@click.option("--source-revision", required=True)
@click.option("--tokenizer-uri", required=True)
@click.option("--tokenizer-revision", required=True)
def main(**options) -> None:
    configure_coreweave_s3()
    configure_logging(logging.INFO)
    export_checkpoint(**options)


if __name__ == "__main__":
    main()
