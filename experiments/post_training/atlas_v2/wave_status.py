# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize a finished Atlas wave: per-source status and valid receipts from its S3 DB."""

import json
from collections.abc import Sequence

import click
import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import PER_SOURCE_STAGES


def _label(receipt: object) -> str:
    output = receipt.output_ref
    return str(output.get("disposition") or output.get("verdict") or "-")


def _download(uri: str, dest: str) -> None:
    fs, path = fsspec.core.url_to_fs(uri)
    with fs.open(path, "rb") as src, open(dest, "wb") as dst:
        dst.write(src.read())


@click.command()
@click.option("--results-prefix", required=True, help="s3:// prefix holding <batch>/atlas_v2.db objects.")
@click.option("--batch", "batches", multiple=True, required=True)
@click.option("--manifest-uri", required=True, help="s3:// or local wave manifest naming each batch's sources.")
def main(results_prefix: str, batches: Sequence[str], manifest_uri: str) -> None:
    """Print each wave batch's per-source receipt state."""
    configure_coreweave_s3()
    manifest_path = "/tmp/wave_manifest.json"
    if manifest_uri.startswith("s3://"):
        _download(manifest_uri, manifest_path)
    else:
        with open(manifest_uri, "rb") as src, open(manifest_path, "wb") as dst:
            dst.write(src.read())
    with open(manifest_path) as manifest:
        jobs = json.load(manifest)["batches"]["jobs"]
    for batch in batches:
        local = f"/tmp/{batch}_status.db"
        _download(f"{results_prefix.rstrip('/')}/{batch}/atlas_v2.db", local)
        db = LocalAtlasDb(local)
        for row in (db.get_registry_row(sid) for sid in jobs[batch]):
            if row is None:
                continue
            receipts = db.get_valid_receipts(row.source_id)
            ordered = [f"{stage.value}:{_label(receipts[stage])}" for stage in PER_SOURCE_STAGES if stage in receipts]
            print(f"{batch}\t{row.source_id}\t{row.status.value}\t{','.join(ordered)}")


if __name__ == "__main__":
    main()
