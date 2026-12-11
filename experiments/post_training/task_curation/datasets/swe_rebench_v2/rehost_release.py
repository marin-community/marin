# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the sealed SWE-rebench release whose task images come from the Hugging Face registry.

The input is the 2026-12-07 release. Each task holds the same Dockerfile twice: in its Docker build
and in its Harbor package. The build changes only the registry of that Dockerfile's base image. The
image digests do not change, so each task runs the same image. From the repository root::

    uv run python -m experiments.post_training.task_curation.datasets.swe_rebench_v2.rehost_release \\
        input/tasks.parquet output/tasks.parquet
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from taskcompendium.models import TaskSpec

SOURCE_SHA256 = "90bdc624aa48bb3a3b1d7a729c2452993559defaf697f317803cdf1f9cd4f898"
"""``tasks.parquet`` of open-athena/swe-rebench-v2-1-repaired-release-20261207-v1 at fef5764d3f."""

GHCR_BASE = "FROM ghcr.io/marin-community/rl-data-swe-rebench-v2@sha256:"
HF_BASE = "FROM cr.hf.co/open-athena/rl-data-swe-rebench-v2@sha256:"
DOCKERFILE_COPIES = 2
ROW_GROUP_ROWS = 256


def rehosted_row(row: dict[str, str]) -> dict[str, str]:
    """Point both copies of a task's Dockerfile at the same image digest on cr.hf.co."""
    document = row["task_spec"]
    if hashlib.sha256(document.encode()).hexdigest() != row["task_sha256"]:
        raise ValueError(f"Task checksum mismatch: {row['path']}")
    build = json.loads(document)["environment_requirements"]["docker_build"]
    (encoded,) = (file["source"]["content_base64"] for file in build["files"] if file["path"] == "Dockerfile")
    dockerfile = base64.b64decode(encoded).decode()
    if dockerfile.count(GHCR_BASE) != 1:
        raise ValueError(f"Expected one ghcr.io base image: {row['path']}")
    if document.count(encoded) != DOCKERFILE_COPIES:
        raise ValueError(f"Expected the Dockerfile in the Docker build and the Harbor package: {row['path']}")
    rehosted = base64.b64encode(dockerfile.replace(GHCR_BASE, HF_BASE).encode()).decode()
    document = document.replace(encoded, rehosted)
    TaskSpec.model_validate_json(document)
    return {**row, "task_spec": document, "task_sha256": hashlib.sha256(document.encode()).hexdigest()}


def rehost_release(source: Path, destination: Path) -> None:
    """Write the rehosted release; refuse a different input or an existing output."""
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Input differs from the pinned 2026-12-07 SWE-rebench release")
    parquet = pq.ParquetFile(source)
    with destination.open("xb") as sink, pq.ParquetWriter(sink, parquet.schema_arrow, compression="zstd") as writer:
        for batch in parquet.iter_batches(batch_size=ROW_GROUP_ROWS):
            rows = [rehosted_row(row) for row in batch.to_pylist()]
            writer.write_table(pa.Table.from_pylist(rows, schema=parquet.schema_arrow))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    rehost_release(args.source, args.destination)
