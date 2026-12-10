# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a canonical base-only release from the December 7 tasks.parquet."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import tomlkit
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation.datasets.swe_rebench_v2.checkout import repaired_bash_setup

# open-athena/swe-rebench-v2-1-repaired-release-20261207-v1 @ fef5764d3fc03bc96d46aca4d08f819748f0c5dd
SOURCE_SHA256 = "90bdc624aa48bb3a3b1d7a729c2452993559defaf697f317803cdf1f9cd4f898"


def repaired_row(row: dict) -> dict:
    """Rewrite the solver and archived Harbor setup together, preserving the native harness contract."""
    encoded = row["task_spec"]
    if hashlib.sha256(encoded.encode()).hexdigest() != row["task_sha256"]:
        raise ValueError(f"Task checksum mismatch at {row['path']}")
    task = json.loads(encoded)
    (command,) = task["environment_requirements"]["setup_commands"]
    (manifest,) = (r for r in task["resources"]["verifier"] if r["path"] == "task.toml")
    source = manifest["source"]
    config = tomlkit.parse(base64.b64decode(source["content_base64"], validate=True).decode())
    setup = config["environment"]["setup"]
    if setup["command"] != command:
        raise ValueError(f"Archived setup differs from the solver command at {row['path']}")
    repaired = repaired_bash_setup(command)
    setup["command"] = repaired
    source["content_base64"] = base64.b64encode(config.as_string().encode()).decode()
    task["environment_requirements"]["setup_commands"] = [repaired]
    encoded = json.dumps(task, ensure_ascii=False, separators=(",", ":"))
    TaskSpec.model_validate_json(encoded)
    return {**row, "task_spec": encoded, "task_sha256": hashlib.sha256(encoded.encode()).hexdigest()}


def repair_release(source: Path, destination: Path) -> None:
    """Write the complete repaired Parquet file and refuse to overwrite an existing release."""
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Input differs from the pinned December 7 SWE-rebench release")
        stream.seek(0)
        parquet = pq.ParquetFile(stream)
        with TemporaryDirectory(dir=destination.parent) as folder:
            temporary = Path(folder) / "tasks.parquet"
            with pq.ParquetWriter(temporary, parquet.schema_arrow, compression="zstd") as writer:
                for batch in parquet.iter_batches(batch_size=16):
                    rows = [repaired_row(row) for row in batch.to_pylist()]
                    writer.write_batch(pa.RecordBatch.from_pylist(rows, schema=batch.schema))
            os.link(temporary, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    repair_release(args.source, args.destination)
