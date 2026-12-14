# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a canonical base-only release from the December 11 tasks.parquet."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq
import tomlkit
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation.datasets.swe_rebench_v2.checkout import repaired_bash_setup
from experiments.post_training.task_curation.datasets.swe_rebench_v2.grader_warmup import (
    native_grader_test,
    warmed_bash_setup,
)

# open-athena/swe-rebench-v2-1-repaired-release-20261211-v1 @ 2e60e03b38381e916f7a57c05b25e4ce5d98de9c
SOURCE_SHA256 = "cd7c5bfbf64cf3ad692c33dab0e1c70943c4a5c2d7c6ab80948583d70b3fa30c"


def repaired_row(row: dict) -> dict:
    """Rewrite the solver and archived Harbor setup together, preserving the native harness contract.

    The rewritten setup fetches only the base checkout and fills the grader's dependency caches online.
    """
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
    repaired = warmed_bash_setup(repaired_bash_setup(command), native_grader_test(task))
    setup["command"] = repaired
    source["content_base64"] = base64.b64encode(config.as_string().encode()).decode()
    task["environment_requirements"]["setup_commands"] = [repaired]
    encoded = json.dumps(task, ensure_ascii=False)
    TaskSpec.model_validate_json(encoded)
    return {**row, "task_spec": encoded, "task_sha256": hashlib.sha256(encoded.encode()).hexdigest()}


def repair_release(source: Path, destination: Path, *, batch_size: int = 100) -> None:
    """Write the complete repaired Parquet file and refuse to overwrite an existing release."""
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Input differs from the pinned 2026-12-11 SWE-rebench tasks.parquet")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing release file: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    parquet_file = pq.ParquetFile(source)
    schema = parquet_file.schema_arrow
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
        with pq.ParquetWriter(tmp_path, schema) as writer:
            for batch in parquet_file.iter_batches(batch_size=batch_size):
                repaired = [repaired_row(row) for row in batch.to_pylist()]
                writer.write_table(pa.Table.from_pylist(repaired, schema=schema))
        os.link(tmp_path, destination)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to the pinned 2026-12-11 tasks.parquet")
    parser.add_argument("destination", type=Path, help="Output path for the repaired tasks.parquet")
    args = parser.parse_args()
    repair_release(args.source, args.destination)


if __name__ == "__main__":
    main()
