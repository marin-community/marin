# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project original Stack v3 repositories to reusable identities and file rows."""

import argparse
import gzip
import json
import logging
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
    upload_content,
)
from experiments.datakit.scripts.hero_row_locations.stack_v3.scan import (
    CONFIG_LIMIT,
    HERO_ID,
    PAYLOAD_COLUMNS,
    RedactSignedUrls,
    open_parquet,
)
from experiments.datakit.store.provider_reconstruction import (
    ProviderTransform,
    ReconstructionRecipe,
    provider_normalizer,
)
from experiments.datakit.store.stack_v3_recovery import REPLAY_BATCH_SIZE, ParquetPin, Snapshot

PROJECTION_BATCH_SIZE = 8192
MAX_PROJECTION_BYTES = 32 * MIB
MAX_RECEIPT_BYTES = 16 * 1024
WAVE_SCHEMA = "hero-stack-v3-projection-wave-v1"
FILE_SCHEMA = "hero-stack-v3-projection-file-v1"
SEAL_SCHEMA = "hero-stack-v3-projection-seal-v1"
PRIVATE = "s3://marin-us-east-02a/marin/user/"
SCHEMA = pa.schema(
    [
        pa.field("id", pa.binary(16)),
        pa.field("repo_id", pa.int64(), nullable=False),
        pa.field("commit_id", pa.string()),
        pa.field("file_row", pa.int64(), nullable=False),
    ]
)


def project_file(
    snapshot: Snapshot,
    file_index: int,
    normalize: Callable[[list[dict]], Iterator[dict]],
    destination: Path,
) -> int:
    """Write one row per original repository in physical order and return its row count."""
    if not 0 <= file_index < len(snapshot.files):
        raise ValueError(f"Stack v3 file index outside the pinned inventory: {file_index}")
    pin: ParquetPin = snapshot.files[file_index]
    with (
        open_parquet(snapshot, pin) as parquet,
        NamedTemporaryFile(dir=destination.parent) as stream,
    ):
        if not set(PAYLOAD_COLUMNS) <= set(parquet.schema_arrow.names):
            raise ValueError(f"Provider file lacks Stack v3 replay columns: {pin.path}")
        offset = 0
        rows = []
        with pq.ParquetWriter(stream, SCHEMA, compression="zstd") as writer:
            for batch in parquet.iter_batches(columns=PAYLOAD_COLUMNS, batch_size=REPLAY_BATCH_SIZE, use_threads=False):
                for row in batch.to_pylist():
                    document = next(normalize([row]), None)
                    identity = None if document is None else document["id"]
                    if identity is not None and not HERO_ID.fullmatch(identity):
                        raise ValueError(f"Invalid canonical ID for {pin.path} row {offset}")
                    rows.append(
                        {
                            "id": None if identity is None else bytes.fromhex(identity),
                            "repo_id": row["repo_id"],
                            "commit_id": row["commit_id"],
                            "file_row": offset,
                        }
                    )
                    offset += 1
                if len(rows) >= PROJECTION_BATCH_SIZE:
                    writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                    rows.clear()
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
        if offset != parquet.metadata.num_rows:
            raise ValueError(f"Provider scan differs from the Parquet footer: {pin.path}")
        stream.flush()
        destination.hardlink_to(stream.name)
    return offset


def check_projection(receipt: dict, expected: dict, root: str) -> dict:
    """Reopen the metadata-only artifact at its exact content digest."""
    require(all(receipt[key] == value for key, value in expected.items()), "Stack v3 projection binding differs")
    ref = receipt["projection"]
    require(
        receipt["rows"] > 0
        and 0 < ref["size"] <= MAX_PROJECTION_BYTES
        and ref["path"] == f"{root}/sha256={ref['sha256']}/rows.parquet",
        "Malformed Stack v3 projection reference",
    )
    raw = read_bytes(ref["path"], ref["size"])
    require(len(raw) == ref["size"] and sha256(raw) == ref["sha256"], "Stack v3 projection content changed")
    with pq.ParquetFile(pa.BufferReader(raw)) as parquet:
        require(
            parquet.schema_arrow.equals(SCHEMA) and parquet.metadata.num_rows == receipt["rows"],
            "Stack v3 projection footer differs from the receipt",
        )
    return receipt


def process_file(snapshot: Snapshot, index: int, normalize, root: str, binding: dict, *, scan: bool) -> dict:
    """Verify a completed file or project it once from the pinned original."""
    file_root = f"{root}/file={index:05d}"
    marker = f"{file_root}/_complete.json"
    expected = {"schema": FILE_SCHEMA, "binding": binding, "file_index": index, "pin": asdict(snapshot.files[index])}
    fs, key = filesystem_for(marker)
    if fs.exists(key) or not scan:
        raw = read_bytes(marker, MAX_RECEIPT_BYTES)
        return check_projection(json.loads(raw), expected, file_root)
    with TemporaryDirectory(prefix="stack-v3-projection-") as work:
        output = Path(work) / "rows.parquet"
        count = project_file(snapshot, index, normalize, output)
        require(count > 0, "Stack v3 provider file has no physical rows")
        ref = upload_content(output, file_root, output.name, MAX_PROJECTION_BYTES)
    receipt = {**expected, "projection": ref, "rows": count}
    publish_marker(marker, receipt)
    return receipt


def main() -> None:
    """Run a pinned file wave or seal its verified coverage for downstream joins."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scan", "seal"))
    parser.add_argument("--wave", required=True)
    parser.add_argument("--wave-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    require(args.output_root.startswith(PRIVATE), "Stack v3 outputs require private east-region storage")
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("huggingface_hub.utils._http").addFilter(RedactSignedUrls())
    wave = pinned_json(args.wave, args.wave_sha256, CONFIG_LIMIT)
    config_pin = wave["config"]
    config = pinned_json(config_pin["uri"], config_pin["sha256"], CONFIG_LIMIT)
    snapshot = Snapshot(config["revision"], tuple(ParquetPin(**file) for file in config["files"]))
    indexes = wave["indexes"]
    tasks = wave["tasks"]
    require(
        wave["schema"] == WAVE_SCHEMA
        and indexes == sorted(set(indexes))
        and 0 < tasks <= len(indexes)
        and indexes[0] >= 0
        and indexes[-1] < len(snapshot.files)
        and sum(snapshot.files[index].size for index in indexes) == wave["original_bytes"],
        "Stack v3 wave differs from its exact file and byte envelope",
    )
    recipe = config["recipe"]
    require(recipe["transform"] == ProviderTransform.STACK_V3, "Expected the pinned Stack v3 transform")
    normalize = provider_normalizer(
        ReconstructionRecipe(
            **dict(recipe, transform=ProviderTransform.STACK_V3, drop_fields=tuple(recipe["drop_fields"]))
        )
    )
    binding = {
        "config": config_pin,
        "snapshot_sha256": config["snapshot_sha256"],
        "worker_sha256": sha256(Path(__file__).read_bytes()),
    }
    root = f"{args.output_root.rstrip('/')}/binding={sha256(stable_json(binding))}"
    if args.stage == "scan":
        job = get_job_info()
        require(job is not None and job.num_tasks == tasks, "Iris replicas differ from the pinned Stack v3 wave")
        assert job is not None
        for index in indexes[job.task_index :: tasks]:
            receipt = process_file(snapshot, index, normalize, root, binding, scan=True)
            logging.info("Verified Stack v3 projection for file %s with %d physical rows", index, receipt["rows"])
        return
    with ThreadPoolExecutor(max_workers=12) as pool:
        receipts = list(
            pool.map(lambda index: process_file(snapshot, index, normalize, root, binding, scan=False), indexes)
        )
    wave_root = f"{root}/wave={args.wave_sha256}"
    files = [{"index": file["file_index"], "rows": file["rows"], "projection": file["projection"]} for file in receipts]
    with TemporaryDirectory(prefix="stack-v3-projection-seal-") as work:
        manifest = Path(work) / "files.json.gz"
        manifest.write_bytes(gzip.compress(stable_json(files), mtime=0))
        file_manifest = upload_content(manifest, wave_root, manifest.name, CONFIG_LIMIT)
    seal = {
        "schema": SEAL_SCHEMA,
        "binding": binding,
        "wave_sha256": args.wave_sha256,
        "complete_source_projection": len(indexes) == len(snapshot.files),
        "original_bytes": wave["original_bytes"],
        "files": len(files),
        "physical_rows": sum(file["rows"] for file in files),
        "file_manifest": file_manifest,
    }
    uri = f"{wave_root}/_complete.json"
    publish_marker(uri, seal)
    print(json.dumps({"uri": uri, "sha256": sha256(stable_json(seal))}))


if __name__ == "__main__":
    main()
