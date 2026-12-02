# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Atomic records and checksum-addressed bundles for preparation and result delivery."""

import json
import logging
import tarfile
from pathlib import Path
from uuid import uuid4

import zstandard
from finestore.reader import ReadView
from finestore.store import DataStore
from marin.profiling.trace_summary import sha256_for_path
from rigging.filesystem import transfer
from rigging.filesystem.atomic import atomic_rename
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join

PROFILE_EXPORT_RELATIVE_PATH = Path("aiperf_artifacts/profile_export_aiperf.json")
SERVER_METRICS_RELATIVE_PATH = Path("aiperf_artifacts/server_metrics_export.json")
CLIENT_RESOURCE_SAMPLES_RELATIVE_PATH = Path("client-resource-samples.jsonl")
WORKLOAD_RECEIPT = "workload.json"
_MANIFEST_POINTER = "latest-manifest"
_MAX_RETAINED_FILE_BYTES = 8 * 1024 * 1024

logger = logging.getLogger(__name__)


def read_record(uri: str) -> dict:
    """Read a committed FineStore workload manifest or an exported JSON receipt."""
    if uri.rstrip("/").endswith(".finestore"):
        contents = ReadView(uri).read_blob(WORKLOAD_RECEIPT)
        if contents is None:
            raise FileNotFoundError(f"No workload receipt in {uri}")
        return json.loads(contents)
    filesystem, path = filesystem_for(uri)
    with filesystem.open(path, "rt") as stream:
        return json.load(stream)


def read_cached_manifest(prefix: str) -> dict:
    """Resolve the latest published FineStore manifest for a recipe."""
    filesystem, path = filesystem_for(prefix_join(prefix, _MANIFEST_POINTER))
    with filesystem.open(path, "rt") as stream:
        name = stream.read().strip()
    return read_record(prefix_join(prefix, name))


def publish_manifest(prefix: str, receipt: dict) -> str:
    """Commit a fresh store before updating the recipe's cache locator."""
    name = f"manifest-{uuid4().hex}.finestore"
    uri = prefix_join(prefix, name)
    # Object-store TTL applies to the schema files as well as the receipt.
    with DataStore.open(uri) as store, store.transaction() as transaction:
        transaction.write_object(WORKLOAD_RECEIPT, json.dumps(receipt, sort_keys=True).encode())

    filesystem, path = filesystem_for(prefix_join(prefix, _MANIFEST_POINTER))
    with atomic_rename(path, filesystem=filesystem) as staged, filesystem.open(staged, "wt") as stream:
        stream.write(name + "\n")
    return uri


def unpack(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with archive.open("rb") as encoded, zstandard.ZstdDecompressor().stream_reader(encoded) as decoded:
        with tarfile.open(fileobj=decoded, mode="r|") as contents:
            contents.extractall(destination, filter="data")


def retain_artifacts(artifacts: Path, bundle: Path, prefix: str, *, name: str) -> tuple[str, str]:
    """Publish a checksum-addressed archive and return its URI and SHA-256."""
    with bundle.open("wb") as encoded, zstandard.ZstdCompressor().stream_writer(encoded) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|") as contents:
            contents.add(artifacts, arcname=".")
    digest = sha256_for_path(bundle)
    uri = prefix_join(prefix, f"{name}-{digest}.tar.zst")
    transfer.copy(str(bundle), uri)
    return uri, digest


def retain_profile_results(output: Path, uri: str) -> None:
    """Commit bounded profiler exports and leave larger files in the run directory."""
    with DataStore.open(uri) as store, store.transaction() as transaction:
        for relative in (
            PROFILE_EXPORT_RELATIVE_PATH,
            SERVER_METRICS_RELATIVE_PATH,
            CLIENT_RESOURCE_SAMPLES_RELATIVE_PATH,
        ):
            path = output / relative
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                contents = stream.read(_MAX_RETAINED_FILE_BYTES + 1)
            if len(contents) > _MAX_RETAINED_FILE_BYTES:
                logger.info("Leaving large AgentX output at %s", path)
                continue
            transaction.write_object(relative.as_posix(), contents)
