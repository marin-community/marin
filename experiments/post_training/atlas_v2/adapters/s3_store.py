# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ObjectStore adapter backed by Marin's rigging/fsspec storage layer (S3, GCS, memory, file)."""

import hashlib
from pathlib import Path
from typing import BinaryIO

from rigging.filesystem.factory import open_url
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.atlas_v2.storage import BaseObjectStore, LocalObjectStore, ObjectStore

_STREAM_CHUNK_BYTES = 4 * 1024 * 1024


class S3ObjectStore(BaseObjectStore):
    """Write-once, SHA-256-verified ObjectStore using Marin's rigging fsspec factory.

    Performs point-addressed reads/writes only (no bulk directory listings).
    """

    @classmethod
    def for_coreweave(cls) -> "S3ObjectStore":
        """Construct an S3ObjectStore after configuring CoreWeave S3 credentials/endpoints."""
        configure_coreweave_s3()
        return cls()

    def _read_raw_if_exists(self, uri: str) -> bytes | None:
        path = StoragePath.parse(uri)
        return path.read_bytes() if path.exists() else None

    def _stream_raw_to_file(self, uri: str, dest: BinaryIO) -> str | None:
        hasher = hashlib.sha256()
        try:
            with open_url(uri, "rb") as fh:
                while chunk := fh.read(_STREAM_CHUNK_BYTES):
                    hasher.update(chunk)
                    dest.write(chunk)
        except FileNotFoundError:
            return None
        return hasher.hexdigest()

    def _write_raw(self, uri: str, data: bytes) -> None:
        path = StoragePath.parse(uri)
        path.parent.mkdirs()
        path.write_bytes(data)


def open_object_store(storage_root: str) -> ObjectStore:
    """Choose the shared storage adapter for Atlas commands and workers."""
    if storage_root.startswith("s3://"):
        return S3ObjectStore.for_coreweave()
    if storage_root.startswith(("gs://", "r2://")):
        return S3ObjectStore()
    return LocalObjectStore(Path(storage_root))
