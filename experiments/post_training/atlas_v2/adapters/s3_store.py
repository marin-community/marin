# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ObjectStore adapter backed by Marin's rigging/fsspec storage layer (S3, GCS, memory, file)."""

import hashlib
from typing import BinaryIO

from rigging.filesystem.factory import open_url, url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.atlas_v2.storage import BaseObjectStore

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
        fs, path = url_to_fs(uri)
        if not fs.exists(path):
            return None
        with fs.open(path, "rb") as fh:
            return fh.read()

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
        fs, path = url_to_fs(uri)
        parent = path.rsplit("/", 1)[0] if "/" in path else ""
        if parent:
            fs.makedirs(parent, exist_ok=True)
        with fs.open(path, "wb") as fh:
            fh.write(data)
