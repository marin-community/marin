# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ObjectStore adapter backed by Marin's rigging/fsspec storage layer (S3, GCS, memory, file)."""

from pathlib import Path

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.atlas_v2.storage import BaseObjectStore, LocalObjectStore, ObjectStore


class S3ObjectStore(BaseObjectStore):
    """Write-once, SHA-256-verified ObjectStore using Marin's rigging fsspec factory.

    Performs point-addressed reads/writes only (no bulk directory listings).
    """

    @classmethod
    def for_coreweave(cls) -> "S3ObjectStore":
        """Construct an S3ObjectStore after configuring CoreWeave S3 credentials/endpoints."""
        configure_coreweave_s3()
        return cls()

    def _path(self, uri: str) -> StoragePath:
        return StoragePath.parse(uri)


def open_object_store(storage_root: str) -> ObjectStore:
    """Choose the shared storage adapter for Atlas commands and workers."""
    if storage_root.startswith("s3://"):
        return S3ObjectStore.for_coreweave()
    if storage_root.startswith(("gs://", "r2://")):
        return S3ObjectStore()
    return LocalObjectStore(Path(storage_root))
