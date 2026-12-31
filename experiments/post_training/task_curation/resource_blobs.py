# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Store a lowered fixture once under its content hash and reference it from the task row.

A Harbor package's overlay archive is the Dockerfile's whole build context, and some releases ship
tens of megabytes of shared toolchain per package and again in its tests directory. Inlining that
base64 in every row multiplies the release; publishing it once under ``<prefix>/<sha256>`` keeps one
copy and lets a task reference it with ``ObjectFile``.
"""

import base64
import hashlib

from rigging.filesystem.storage_path import StoragePath
from shellbox.image import InlineFile, ObjectFile
from taskcompendium.pipeline.inputs import BlobPublisher


class ContentAddressedBlobs:
    """Publish fixture bytes under their SHA-256, writing a blob only when it is missing."""

    def __init__(self, prefix: str) -> None:
        if not prefix.strip("/"):
            raise ValueError("A blob prefix is required")
        self._prefix = prefix.rstrip("/")

    def publish(self, data: bytes) -> ObjectFile:
        digest = hashlib.sha256(data).hexdigest()
        uri = f"{self._prefix}/{digest}"
        path = StoragePath(uri)
        if not path.exists():
            path.write_bytes(data, auto_mkdir=True)
        return ObjectFile(uri=uri, sha256=digest, size=len(data))


def resource_source(data: bytes, blobs: BlobPublisher | None) -> InlineFile | ObjectFile:
    """Reference published bytes, or inline them when the caller configured no blob store."""
    if blobs is None:
        return InlineFile(content_base64=base64.b64encode(data).decode("ascii"))
    return blobs.publish(data)
