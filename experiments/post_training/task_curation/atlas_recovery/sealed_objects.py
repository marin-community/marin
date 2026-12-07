# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded version-consistent reads of regional recovery code and metadata."""

from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.conditional_object import VersionedBytes, conditional_object

ROOT = "s3://marin-us-east-02a/atlas-db-recovery"


def read_versioned(uri: str, *, maximum_bytes: int, expected_version: str | None) -> VersionedBytes:
    if not uri.startswith(ROOT + "/"):
        raise ValueError("recovery objects must stay in the dedicated regional prefix")
    obj = conditional_object(uri)
    version = obj.version()
    if version is None or (expected_version is not None and version != expected_version):
        raise ValueError("the immutable recovery object is missing or changed")
    filesystem, path = filesystem_for(uri)
    with filesystem.open(path, "rb") as stream:
        data = stream.read(maximum_bytes + 1)
    if len(data) > maximum_bytes or obj.version() != version:
        raise ValueError("the recovery object exceeds its bound or changed while reading")
    return VersionedBytes(data, version)
