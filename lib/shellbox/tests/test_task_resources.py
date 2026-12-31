# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Object-backed task resources: one stored copy referenced by hash instead of inlined base64."""

import hashlib
from pathlib import Path

import pytest
from shellbox.image import InlineFile, ObjectFile, TaskResource, write_resource


def _object(source: Path, *, sha256: str | None = None, size: int | None = None) -> ObjectFile:
    payload = source.read_bytes()
    return ObjectFile(
        uri=str(source),
        sha256=sha256 or hashlib.sha256(payload).hexdigest(),
        size=len(payload) if size is None else size,
    )


def test_write_resource_materializes_a_content_addressed_object(tmp_path: Path) -> None:
    blob = tmp_path / "blob"
    blob.write_bytes(b"shared toolchain archive")

    resource = TaskResource(path="setup_files/fixtures.tar.gz", source=_object(blob), mode="0600")
    target = tmp_path / "materialized"

    write_resource(resource, target)

    assert target.read_bytes() == b"shared toolchain archive"
    assert target.stat().st_mode & 0o777 == 0o600


def test_write_resource_rejects_a_mismatched_content_hash(tmp_path: Path) -> None:
    blob = tmp_path / "blob"
    blob.write_bytes(b"shared toolchain archive")
    resource = TaskResource(path="setup_files/fixtures.tar.gz", source=_object(blob, sha256="a" * 64))

    with pytest.raises(ValueError, match="expected"):
        write_resource(resource, tmp_path / "materialized")


def test_a_resource_source_round_trips_through_its_declared_kind() -> None:
    inline = TaskResource(path="setup_files/setup.sh", source=InlineFile(content_base64="aGk="))
    object_backed = TaskResource(
        path="setup_files/fixtures.tar.gz",
        source=ObjectFile(uri="s3://bucket/blobs/abc", sha256="a" * 64, size=3),
    )

    assert TaskResource.model_validate_json(inline.model_dump_json()).source.kind == "inline_file"
    assert TaskResource.model_validate_json(object_backed.model_dump_json()).source.kind == "object_file"
