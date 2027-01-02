# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One published copy of a lowered fixture, referenced from the task row by content hash."""

import hashlib
from pathlib import Path

from shellbox.image import InlineFile

from experiments.post_training.task_curation.resource_blobs import ContentAddressedBlobs, resource_source


def test_publish_stores_the_bytes_once_under_their_hash(tmp_path: Path) -> None:
    blobs = ContentAddressedBlobs(str(tmp_path))
    payload = b"shared toolchain archive"
    digest = hashlib.sha256(payload).hexdigest()

    first = blobs.publish(payload)
    second = blobs.publish(payload)

    assert first == second
    assert first.kind == "object_file"
    assert first.uri == str(tmp_path / digest)
    assert (first.sha256, first.size) == (digest, len(payload))
    assert (tmp_path / digest).read_bytes() == payload
    assert sorted(path.name for path in tmp_path.iterdir()) == [digest]


def test_resource_source_inlines_when_no_blob_store_is_configured(tmp_path: Path) -> None:
    source = resource_source(b"small script", None)

    assert isinstance(source, InlineFile)
    assert source.content_base64 == "c21hbGwgc2NyaXB0"

    published = resource_source(b"large fixture", ContentAddressedBlobs(str(tmp_path)))
    assert published.kind == "object_file"
