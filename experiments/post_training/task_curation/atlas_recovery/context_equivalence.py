# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify image reuse using exact package-context bytes and one normalized label."""

import io
import tarfile
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_recovery.runtime_contract import ImageBuildSpec
from experiments.post_training.task_curation.atlas_recovery.runtime_identity import RuntimeEquivalence
from experiments.post_training.task_curation.atlas_recovery.runtime_image import write_context
from experiments.post_training.task_curation.atlas_recovery.sealed_objects import read_versioned

MAX_CONTEXT_BYTES = 16 * 1024**2
MAX_EXPANDED_BYTES = 64 * 1024**2


def normalized_context(content: bytes, revision: str) -> dict[str, str]:
    """Hash bounded regular files; normalize only the exact producer revision label."""
    files = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as archive:
        for member in archive:
            if member.isdir():
                continue
            name = Path(member.name).as_posix()
            if not member.isfile() or name.startswith("/") or ".." in Path(name).parts or name in files:
                raise ValueError("runtime context must contain unique relative regular files")
            total += member.size
            if total > MAX_EXPANDED_BYTES:
                raise ValueError("runtime context exceeds its expanded byte bound")
            stream = archive.extractfile(member)
            assert stream is not None
            data = stream.read()
            if name == "Dockerfile":
                label = f"LABEL atlas.code_revision={revision}\n".encode()
                if data.count(label) != 1:
                    raise ValueError("runtime context must contain exactly its declared revision label")
                data = data.replace(label, b"LABEL atlas.code_revision=<producer-or-consumer>\n")
            files[name] = sha256(data).hexdigest()
    if "Dockerfile" not in files:
        raise ValueError("runtime context is missing its recipe")
    return files


def prove_runtime_equivalence(repository: Path, spec: ImageBuildSpec) -> RuntimeEquivalence:
    original = read_versioned(spec.context_uri, maximum_bytes=MAX_CONTEXT_BYTES, expected_version=spec.context_version)
    if (
        len(original.data) != spec.context.archive_bytes
        or sha256(original.data).hexdigest() != spec.context.archive_sha256
    ):
        raise ValueError("producer runtime context differs from its sealed bytes")
    with TemporaryDirectory(prefix="atlas-runtime-equivalence-") as temporary:
        root = Path(temporary)
        consumer = write_context(repository, root / "context", root / "context.tar.gz")
        current = (root / "context.tar.gz").read_bytes()
    producer_files = normalized_context(original.data, spec.code.revision)
    consumer_files = normalized_context(current, consumer.code_revision)
    if producer_files != consumer_files:
        raise ValueError("runtime package or recipe bytes changed; a new image is required")
    return RuntimeEquivalence(
        producer_context=spec.context,
        consumer_context=consumer,
        producer_normalized_sha256=canonical_sha256(producer_files),
        consumer_normalized_sha256=canonical_sha256(consumer_files),
        file_count=len(producer_files),
    )
