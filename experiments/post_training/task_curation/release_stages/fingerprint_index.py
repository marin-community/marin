# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the canonical fingerprint registry and immutable legacy release exports."""

from pathlib import Path

from experiments.post_training.task_curation.registry import RegistryReference, read_registry_document

REGISTRY_INDEX_RELPATH = Path("experiments/post_training/task_curation/source_fingerprint_index.json")
LEGACY_REGISTRY_INDEX_RELPATH = Path("experiments/post_training/task_curation/release_stages/plans/registry-index.json")
FROZEN_REGISTRY_INDEX_BUNDLE_NAME = "atlas-frozen-registry-index.json"
"""The bundle-root copy of the freeze revision's exact index bytes.

A continuation submits from a newer checkout whose in-repo index file has been
re-pinned by later qualification landings; the in-region bundle has no git, so
the frozen bytes cannot be recovered there. The submitter stages them beside the
landing log and the digest-pinned reader finds them before any git fallback."""


def registry_index_document(document: dict) -> dict:
    """Resolve the digest-pinned canonical registry; preserve sealed legacy exports."""
    if "sources" in document:
        if not isinstance(document["sources"], dict) or set(document) - {"kind", "revision", "sources"}:
            raise ValueError("Malformed legacy fingerprint index")
        return document
    reference = RegistryReference.model_validate(document)
    return {"revision": reference.revision, "sources": read_registry_document(reference)}
