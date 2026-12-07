# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One-time migration: the within-source dedup document moves to its content address.

The dedup family is one registry document that predates the content-addressed
convention: the archive carries it at the legacy fixed path
``datasets/within_source_dedup.json`` — the same path the Git checkout uses for
its POINTER file (the archive stores the document there; the checkout stores
the pointer). The content-addressed convention keeps every other registry
document at ``registry-objects/<sha256>.json``; the dedup document's legacy
path forces the fixed-path special case through the landing flow.

This migration retires the legacy archive path:

- publish the legacy document's exact bytes at the content address
  ``registry-objects/<sha256>.json``;
- move the pointer: rewrite the pointer file at the legacy path so it
  references the content-addressed copy (new revision, same sha256);
- a changed pointer then registers its merged document at the content
  address of the merged bytes (``publish_update`` post-migration semantics),
  never in place.

The migration is idempotent: a pointer already referencing its own content
address is a no-op. The pointer FILE stays at the legacy path — readers
(``sources.py``, ``declaration_audit.py``, the swe-rebench admission) resolve
it there; only the ARCHIVE side of the path pair retires. The staged receipt
records the before/after pointers for the landing's reviewers, mirroring the
grading-evidence migration.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi

from experiments.post_training.task_curation.ingest_stages.registry_update import (
    DEDUP_POINTER,
    OBJECT_DIRECTORY,
)
from experiments.post_training.task_curation.registry import (
    RegistryReference,
    archive_registry_documents,
    read_registry_document,
)

MIGRATION_RECEIPT = Path(__file__).with_name("datasets") / "dedup-content-address-migration-receipt.json"


def content_address(sha256: str) -> str:
    return (OBJECT_DIRECTORY / f"{sha256}.json").as_posix()


def migrate(checkout: Path) -> dict:
    """Publish the legacy bytes at the content address and move the pointer."""
    pointer_path = checkout / DEDUP_POINTER
    legacy = RegistryReference.model_validate_json(pointer_path.read_bytes())
    if legacy.path == content_address(legacy.sha256):
        raise ValueError("the dedup pointer is already content-addressed; nothing to migrate")
    document = read_registry_document(legacy)
    payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != legacy.sha256:
        raise ValueError("the legacy dedup document's bytes do not match its pointer digest")
    address = content_address(digest)
    # The parent is the registry's CURRENT main head: concurrent registry updates
    # (other lanes' pointer publishes) advance it past the pointer's revision.
    parent = HfApi().repo_info(repo_id=legacy.repo, repo_type="dataset").sha
    with TemporaryDirectory(prefix="atlas-dedup-migration-") as temporary:
        staged_root = Path(temporary) / "staged"
        # Stage the exact legacy bytes at their content address: same sha256, new path.
        target = staged_root / address
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        # The archive publisher verifies the readback (hash + decode) and writes the
        # reference beside the staged tree; the checkout keeps its pointer at the
        # legacy path, so the reference is copied to the pointer after verification.
        references_root = Path(temporary) / "references"
        commit = archive_registry_documents(
            staged_root,
            references_root,
            repo=legacy.repo,
            parent_revision=parent,
            commit_message="Move the within-source dedup document to its content address",
        )
        moved = RegistryReference.model_validate_json((references_root / address).read_bytes())
    if (moved.repo, moved.revision, moved.path, moved.sha256) != (legacy.repo, commit, address, digest):
        raise ValueError("the archived content-addressed reference does not match the migrated bytes")
    pointer_path.write_text(moved.model_dump_json(indent=2) + "\n")
    receipt = {
        "legacy": legacy.model_dump(mode="json"),
        "moved": moved.model_dump(mode="json"),
        "rows": len(document),
        "note": (
            "One-time migration (coordinator directive): the dedup family's document moves from its "
            "legacy fixed path to the content-addressed convention. The bytes are unchanged — the "
            "same sha256 publishes at registry-objects/<sha>.json — and the pointer file stays at the "
            "legacy path. Changed pointers register their merged documents at the content address of "
            "the merged bytes."
        ),
    }
    MIGRATION_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path.cwd())
    args = parser.parse_args()
    receipt = migrate(args.checkout)
    print(json.dumps({"rows": receipt["rows"], "moved": receipt["moved"]["path"]}, indent=2))


if __name__ == "__main__":
    main()
