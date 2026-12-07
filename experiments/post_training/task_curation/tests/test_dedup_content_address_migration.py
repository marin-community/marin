# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The dedup document's one-time migration to its content address."""

import hashlib
import json
from pathlib import Path

import pytest
from huggingface_hub import CommitOperationAdd

from experiments.post_training.task_curation import migrate_dedup_content_address as migrate_module
from experiments.post_training.task_curation import registry
from experiments.post_training.task_curation.ingest_stages import registry_update
from experiments.post_training.task_curation.ingest_stages.registry_update import (
    DEDUP_POINTER,
    OBJECT_DIRECTORY,
)
from experiments.post_training.task_curation.migrate_dedup_content_address import (
    content_address,
    migrate,
)
from experiments.post_training.task_curation.registry import RegistryReference, read_registry_document
from experiments.post_training.task_curation.source_duplicate_ci import FingerprintReference
from experiments.post_training.task_curation.source_population_cache import PopulationLocations

REPO = "fixture/registry"


class _Archive:
    """The HF API boundary the migration publishes through, as in the registry tests."""

    def __init__(self, tmp_path: Path):
        self.cache = tmp_path / "cache"
        self.head = "0" * 40
        self.versions = {self.head: {}}

    def repo_info(self, *, repo_id, repo_type, revision=None):
        assert repo_id == REPO and repo_type == "dataset"
        return _Sha(self.head)

    def file_exists(self, *, repo_id, repo_type, revision, filename):
        return filename in self.versions[revision or self.head]

    def create_commit(self, *, repo_id, repo_type, parent_commit, commit_message, operations):
        assert repo_id == REPO and repo_type == "dataset"
        if parent_commit != self.head:
            raise RuntimeError("archive parent moved")
        files = dict(self.versions[self.head])
        files.update({operation.path_in_repo: operation.path_or_fileobj for operation in operations})
        self.head = f"{len(self.versions):040x}"
        self.versions[self.head] = files
        return _Sha(self.head)

    def download(self, *, repo_id, repo_type, revision, filename):
        path = self.cache / revision / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.versions[revision][filename])
        return str(path)


class _Sha:
    def __init__(self, sha: str):
        self.sha = sha
        self.oid = sha
        self.private = True


@pytest.fixture
def archive(tmp_path, monkeypatch):
    archive = _Archive(tmp_path)
    monkeypatch.setattr(registry, "HfApi", lambda: archive)
    monkeypatch.setattr(registry, "hf_hub_download", archive.download)
    monkeypatch.setattr(registry_update, "HfApi", lambda: archive)
    monkeypatch.setattr(migrate_module, "HfApi", lambda: archive)
    return archive


def _seed_legacy_document(archive: _Archive, serialize=None) -> dict:
    """Publish the legacy fixed-path document and select it in the checkout pointer."""
    rows = {"Source:first": {"receipt": "old"}, "Source:second": {"receipt": "older"}}
    payload = serialize(rows) if serialize else (json.dumps(rows, indent=2, sort_keys=True) + "\n").encode()
    archive.create_commit(
        repo_id=REPO,
        repo_type="dataset",
        parent_commit=archive.head,
        commit_message="Seed the legacy dedup document",
        operations=[CommitOperationAdd(path_in_repo=DEDUP_POINTER.as_posix(), path_or_fileobj=payload)],
    )

    reference = RegistryReference(
        repo=REPO,
        revision=archive.head,
        path=DEDUP_POINTER.as_posix(),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    return {"reference": reference, "rows": rows, "payload": payload}


def _checkout(tmp_path: Path, reference: RegistryReference) -> Path:
    checkout = tmp_path / "checkout"
    pointer = checkout / DEDUP_POINTER
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(reference.model_dump_json(indent=2) + "\n")
    return checkout


def test_the_migration_publishes_the_legacy_bytes_at_the_content_address(tmp_path, archive, monkeypatch):
    """The migration: same bytes, new path. The pointer file stays at the legacy path
    and references the content-addressed copy; the receipt records both pointers."""
    legacy = _seed_legacy_document(archive)
    checkout = _checkout(tmp_path, legacy["reference"])
    receipt_path = tmp_path / "receipt.json"
    monkeypatch.setattr(migrate_module, "MIGRATION_RECEIPT", receipt_path)

    receipt = migrate(checkout)

    moved = read_registry_document(RegistryReference.model_validate(receipt["moved"]))
    assert moved == legacy["rows"]
    assert receipt["moved"]["path"] == content_address(receipt["moved"]["sha256"])
    assert receipt["moved"]["path"] != receipt["legacy"]["path"]
    assert receipt["moved"]["sha256"] == receipt["legacy"]["sha256"]
    # The checkout's pointer file still lives at the legacy path.
    pointer = RegistryReference.model_validate_json((checkout / DEDUP_POINTER).read_bytes())
    assert pointer == RegistryReference.model_validate(receipt["moved"])
    # The archive holds the document at the content address now.
    assert receipt["moved"]["path"] in archive.versions[archive.head]
    # The staged receipt documents the move.
    assert json.loads(receipt_path.read_text())["moved"] == receipt["moved"]


def test_the_migration_refuses_an_already_migrated_pointer(tmp_path, archive, monkeypatch):
    """Idempotence: a pointer already referencing its own content address has
    nothing to migrate; the migration refuses rather than double-publishing."""
    legacy = _seed_legacy_document(archive)
    checkout = _checkout(tmp_path, legacy["reference"])
    receipt_path = tmp_path / "receipt.json"
    monkeypatch.setattr(migrate_module, "MIGRATION_RECEIPT", receipt_path)
    migrate(checkout)
    with pytest.raises(ValueError, match="already content-addressed"):
        migrate(checkout)
    assert not receipt_path.exists() or json.loads(receipt_path.read_text())["moved"]["path"].startswith(
        "experiments/post_training/task_curation/registry-objects/"
    )


def test_the_migration_refuses_a_pointer_whose_bytes_do_not_round_trip(tmp_path, archive, monkeypatch):
    """A legacy document that does not round-trip through the canonical serialization
    cannot move: the content address must name the exact bytes, and re-serializing
    them differently would silently change the document's identity."""
    legacy = _seed_legacy_document(archive, serialize=lambda document: (json.dumps(document, indent=4) + "\n").encode())
    checkout = _checkout(tmp_path, legacy["reference"])
    monkeypatch.setattr(migrate_module, "MIGRATION_RECEIPT", tmp_path / "receipt.json")
    with pytest.raises(ValueError, match="do not match its pointer digest"):
        migrate(checkout)


def test_post_migration_registration_publishes_the_merged_document_at_the_content_address(
    tmp_path, archive, monkeypatch
):
    """Post-migration semantics through publish_update: a changed merge registers
    at the merged bytes' content address, and the migrated pointer satisfies the
    strict verification as the expected pointer of the next update."""
    legacy = _seed_legacy_document(archive)
    checkout = _checkout(tmp_path, legacy["reference"])
    monkeypatch.setattr(migrate_module, "MIGRATION_RECEIPT", tmp_path / "receipt.json")
    migrate(checkout)
    migrated_pointer = RegistryReference.model_validate_json((checkout / DEDUP_POINTER).read_bytes())

    # The next landing merges fresh rows over the migrated document.
    fresh = {"Source:repaired": {"receipt": "fresh"}}
    update = registry_update.publish_update(
        registry_update.RegistryPointers(
            fingerprints=_stored_fingerprints(archive), locators=_stored_locators(archive), dedup=migrated_pointer
        ),
        {},
        _empty_locations(),
        registry_head=archive.head,
        dedup_rows=fresh,
    )
    assert update.proposed.dedup.path == (OBJECT_DIRECTORY / f"{update.proposed.dedup.sha256}.json").as_posix()
    assert read_registry_document(update.proposed.dedup) == {**legacy["rows"], **fresh}
    registry_update.verify_update(update)


def _stored_fingerprints(archive: _Archive) -> RegistryReference:
    row = FingerprintReference(uri="s3://fixture/survey.json", sha256="a" * 64, input_sha256="b" * 64)
    payload = (json.dumps({"Source:first": row.model_dump(mode="json")}, indent=2, sort_keys=True) + "\n").encode()
    return _store_at_content_address(archive, payload, "Seed the fingerprint index")


def _stored_locators(archive: _Archive) -> RegistryReference:
    locations = PopulationLocations()
    payload = (json.dumps(locations.model_dump(mode="json"), indent=2, sort_keys=True) + "\n").encode()
    return _store_at_content_address(archive, payload, "Seed the locators")


def _store_at_content_address(archive: _Archive, payload: bytes, message: str) -> RegistryReference:

    digest = hashlib.sha256(payload).hexdigest()
    archive.create_commit(
        repo_id=REPO,
        repo_type="dataset",
        parent_commit=archive.head,
        commit_message=message,
        operations=[
            CommitOperationAdd(
                path_in_repo="experiments/post_training/task_curation/registry-objects/" + digest + ".json",
                path_or_fileobj=payload,
            )
        ],
    )
    return RegistryReference(
        repo=REPO,
        revision=archive.head,
        path="experiments/post_training/task_curation/registry-objects/" + digest + ".json",
        sha256=digest,
    )


def _empty_locations():
    return PopulationLocations()
