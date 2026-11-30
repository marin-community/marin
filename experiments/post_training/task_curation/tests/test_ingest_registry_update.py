# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Concurrent source publication preserves the selected index and every locator."""

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub import CommitOperationAdd
from pydantic import BaseModel

from experiments.post_training.task_curation import registry
from experiments.post_training.task_curation.declaration_audit import committed_receipt_family
from experiments.post_training.task_curation.ingest_stages import registry_update
from experiments.post_training.task_curation.ingest_stages.registry_update import (
    DEDUP_POINTER,
    FINGERPRINT_POINTER,
    LOCATOR_POINTER,
    OBJECT_DIRECTORY,
    RegistryPointers,
    RegistryUpdate,
    check_landing,
    publish_update,
    receipt_family_head,
    stage_update,
    verify_update,
)
from experiments.post_training.task_curation.registry import RegistryReference, read_registry_document
from experiments.post_training.task_curation.ruled_subset_landing import ReceiptFamily, stage_receipt_families
from experiments.post_training.task_curation.source_duplicate_ci import FingerprintReference
from experiments.post_training.task_curation.source_population_cache import PopulationLocations, PreparedPopulation

REPO = "fixture/registry"


class ReceiptRecord(BaseModel):
    source_id: str
    value: int


@dataclass
class RegistryArchive:
    """Versioned HF API boundary; overwrites are allowed, as on the real API."""

    cache: Path
    head: str = "0" * 40
    versions: dict[str, dict[str, bytes]] = field(default_factory=lambda: {"0" * 40: {}})
    reject_next_commit: bool = False

    def repo_info(self, *, repo_id, repo_type, revision=None):
        assert repo_id == REPO and repo_type == "dataset"
        assert (revision or self.head) in self.versions
        return SimpleNamespace(sha=self.head, private=True)

    def file_exists(self, *, repo_id, repo_type, revision, filename):
        assert repo_id == REPO and repo_type == "dataset"
        return filename in self.versions[revision]

    def create_commit(self, *, repo_id, repo_type, parent_commit, commit_message, operations):
        assert repo_id == REPO and repo_type == "dataset"
        if self.reject_next_commit:
            self.reject_next_commit = False
            raise RuntimeError("archive parent moved")
        if parent_commit != self.head:
            raise RuntimeError("archive parent moved")
        files = dict(self.versions[self.head])
        files.update({operation.path_in_repo: operation.path_or_fileobj for operation in operations})
        self.head = f"{len(self.versions):040x}"
        self.versions[self.head] = files
        return SimpleNamespace(oid=self.head)

    def download(self, *, repo_id, repo_type, revision, filename):
        assert repo_id == REPO and repo_type == "dataset"
        path = self.cache / revision / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.versions[revision][filename])
        return str(path)

    def store(self, document: dict, name: str | None = None) -> RegistryReference:
        payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
        sha = hashlib.sha256(payload).hexdigest()
        name = name or (OBJECT_DIRECTORY / f"{sha}.json").as_posix()
        self.create_commit(
            repo_id=REPO,
            repo_type="dataset",
            parent_commit=self.head,
            commit_message="Seed fixture evidence",
            operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=payload)],
        )
        return RegistryReference(repo=REPO, revision=self.head, path=name, sha256=sha)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    archive = RegistryArchive(tmp_path / "cache")
    monkeypatch.setattr(registry, "HfApi", lambda: archive)
    monkeypatch.setattr(registry, "hf_hub_download", archive.download)
    monkeypatch.setattr(registry_update, "HfApi", lambda: archive)
    return archive


@pytest.fixture
def selected(archive, tmp_path):
    fingerprint = FingerprintReference(uri="s3://fixture/survey.json", sha256="a" * 64, input_sha256="b" * 64)
    prepared = PreparedPopulation(
        uri="s3://fixture/prepared.parquet", sha256="c" * 64, inputs_sha256="d" * 64, task_count=3
    )
    fingerprints = archive.store({"Source:first": fingerprint.model_dump(mode="json")}, "old-index.json")
    locators = archive.store(
        PopulationLocations(
            files={"e" * 64: "s3://fixture/first.parquet"}, prepared={"Source:first": prepared}
        ).model_dump(mode="json"),
        "old-locators.json",
    )
    pointers = RegistryPointers(fingerprints=fingerprints, locators=locators)
    checkout = tmp_path / "checkout"
    for path, reference in ((FINGERPRINT_POINTER, fingerprints), (LOCATOR_POINTER, locators)):
        target = checkout / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(reference.model_dump_json(indent=2) + "\n")
    return checkout, pointers, fingerprint


def git(checkout: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()


def test_concurrent_updates_rebase_onto_the_selected_union_before_landing(archive, selected):
    checkout, expected, fingerprint = selected
    git(checkout, "init", "-q", "-b", "worker")
    git(checkout, "config", "user.name", "Worker")
    git(checkout, "config", "user.email", "worker@example.com")
    git(checkout, "add", ".")
    git(checkout, "commit", "-q", "-m", "Seed the registry pointers")
    base = git(checkout, "rev-parse", "HEAD")
    old_files = dict(archive.versions[archive.head])
    first = publish_update(
        expected,
        {"Source:second": fingerprint},
        PopulationLocations(files={"f" * 64: "s3://fixture/second.parquet"}),
        registry_head=archive.head,
    )
    concurrent = publish_update(
        expected, {"Source:third": fingerprint}, PopulationLocations(), registry_head=archive.head
    )
    proposal = Path("update.json")
    stage_update(checkout, first, proposal)
    git(checkout, "add", ".")
    git(checkout, "commit", "-q", "-m", "Select the first source update")
    first_commit = git(checkout, "rev-parse", "HEAD")
    check_landing(checkout, base, proposal)

    with pytest.raises(ValueError, match="registry pointers moved"):
        stage_update(checkout, concurrent, proposal)
    assert (
        RegistryReference.model_validate_json((checkout / FINGERPRINT_POINTER).read_bytes())
        == first.proposed.fingerprints
    )

    rebased = publish_update(
        first.proposed, {"Source:third": fingerprint}, PopulationLocations(), registry_head=archive.head
    )
    stage_update(checkout, rebased, proposal)
    git(checkout, "add", ".")
    git(checkout, "commit", "-q", "-m", "Preserve both concurrent source updates")
    check_landing(checkout, first_commit, proposal)

    final_index = read_registry_document(rebased.proposed.fingerprints)
    assert set(final_index) == {"Source:first", "Source:second", "Source:third"}
    final_locators = PopulationLocations.model_validate(read_registry_document(rebased.proposed.locators))
    assert set(final_locators.files.values()) == {"s3://fixture/first.parquet", "s3://fixture/second.parquet"}
    assert "Source:first" in final_locators.prepared
    assert all(archive.versions[archive.head][name] == payload for name, payload in old_files.items())


def test_subset_receipt_family_keeps_old_bytes_and_refuses_concurrent_tail_pointer(archive, selected):
    checkout, expected, _ = selected
    directory = Path("experiments/post_training/task_curation/datasets/fixture_receipts")
    part = directory / "part-000.json"
    original = {"Source:first": {"source_id": "Source:first", "value": 1}}
    reference = archive.store(original, part.as_posix())
    old_bytes = archive.versions[reference.revision][part.as_posix()]
    (checkout / directory).mkdir(parents=True)
    (checkout / part).write_text(reference.model_dump_json())
    git(checkout, "init", "-q", "-b", "worker")
    git(checkout, "config", "user.name", "Worker")
    git(checkout, "config", "user.email", "worker@example.com")
    git(checkout, "add", ".")
    git(checkout, "commit", "-q", "-m", "Select original source receipt")
    base = git(checkout, "rev-parse", "HEAD")
    heads = {directory.as_posix(): receipt_family_head(checkout, "HEAD", directory)}
    proposed = {
        "Source:first": {"source_id": "Source:first", "value": 2},
        "Source:second": {"source_id": "Source:second", "value": 3},
    }
    changed = stage_receipt_families(checkout, (ReceiptFamily(directory, proposed),), REPO, archive.head)
    assert changed == (part,)
    assert read_registry_document(RegistryReference.model_validate_json((checkout / part).read_bytes())) == proposed
    assert committed_receipt_family(checkout, directory, ReceiptRecord, "fixture")["Source:first"].value == 1
    assert archive.versions[reference.revision][part.as_posix()] == old_bytes

    update = publish_update(expected, {}, PopulationLocations(), registry_head=archive.head).model_copy(
        update={"receipt_families": heads}
    )
    proposal = Path("subset-update.json")
    stage_update(checkout, update, proposal)
    git(checkout, "add", ".")
    git(checkout, "commit", "-q", "-m", "Select the complete replacement family")
    check_landing(checkout, base, proposal)
    assert {
        key: row.value for key, row in committed_receipt_family(checkout, directory, ReceiptRecord, "fixture").items()
    } == {
        "Source:first": 2,
        "Source:second": 3,
    }
    untracked = checkout / directory / "part-999.json"
    untracked.write_text("{}")
    assert len(committed_receipt_family(checkout, directory, ReceiptRecord, "fixture")) == 2
    untracked.unlink()

    git(checkout, "checkout", "-q", "-b", "peer", base)
    tail = directory / "part-001.json"
    (checkout / tail).write_text(
        archive.store({"Source:third": {"source_id": "Source:third", "value": 4}}, tail.as_posix()).model_dump_json()
    )
    git(checkout, "add", ".")
    git(checkout, "commit", "-q", "-m", "Select a concurrent receipt without changing fingerprints")
    peer = git(checkout, "rev-parse", "HEAD")
    git(checkout, "checkout", "-q", "worker")
    with pytest.raises(ValueError, match="Receipt family selection moved"):
        check_landing(checkout, peer, proposal)


def content_addressed_pointers(archive) -> RegistryPointers:
    """Content-addressed fingerprint and locator pointers, as production landings propose."""
    fingerprint = FingerprintReference(uri="s3://fixture/survey.json", sha256="a" * 64, input_sha256="b" * 64)
    prepared = PreparedPopulation(
        uri="s3://fixture/prepared.parquet", sha256="c" * 64, inputs_sha256="d" * 64, task_count=3
    )
    fingerprints = archive.store({"Source:first": fingerprint.model_dump(mode="json")})
    locators = archive.store(
        PopulationLocations(
            files={"e" * 64: "s3://fixture/first.parquet"}, prepared={"Source:first": prepared}
        ).model_dump(mode="json")
    )
    return RegistryPointers(fingerprints=fingerprints, locators=locators)


def test_a_judged_dedup_pointer_unchanged_passes_with_its_legacy_path(archive):
    """Coordinator ruling 2026-11-30: an ingest landing without dedup rows proposes the
    expected dedup pointer unchanged, and the pointer's document may predate the
    content-addressed convention — preserved evidence, not new content."""
    pointers = content_addressed_pointers(archive)
    legacy = archive.store({"Source:first": {"value": 1}}, DEDUP_POINTER.as_posix())
    update = RegistryUpdate(
        expected=RegistryPointers(fingerprints=pointers.fingerprints, locators=pointers.locators, dedup=legacy),
        proposed=RegistryPointers(fingerprints=pointers.fingerprints, locators=pointers.locators, dedup=legacy),
    )
    verify_update(update)


def test_a_new_dedup_document_off_the_content_address_refuses(archive):
    pointers = content_addressed_pointers(archive)
    legacy = archive.store({"Source:first": {"value": 1}}, DEDUP_POINTER.as_posix())
    moved = archive.store({"Source:first": {"value": 2}}, "datasets/moved-dedup.json")
    assert moved.path != (OBJECT_DIRECTORY / f"{moved.sha256}.json").as_posix()
    update = RegistryUpdate(
        expected=RegistryPointers(fingerprints=pointers.fingerprints, locators=pointers.locators, dedup=legacy),
        proposed=RegistryPointers(fingerprints=pointers.fingerprints, locators=pointers.locators, dedup=moved),
    )
    with pytest.raises(ValueError, match="content-addressed"):
        verify_update(update)


def test_dedup_preservation_still_refuses_dropped_receipts(archive):
    pointers = content_addressed_pointers(archive)
    legacy = archive.store({"Source:first": {"value": 1}, "Source:second": {"value": 2}}, DEDUP_POINTER.as_posix())
    narrowed = archive.store({"Source:first": {"value": 1}})
    update = RegistryUpdate(
        expected=RegistryPointers(fingerprints=pointers.fingerprints, locators=pointers.locators, dedup=legacy),
        proposed=RegistryPointers(fingerprints=pointers.fingerprints, locators=pointers.locators, dedup=narrowed),
    )
    with pytest.raises(ValueError, match="registry update drops"):
        verify_update(update)


def test_a_new_content_addressed_dedup_document_passes(archive):
    pointers = content_addressed_pointers(archive)
    legacy = archive.store({"Source:first": {"value": 1}}, DEDUP_POINTER.as_posix())
    merged = archive.store({"Source:first": {"value": 1}, "Source:new": {"value": 3}})
    assert merged.path == (OBJECT_DIRECTORY / f"{merged.sha256}.json").as_posix()
    update = RegistryUpdate(
        expected=RegistryPointers(fingerprints=pointers.fingerprints, locators=pointers.locators, dedup=legacy),
        proposed=RegistryPointers(fingerprints=pointers.fingerprints, locators=pointers.locators, dedup=merged),
    )
    verify_update(update)


def test_a_changed_dedup_pointer_refuses_the_retired_in_place_registration(archive):
    """The retired pre-migration rule, now refused: a fresh dedup receipt used to
    update the dedup document in place at its established archive path. Post-
    migration, a changed pointer must carry its merged bytes' content address."""
    pointers = content_addressed_pointers(archive)
    established = archive.store({"Source:first": {"value": 1}}, DEDUP_POINTER.as_posix())
    updated = archive.store({"Source:first": {"value": 1}, "Source:repaired": {"value": 5}}, DEDUP_POINTER.as_posix())
    assert updated.path == established.path and updated.sha256 != established.sha256
    update = RegistryUpdate(
        expected=RegistryPointers(fingerprints=pointers.fingerprints, locators=pointers.locators, dedup=established),
        proposed=RegistryPointers(fingerprints=pointers.fingerprints, locators=pointers.locators, dedup=updated),
    )
    with pytest.raises(ValueError, match="cannot move the dedup document path"):
        verify_update(update)


@pytest.mark.parametrize("dropped_map", ["fingerprints", "files", "prepared"])
def test_dropped_selected_entries_refuse_pointer_changes(archive, selected, dropped_map):
    checkout, expected, _ = selected
    fingerprints = read_registry_document(expected.fingerprints)
    locators = read_registry_document(expected.locators)
    if dropped_map == "fingerprints":
        fingerprints.clear()
    else:
        locators[dropped_map].clear()
    update = RegistryUpdate(
        expected=expected,
        proposed=RegistryPointers(fingerprints=archive.store(fingerprints), locators=archive.store(locators)),
    )
    original = {path: (checkout / path).read_bytes() for path in (FINGERPRINT_POINTER, LOCATOR_POINTER)}

    with pytest.raises(ValueError, match="registry update drops"):
        stage_update(checkout, update, Path("update.json"))

    assert {path: (checkout / path).read_bytes() for path in original} == original
    assert not (checkout / "update.json").exists()


def test_existing_content_address_cannot_be_overwritten_with_different_bytes(archive, selected):
    checkout, expected, _ = selected
    first = publish_update(expected, {}, PopulationLocations(), registry_head=archive.head)
    # An external archive corruption keeps the object name while replacing bytes.
    name = first.proposed.fingerprints.path
    archive.versions[archive.head][name] = b'{"corrupted": true}\n'
    before = archive.head

    with pytest.raises(ValueError, match="Registry bytes changed"):
        publish_update(expected, {}, PopulationLocations(), registry_head=archive.head)

    assert archive.head == before
    assert archive.versions[archive.head][name] == b'{"corrupted": true}\n'
    assert RegistryReference.model_validate_json((checkout / FINGERPRINT_POINTER).read_bytes()) == expected.fingerprints


def test_archive_parent_conflict_leaves_repository_pointers_unchanged(archive, selected):
    checkout, expected, fingerprint = selected
    original = {path: (checkout / path).read_bytes() for path in (FINGERPRINT_POINTER, LOCATOR_POINTER)}
    archive.reject_next_commit = True

    with pytest.raises(RuntimeError, match="archive parent moved"):
        publish_update(expected, {"Source:second": fingerprint}, PopulationLocations(), registry_head=archive.head)

    assert {path: (checkout / path).read_bytes() for path in original} == original


def pointers_with_dedup(archive: RegistryArchive, fingerprint, locators_reference, rows: dict) -> RegistryPointers:
    """Seed the fixed-path dedup document and select it in the pointers."""
    dedup = archive.store(rows, "experiments/post_training/task_curation/datasets/within_source_dedup.json")
    return RegistryPointers(fingerprints=fingerprint, locators=locators_reference, dedup=dedup)


def test_publish_update_registers_merged_dedup_rows_at_the_content_address(archive, selected):
    _, pointers, fingerprint = selected
    registered = {"Source:first": {"receipt": "old"}}
    expected = pointers_with_dedup(archive, pointers.fingerprints, pointers.locators, registered)
    fresh = {"Source:repaired": {"receipt": "fresh"}}
    update = publish_update(
        expected,
        {"Source:second": fingerprint},
        PopulationLocations(),
        registry_head=archive.head,
        dedup_rows=fresh,
    )
    # Post-migration semantics: a changed merge registers at the merged bytes'
    # content address, never in place at the expected pointer's path.
    assert update.proposed.dedup.path == (OBJECT_DIRECTORY / f"{update.proposed.dedup.sha256}.json").as_posix()
    assert update.proposed.dedup.revision != expected.dedup.revision
    merged = read_registry_document(update.proposed.dedup)
    assert merged == {**registered, **fresh}


def test_publish_update_without_dedup_rows_keeps_the_expected_dedup_pointer(archive, selected):
    _, pointers, fingerprint = selected
    expected = pointers_with_dedup(
        archive, pointers.fingerprints, pointers.locators, {"Source:first": {"receipt": "old"}}
    )
    update = publish_update(
        expected,
        {"Source:second": fingerprint},
        PopulationLocations(),
        registry_head=archive.head,
    )
    assert update.proposed.dedup == expected.dedup


def test_verify_update_refuses_a_dedup_path_move(archive, selected):
    _, pointers, fingerprint = selected
    expected = pointers_with_dedup(
        archive, pointers.fingerprints, pointers.locators, {"Source:first": {"receipt": "old"}}
    )
    # Content-addressed fingerprints and locators, so the dedup check is what fires.
    baseline = publish_update(
        expected,
        {"Source:second": fingerprint},
        PopulationLocations(),
        registry_head=archive.head,
        dedup_rows={"Source:first": {"receipt": "old"}},  # an unchanged merge keeps the pointer
    )
    moved = baseline.proposed.dedup.model_copy(update={"path": "experiments/post_training/task_curation/elsewhere.json"})
    update = RegistryUpdate(
        expected=baseline.expected,
        proposed=RegistryPointers(
            fingerprints=baseline.proposed.fingerprints, locators=baseline.proposed.locators, dedup=moved
        ),
    )
    with pytest.raises(ValueError, match="cannot move the dedup document path"):
        registry_update.verify_update(update)


def test_publish_update_refuses_fresh_rows_without_a_registered_dedup_pointer(archive, selected):
    _, pointers, fingerprint = selected
    with pytest.raises(ValueError, match="dedup pointer must be registered"):
        publish_update(
            pointers,
            {"Source:second": fingerprint},
            PopulationLocations(),
            registry_head=archive.head,
            dedup_rows={"Source:repaired": {"receipt": "fresh"}},
        )


def test_stage_update_compares_the_dedup_pointer_it_reads(archive, selected):
    checkout, pointers, fingerprint = selected
    dedup_reference = archive.store(
        {"Source:first": {"receipt": "old"}},
        "experiments/post_training/task_curation/datasets/within_source_dedup.json",
    )
    (checkout / DEDUP_POINTER).parent.mkdir(parents=True, exist_ok=True)
    (checkout / DEDUP_POINTER).write_text(dedup_reference.model_dump_json(indent=2) + "\n")
    expected = RegistryPointers(fingerprints=pointers.fingerprints, locators=pointers.locators, dedup=dedup_reference)
    # A verifiable update: publish_update keeps the dedup pointer and emits
    # content-addressed fingerprints and locators.
    update = publish_update(expected, {"Source:second": fingerprint}, PopulationLocations(), registry_head=archive.head)
    # The worktree carries the same dedup pointer, so the comparison must pass;
    # a stage_update that ignores the dedup field failed every landing here.
    stage_update(checkout, update, Path("proposal.json"))
    proposal = json.loads((checkout / "proposal.json").read_text())
    assert proposal["proposed"]["dedup"] == dedup_reference.model_dump(mode="json")


def test_stage_update_writes_a_moved_dedup_pointer(archive, selected):
    checkout, pointers, fingerprint = selected
    registered = archive.store(
        {"Source:first": {"receipt": "old"}},
        "experiments/post_training/task_curation/datasets/within_source_dedup.json",
    )
    (checkout / DEDUP_POINTER).parent.mkdir(parents=True, exist_ok=True)
    (checkout / DEDUP_POINTER).write_text(registered.model_dump_json(indent=2) + "\n")
    expected = RegistryPointers(fingerprints=pointers.fingerprints, locators=pointers.locators, dedup=registered)
    moved = archive.store(
        {"Source:first": {"receipt": "old"}, "Source:repaired": {"receipt": "fresh"}},
    )
    baseline = publish_update(
        expected, {"Source:second": fingerprint}, PopulationLocations(), registry_head=archive.head
    )
    update = RegistryUpdate(
        expected=baseline.expected,
        proposed=RegistryPointers(
            fingerprints=baseline.proposed.fingerprints, locators=baseline.proposed.locators, dedup=moved
        ),
    )
    stage_update(checkout, update, Path("proposal.json"))
    written = json.loads((checkout / DEDUP_POINTER).read_text())
    assert written["sha256"] == moved.sha256
