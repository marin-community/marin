# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish immutable index documents and compare repository pointers at landing."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi
from pydantic import BaseModel, ConfigDict, Field

from experiments.post_training.task_curation.registry import (
    RegistryReference,
    archive_registry_documents,
    read_registry_document,
)
from experiments.post_training.task_curation.source_duplicate_ci import FingerprintReference
from experiments.post_training.task_curation.source_population_cache import PopulationLocations
from infra.marina.apps.rl_data_catalog.server.source_identity import canonical_source_map

REGISTRY_DIRECTORY = Path("experiments/post_training/task_curation")
FINGERPRINT_POINTER = REGISTRY_DIRECTORY / "source_fingerprint_index.json"
LOCATOR_POINTER = REGISTRY_DIRECTORY / "source_population_locators.json"
DEDUP_POINTER = REGISTRY_DIRECTORY / "datasets/within_source_dedup.json"
OBJECT_DIRECTORY = REGISTRY_DIRECTORY / "registry-objects"


class RegistryPointers(BaseModel):
    """The index, locators and dedup receipts selected together by one repository commit.

    ``dedup`` is optional for readers of older commits whose pointer set predates
    the dedup registration; the landing flow stages it on every new proposal.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    fingerprints: RegistryReference
    locators: RegistryReference
    dedup: RegistryReference | None = None


class RegistryUpdate(BaseModel):
    """Compare-and-swap proposal committed beside the replacement pointers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    expected: RegistryPointers
    proposed: RegistryPointers
    receipt_families: dict[str, dict[str, str]] = Field(default_factory=dict, exclude_if=lambda value: not value)


def pointers_at_revision(checkout: Path, revision: str) -> RegistryPointers:
    """Read the committed pair, so untracked or edited pointers cannot pass."""
    return RegistryPointers(
        fingerprints=RegistryReference.model_validate_json(git_file(checkout, revision, FINGERPRINT_POINTER)),
        locators=RegistryReference.model_validate_json(git_file(checkout, revision, LOCATOR_POINTER)),
        dedup=optional_dedup_pointer(checkout, revision),
    )


def git_file(checkout: Path, revision: str, path: Path) -> bytes:
    return subprocess.check_output(["git", "show", f"{revision}:{path.as_posix()}"], cwd=checkout)


def optional_dedup_pointer(checkout: Path, revision: str) -> RegistryReference | None:
    """The dedup pointer at a revision, or None when that revision predates it.

    The pointer file is checked in at every current revision, but older archive
    revisions and test checkouts can predate the dedup registration; a missing
    pointer reads as unselected rather than failing the pointer comparison.
    """
    try:
        return RegistryReference.model_validate_json(git_file(checkout, revision, DEDUP_POINTER))
    except subprocess.CalledProcessError:
        return None


def optional_dedup_pointer_file(checkout: Path) -> RegistryReference | None:
    """The worktree's dedup pointer, or None when the checkout predates the file."""
    try:
        return RegistryReference.model_validate_json((checkout / DEDUP_POINTER).read_bytes())
    except FileNotFoundError:
        return None


def receipt_family_head(checkout: Path, revision: str, directory: Path) -> dict[str, str]:
    """Bind the complete committed pointer family, including its set of parts."""
    if directory.is_absolute() or ".." in directory.parts:
        raise ValueError("Receipt family must be relative to the checkout")
    entries = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", revision, "--", directory.as_posix()], cwd=checkout, text=True
    ).splitlines()
    return {
        name: hashlib.sha256(git_file(checkout, revision, Path(name))).hexdigest()
        for name in entries
        if Path(name).parent == directory and Path(name).match("part-*.json")
    }


def read_fingerprints(reference: RegistryReference) -> dict[str, FingerprintReference]:
    return canonical_source_map(
        {key: FingerprintReference.model_validate(value) for key, value in read_registry_document(reference).items()}
    )


def require_preserved_entries(previous: dict, proposed: dict, label: str) -> None:
    dropped = previous.keys() - proposed.keys()
    if dropped:
        raise ValueError(f"registry update drops {label} entries: {sorted(dropped)}")


def verify_update(update: RegistryUpdate) -> None:
    """Verify new bytes, content-addressed names and a superset of every old map."""
    for old, new in (
        (update.expected.fingerprints, update.proposed.fingerprints),
        (update.expected.locators, update.proposed.locators),
    ):
        if new.repo != old.repo:
            raise ValueError("registry update cannot change the archive repository")
        if new.path != (OBJECT_DIRECTORY / f"{new.sha256}.json").as_posix():
            raise ValueError("registry update must reference content-addressed documents")
    before = read_fingerprints(update.expected.fingerprints)
    after = read_fingerprints(update.proposed.fingerprints)
    require_preserved_entries(before, after, "fingerprint")
    old_locations = PopulationLocations.model_validate(read_registry_document(update.expected.locators))
    new_locations = PopulationLocations.model_validate(read_registry_document(update.proposed.locators))
    require_preserved_entries(old_locations.files, new_locations.files, "file locator")
    require_preserved_entries(old_locations.prepared, new_locations.prepared, "prepared population")
    if update.expected.dedup is not None and update.proposed.dedup is not None:
        if update.proposed.dedup.repo != update.expected.dedup.repo:
            raise ValueError("registry update cannot change the archive repository")
        if update.proposed.dedup != update.expected.dedup:
            # An unchanged dedup pointer is preserved evidence, so the path check is
            # skipped only when nothing new is proposed. A changed pointer keeps the
            # repair landing's fixed-path convention — the document registers in
            # place at its established archive path — and a path move is permitted
            # only to the content address, the migration direction for documents
            # that predate the content-addressed convention.
            if (
                update.proposed.dedup.path != update.expected.dedup.path
                and update.proposed.dedup.path != (OBJECT_DIRECTORY / f"{update.proposed.dedup.sha256}.json").as_posix()
            ):
                raise ValueError(
                    "registry update cannot move the dedup document path: "
                    "a moved dedup document must be content-addressed"
                )
        old_dedup = read_registry_document(update.expected.dedup)
        new_dedup = read_registry_document(update.proposed.dedup)
        require_preserved_entries(old_dedup, new_dedup, "dedup receipt")


def publish_update(
    expected: RegistryPointers,
    fingerprints: dict[str, FingerprintReference],
    locators: PopulationLocations,
    *,
    registry_head: str,
    dedup_rows: dict[str, dict] | None = None,
) -> RegistryUpdate:
    """Append merged content-addressed documents without changing Git pointers.

    The caller measures the current archive head. The existing registry writer's
    parent-commit check refuses an archive race; the caller refreshes and retries.
    Git selection changes only through a separately committed landing proposal.

    ``dedup_rows`` carries the repair execution's fresh dedup receipts keyed by
    canonical source id: the dedup document's new revision merges them over the
    registered rows and the proposed pointers carry the new revision. A caller
    without dedup rows keeps the expected dedup pointer unchanged.
    """
    if expected.fingerprints.repo != expected.locators.repo:
        raise ValueError("fingerprints and locators must share an archive repository")
    merged = read_fingerprints(expected.fingerprints)
    merged.update(canonical_source_map(fingerprints))
    old_locations = PopulationLocations.model_validate(read_registry_document(expected.locators))
    merged_locations = PopulationLocations(
        files={**old_locations.files, **locators.files},
        prepared={**old_locations.prepared, **locators.prepared},
    )
    # The dedup family is one registry document at a fixed archive path, moved by
    # revision (the native admission's stage_dedup_evidence convention): the
    # repair's fresh rows merge over the registered rows and the new revision
    # carries the merged document at the same path. An unchanged merge keeps the
    # expected pointer. The dedup document publishes last, after the
    # content-addressed fingerprints and locators, to keep the published indices.
    documents = []
    for document in (
        {key: reference.model_dump(mode="json") for key, reference in merged.items()},
        merged_locations.model_dump(mode="json"),
    ):
        payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
        name = OBJECT_DIRECTORY / f"{hashlib.sha256(payload).hexdigest()}.json"
        documents.append((name.as_posix(), payload))
    dedup_reference = None
    if dedup_rows:
        if expected.dedup is None:
            raise ValueError("the dedup pointer must be registered before fresh dedup rows can land")
        if expected.dedup.repo != expected.fingerprints.repo:
            raise ValueError("the dedup registry must share the archive repository")
        merged_dedup = {**read_registry_document(expected.dedup), **dedup_rows}
        dedup_payload = (json.dumps(merged_dedup, indent=2, sort_keys=True) + "\n").encode()
        if expected.dedup.sha256 != hashlib.sha256(dedup_payload).hexdigest():
            documents.append((expected.dedup.path, dedup_payload))
        else:
            dedup_reference = expected.dedup
    with TemporaryDirectory(prefix="atlas-ingest-registry-") as temporary:
        root = Path(temporary)
        staged = root / "staged"
        references = root / "references"
        published = []
        missing = []
        api = HfApi()
        if not api.repo_info(repo_id=expected.fingerprints.repo, repo_type="dataset", revision=registry_head).private:
            raise ValueError("registry archive must be private")
        for path_name, payload in documents:
            digest = hashlib.sha256(payload).hexdigest()
            reference = RegistryReference(
                repo=expected.fingerprints.repo,
                revision=registry_head,
                path=path_name,
                sha256=digest,
            )
            # The content-addressed fast path only holds for digest-named files:
            # a file present at head with that name carries those exact bytes.
            # The dedup family's fixed path can exist at head with older bytes.
            content_addressed = Path(path_name).parent == OBJECT_DIRECTORY
            if content_addressed and api.file_exists(
                repo_id=reference.repo, repo_type="dataset", revision=registry_head, filename=reference.path
            ):
                read_registry_document(reference)
                published.append(reference)
                continue
            target = staged / path_name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            missing.append((len(published), path_name))
            published.append(reference)
        if missing:
            archive_registry_documents(
                staged,
                references,
                repo=expected.fingerprints.repo,
                parent_revision=registry_head,
                commit_message="Record immutable Atlas ingest index and locators",
            )
            for index, path_name in missing:
                published[index] = RegistryReference.model_validate_json((references / path_name).read_bytes())
        if dedup_reference is None and dedup_rows:
            dedup_reference = published[2]
        proposed = RegistryPointers(
            fingerprints=published[0],
            locators=published[1],
            dedup=dedup_reference if dedup_reference is not None else expected.dedup,
        )
    update = RegistryUpdate(expected=expected, proposed=proposed)
    verify_update(update)
    return update


def stage_update(checkout: Path, update: RegistryUpdate, proposal: Path) -> None:
    """Prepare a committed compare-and-swap proposal in the author's worktree."""
    proposal = (checkout / proposal).resolve().relative_to(checkout.resolve())
    actual = RegistryPointers(
        fingerprints=RegistryReference.model_validate_json((checkout / FINGERPRINT_POINTER).read_bytes()),
        locators=RegistryReference.model_validate_json((checkout / LOCATOR_POINTER).read_bytes()),
        dedup=optional_dedup_pointer_file(checkout),
    )
    if actual != update.expected:
        raise ValueError("registry pointers moved; rebase and rebuild the update from the new selection")
    verify_update(update)
    for path, reference in (
        (FINGERPRINT_POINTER, update.proposed.fingerprints),
        (LOCATOR_POINTER, update.proposed.locators),
        *(((DEDUP_POINTER, update.proposed.dedup),) if update.proposed.dedup is not None else ()),
    ):
        (checkout / path).write_text(reference.model_dump_json(indent=2) + "\n")
    destination = checkout / proposal
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(update.model_dump_json(indent=2) + "\n")


def check_landing(checkout: Path, base_revision: str, proposal: Path) -> None:
    """Run inside atlas-push's lock after fetching and rebasing onto its target."""
    proposal = (checkout / proposal).resolve().relative_to(checkout.resolve())
    update = RegistryUpdate.model_validate_json(git_file(checkout, "HEAD", proposal))
    for directory, expected in update.receipt_families.items():
        if receipt_family_head(checkout, base_revision, Path(directory)) != expected:
            raise ValueError("Receipt family selection moved; rebase and rebuild the complete qualification update")
    if pointers_at_revision(checkout, base_revision) != update.expected:
        raise ValueError("registry pointers moved; rebase and rebuild the update from the new selection")
    if pointers_at_revision(checkout, "HEAD") != update.proposed:
        raise ValueError("committed registry pointers differ from the compare-and-swap proposal")
    verify_update(update)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ref", required=True)
    parser.add_argument("--proposal", type=Path, required=True)
    args = parser.parse_args()
    checkout = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    check_landing(checkout, args.base_ref, args.proposal)


if __name__ == "__main__":
    main()
