# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seed and sync a regional campaign's ledger records into the consolidated ledger."""

import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.difficulty.ledger import (
    IMPORTS_DIRECTORY,
    LEDGER_VERSION,
    digest,
)

LOGGER = logging.getLogger(__name__)
SYNC_WORKERS = 32
# Ledger record directories whose object names are content addresses: the full
# payload hash for rows, or stable digests of their typed payloads for actions,
# panels, providers, source-repairs, tpu-accounting and repair verifications.
# A byte-identical copy is idempotent: an object that already exists with the
# same bytes is a no-op, and one that exists with different bytes is corruption
# that fails closed.
CONTENT_ADDRESSED_DIRECTORIES = (
    "rows",
    "actions",
    "panels",
    "providers",
    "repair-verifications",
    "repair-verifications-parked",
    "source-repairs",
    "tpu-accounting",
)
# Run-output directories whose names are action identities, not content
# addresses: results and escalations are keyed by action id, and panel-builds
# directories are keyed by the build action that produced them. Two campaigns
# can legitimately record different outcomes for the same action identity, and
# the campaign's own writers keep the first record at a name, exactly as the
# importer deduplicates receipts: the earlier record stands.
APPEND_ONLY_DIRECTORIES = (
    "results",
    "escalations",
    "panel-builds",
)
# Protocol-activation records are descriptive campaign documents, not run
# output: each campaign publishes its own activation under a stable name.
DESCRIPTIVE_DIRECTORIES = ("protocol-activations",)
RECORD_DIRECTORIES = CONTENT_ADDRESSED_DIRECTORIES + APPEND_ONLY_DIRECTORIES + DESCRIPTIVE_DIRECTORIES


@dataclass(frozen=True)
class SyncReport:
    """One pass's copied, skipped and retained object counts, per directory.

    ``retained`` counts identity-keyed run output whose colliding name already
    held a different record: the earlier record stands, matching the campaign's
    own first-writer-wins writers and the importer's receipt deduplication.
    """

    copied: dict[str, int]
    skipped: dict[str, int]
    retained: dict[str, int]

    def payload(self) -> dict:
        return {"copied": self.copied, "skipped": self.skipped, "retained": self.retained}


def iter_directory_objects(root: StoragePath, directory: str) -> list[StoragePath]:
    """List every object under a record directory through one recursive walk.

    Directory traversal uses the filesystem's own listing (one paginated walk),
    never per-object existence probes: a seed covers hundreds of thousands of
    objects, and per-object HEAD requests would flood the object store's
    connection budget the same way from any host.
    """
    prefix = root / LEDGER_VERSION / directory
    objects = []
    for parent, _subdirectories, filenames in prefix.walk():
        objects.extend(parent / name for name in filenames)
    return sorted(objects, key=str)


def copy_object(source: StoragePath, target: StoragePath, *, retain_existing: bool = False) -> str:
    """Copy one ledger record; return copied, skipped or retained, or fail closed.

    Content-addressed records must match byte-for-byte when a target object
    already exists: a difference is corruption or tampering. Identity-keyed run
    output instead deduplicates exactly as the campaign's own writers and the
    importer's receipts do: with ``retain_existing`` the earlier record stands.
    """
    payload = source.read_bytes()
    name = source.name
    if name.endswith(".jsonl") and target.parent.name == "rows":
        # Ledger partitions are content-addressed by their full payload hash.
        if hashlib.sha256(payload).hexdigest() != name.removesuffix(".jsonl"):
            raise ValueError(f"Ledger partition content hash differs: {source}")
    if target.exists():
        if target.read_bytes() != payload:
            if retain_existing:
                return "retained"
            raise ValueError(f"Target record differs from its source: {target}")
        return "skipped"
    target.parent.mkdirs()
    target.write_bytes(payload)
    if target.read_bytes() != payload:
        raise ValueError(f"Target readback differs: {target}")
    return "copied"


def sync_records(source: str, target: str, workers: int = SYNC_WORKERS) -> SyncReport:
    """Copy every record object from a source ledger into an unsealed target.

    Content-addressed records are copied byte-for-byte with their hash verified
    against their name — rows by full payload hash, the rest by stable digests
    of their typed payloads — exactly as the importer deduplicates immutable
    receipts: the same evidence lands in the same object, and differing bytes
    at the same name are corruption that fails closed. Identity-keyed run
    output (results, escalations, panel-builds) instead deduplicates exactly as
    the campaign's own first-writer-wins writers do: a colliding name keeps
    the earlier record, and the pass reports it as retained. Evidence URIs
    inside the rows keep pointing at their original cloud: no rollout archive
    or run artifact is copied, only the ledger's own records.

    A sealed source is legal input — the seal forbids appends to that root, not
    reads — so a closed ledger can seed a fresh consolidated namespace. The
    closure marker itself is never copied: only the record directories below
    are ever read, and neither closed.json, budget.json nor the campaign-scoped
    campaign.json and import receipts belong to them. Each pass instead writes
    one digest-named sync receipt into the target's imports directory, which
    also satisfies the controller's imports-present gate.
    """
    if (StoragePath(target) / LEDGER_VERSION / "closed.json").exists():
        raise ValueError(f"Target difficulty ledger is sealed: {target}")
    source_root = StoragePath(source)
    target_root = StoragePath(target)
    copied: dict[str, int] = {}
    skipped: dict[str, int] = {}
    retained: dict[str, int] = {}
    for directory in RECORD_DIRECTORIES:
        copied[directory] = 0
        skipped[directory] = 0
        retained[directory] = 0
        objects = iter_directory_objects(source_root, directory)
        # Identity-keyed run output keeps the earlier record at a colliding
        # name, exactly as the campaign's first-writer-wins writers do.
        retain_existing = directory in APPEND_ONLY_DIRECTORIES

        def copy_one(path: StoragePath, directory: str = directory, retain: bool = retain_existing) -> tuple[str, str]:
            relative = str(path).removeprefix(str(source_root) + "/")
            return copy_object(path, target_root / relative, retain_existing=retain), directory

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for state, name in pool.map(copy_one, objects):
                if state == "copied":
                    copied[name] += 1
                elif state == "retained":
                    retained[name] += 1
                else:
                    skipped[name] += 1
        if copied[directory] or skipped[directory] or retained[directory]:
            LOGGER.info(
                "DIFFICULTY_LEDGER_SYNC_DIRECTORY %s",
                json.dumps(
                    {
                        "directory": directory,
                        "copied": copied[directory],
                        "skipped": skipped[directory],
                        "retained": retained[directory],
                    },
                    sort_keys=True,
                ),
            )
    return SyncReport(copied, skipped, retained)


def sync_receipt(source: str, target: str, report: SyncReport) -> None:
    """Record one idempotent sync pass beside the importer's receipts."""
    receipt = {
        "kind": "ledger-sync",
        "source": source,
        "target": target,
        "copied": report.copied,
        "skipped": report.skipped,
        "retained": report.retained,
    }
    path = StoragePath(target) / LEDGER_VERSION / IMPORTS_DIRECTORY / (digest(receipt) + ".json")
    payload = json.dumps(receipt, sort_keys=True) + "\n"
    path.parent.mkdirs()
    if not path.exists():
        path.write_text(payload)
    elif path.read_text() != payload:
        raise ValueError(f"Sync receipt differs on replay: {path}")


def sync_ledger(source: str, target: str, workers: int = SYNC_WORKERS) -> SyncReport:
    report = sync_records(source, target, workers)
    sync_receipt(source, target, report)
    LOGGER.info("DIFFICULTY_LEDGER_SYNCED %s", json.dumps(report.payload(), sort_keys=True))
    return report
