# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seed and sync a regional campaign's ledger records into the consolidated ledger."""

import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum

from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.difficulty.ledger import (
    CLOSURE_MARKER,
    IMPORTS_DIRECTORY,
    LEDGER_VERSION,
    digest,
)
from experiments.post_training.task_curation.difficulty.seal import write_immutable_bytes

LOGGER = logging.getLogger(__name__)
SYNC_WORKERS = 32
ROW_PARTITION_SUFFIX = ".jsonl"


class CollisionPolicy(Enum):
    """How a pass treats a target that already holds different bytes at a name.

    VERIFY fails closed: content-addressed names promise specific bytes, so a
    mismatch is corruption or tampering. RETAIN keeps the earlier record:
    identity-keyed run output legitimately differs across campaigns, and the
    campaign's own first-writer-wins writers keep the first record at a name.
    """

    VERIFY = "verify"
    RETAIN = "retain"


# Ledger record directories whose object names are content addresses: the full
# payload hash for rows, or stable digests of their typed payloads for actions,
# panels, providers, source-repairs, tpu-accounting and repair verifications.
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
# directories are keyed by the build action that produced them.
APPEND_ONLY_DIRECTORIES = (
    "results",
    "escalations",
    "panel-builds",
)
# Protocol-activation records are descriptive campaign documents, not run
# output: each campaign publishes its own activation under a stable name.
DESCRIPTIVE_DIRECTORIES = ("protocol-activations",)
RECORD_DIRECTORIES = CONTENT_ADDRESSED_DIRECTORIES + APPEND_ONLY_DIRECTORIES + DESCRIPTIVE_DIRECTORIES
COLLISION_POLICIES: dict[str, CollisionPolicy] = {
    directory: CollisionPolicy.RETAIN for directory in APPEND_ONLY_DIRECTORIES
}
COLLISION_POLICIES.update({directory: CollisionPolicy.VERIFY for directory in CONTENT_ADDRESSED_DIRECTORIES})
COLLISION_POLICIES.update({directory: CollisionPolicy.VERIFY for directory in DESCRIPTIVE_DIRECTORIES})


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


def directory_objects(root: StoragePath, directory: str) -> list[StoragePath]:
    """List every object under a record directory through one recursive walk."""
    objects = []
    for parent, _subdirectories, filenames in (root / LEDGER_VERSION / directory).walk():
        objects.extend(parent / name for name in filenames)
    return sorted(objects, key=str)


def copy_object(source: StoragePath, target: StoragePath, policy: CollisionPolicy) -> str:
    """Copy one record into the target; return copied, skipped or retained.

    A row partition's payload must hash to its own name, exactly as the seal
    machinery's partition reader requires. Every write goes through the
    immutable writer, which refuses an existing differing object and verifies
    the readback. The policy only decides what a differing existing object
    means: corruption (VERIFY) or an earlier record that stands (RETAIN).
    """
    payload = source.read_bytes()
    if source.name.endswith(ROW_PARTITION_SUFFIX) and target.parent.name == "rows":
        if hashlib.sha256(payload).hexdigest() != source.name.removesuffix(ROW_PARTITION_SUFFIX):
            raise ValueError(f"Ledger partition content hash differs: {source}")
    if target.exists():
        if target.read_bytes() != payload:
            if policy is CollisionPolicy.RETAIN:
                return "retained"
            raise ValueError(f"Target record differs from its source: {target}")
        return "skipped"
    write_immutable_bytes(target, payload)
    return "copied"


def sync_records(source: str, target: str, workers: int = SYNC_WORKERS) -> SyncReport:
    """Copy a ledger's record directories into an unsealed target ledger.

    Refuses a sealed target. Copies are keyed by their path below the source
    root, so passes are idempotent and replay-safe.
    """
    if (StoragePath(target) / LEDGER_VERSION / CLOSURE_MARKER).exists():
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
        policy = COLLISION_POLICIES[directory]
        objects = directory_objects(source_root, directory)

        def copy_one(path: StoragePath, directory: str = directory, policy: CollisionPolicy = policy) -> tuple[str, str]:
            target_path = target_root / path.relative_to(source_root)
            return copy_object(path, target_path, policy), directory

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
    receipt = {"kind": "ledger-sync", "source": source, "target": target, **report.payload()}
    payload = (json.dumps(receipt, sort_keys=True) + "\n").encode()
    write_immutable_bytes(
        StoragePath(target) / LEDGER_VERSION / IMPORTS_DIRECTORY / (digest(receipt) + ".json"),
        payload,
    )


def sync_ledger(source: str, target: str, workers: int = SYNC_WORKERS) -> SyncReport:
    report = sync_records(source, target, workers)
    sync_receipt(source, target, report)
    LOGGER.info("DIFFICULTY_LEDGER_SYNCED %s", json.dumps(report.payload(), sort_keys=True))
    return report
