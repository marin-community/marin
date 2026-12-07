# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One-time migration: grading census receipts record durable evidence paths.

The projection refresh gave the actor census inputs durable ``s3://`` evidence
URLs (the workspace-evidence migration), but the grading census receipts'
inputs — which measure the SAME census artifact and must stay identical to the
actor inputs — still recorded the ephemeral ``/workspace/census/`` paths. The
``bind_grading_census`` equality therefore failed on ``evidence_url`` alone and
sources served Excluded with a grading-census blocker despite intact censuses.

This migration rewrites each affected grading receipt's ``input.evidence_url``
to the source's durable actor URL (verified to exist), refusing any receipt
whose input differs from the actor input on any other field (a genuinely stale
receipt is a different problem, not this migration). The corrected documents
are archived into the registry and the in-repo pointer documents are updated,
mirroring the daytona-family migration.
"""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.datasets.grading_measurements import (
    grading_census_receipts,
)
from experiments.post_training.task_curation.registry import (
    RegistryReference,
    archive_registry_documents,
    read_registry_document,
)
from experiments.post_training.task_curation.sources import all_sources

FAMILY_DIRECTORY = Path("experiments/post_training/task_curation/datasets/grading_census_receipts")
MIGRATION_RECEIPT = Path(__file__).with_name("datasets") / "grading-evidence-migration-receipt.json"


def corrections(checkout: Path) -> dict[str, dict]:
    """The grading receipts to correct, keyed by registry document path.

    A receipt qualifies only when its input matches the source's actor census
    input on every field except ``evidence_url`` and the actor's URL is durable.
    Anything else refuses: a genuinely stale receipt is a different problem.
    """
    sources = all_sources()
    receipts = grading_census_receipts()
    corrections: dict[str, dict] = {}
    for source_id, source in sorted(sources.items()):
        actor = source.info.actor_census_input
        receipt = receipts.get(source_id)
        if actor is None or receipt is None:
            continue
        actor_json = actor.model_dump(mode="json")
        receipt_json = receipt.input.model_dump(mode="json")
        diffs = [field for field in actor_json if actor_json[field] != receipt_json.get(field)]
        if diffs == [] or diffs != ["evidence_url"]:
            continue
        durable = actor_json["evidence_url"]
        if not durable.startswith("s3://"):
            raise ValueError(f"{source_id}: the actor evidence URL is not durable: {durable}")
        if not StoragePath(durable).exists():
            raise ValueError(f"{source_id}: the durable actor evidence URL does not exist: {durable}")
        corrections[source_id] = {
            "document": None,
            "from": receipt_json["evidence_url"],
            "to": durable,
            "measured_tasks": receipt_json["measured_tasks"],
        }
    if not corrections:
        raise ValueError("no grading receipt carries the workspace-evidence drift")
    return corrections


def apply(checkout: Path) -> dict:
    """Correct the affected grading receipts, archive them, update the pointers."""
    plan = corrections(checkout)
    assigned: dict[str, str] = {}
    references_root = checkout / FAMILY_DIRECTORY
    pointer_documents: dict[str, dict] = {}
    for pointer_path in sorted(references_root.glob("part-*.json")):
        reference = RegistryReference.model_validate_json(pointer_path.read_bytes())
        document = read_registry_document(reference)
        affected = sorted(set(plan) & set(document))
        if not affected:
            continue
        pointer_documents[reference.path] = document
        for source_id in affected:
            if assigned.get(source_id):
                raise ValueError(f"{source_id} is carried by more than one pointer document")
            assigned[source_id] = reference.path
    missing = sorted(set(plan) - set(assigned))
    if missing:
        raise ValueError(f"Expected one committed pointer per affected source: {missing} missing")
    for registry_path, document in pointer_documents.items():
        for source_id in sorted(set(plan) & set(document)):
            receipt = document[source_id]
            receipt["input"]["evidence_url"] = plan[source_id]["to"]
            document[source_id] = receipt
            plan[source_id]["document"] = registry_path
    staged_root = checkout / ".migration-staging" / "grading-evidence"
    staged_root.mkdir(parents=True, exist_ok=True)
    staged_payloads: dict[str, bytes] = {}
    for registry_path, document in pointer_documents.items():
        payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
        staged_payloads[registry_path] = payload
        target = staged_root / registry_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    first_pointer = next(
        RegistryReference.model_validate_json(p.read_bytes()) for p in references_root.glob("part-*.json")
    )
    # The parent is the registry's CURRENT main head: concurrent registry updates
    # (other lanes' pointer publishes) advance it past the pointers' revisions.
    parent = HfApi().repo_info(repo_id=first_pointer.repo, repo_type="dataset").sha
    commit = archive_registry_documents(
        staged_root,
        references_root,
        repo=first_pointer.repo,
        parent_revision=parent,
        commit_message="Grading census receipts record durable evidence paths",
    )
    # The reader reads the FAMILY directory's pointer files: rewrite the touched
    # pointers' revision and digest to the archived commit's values.
    for pointer_path in sorted(references_root.glob("part-*.json")):
        reference = RegistryReference.model_validate_json(pointer_path.read_bytes())
        if reference.path not in staged_payloads:
            continue
        payload = staged_payloads[reference.path]
        updated = RegistryReference(
            repo=reference.repo,
            revision=commit,
            path=reference.path,
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        pointer_path.write_text(updated.model_dump_json(indent=2) + "\n")
    receipt = {
        "corrected": plan,
        "note": (
            "The grading census receipts' inputs must stay identical to the actor census inputs "
            "(bind_grading_census compares every field); the projection refresh gave the actor inputs "
            "durable s3 evidence URLs and this migration applies the same URLs to the grading receipts."
        ),
    }
    MIGRATION_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path.cwd())
    args = parser.parse_args()
    receipt = apply(args.checkout)
    print(json.dumps({"corrected": sorted(receipt["corrected"])}, indent=2))


if __name__ == "__main__":
    main()
