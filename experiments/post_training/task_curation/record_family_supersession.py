# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record a common-input repair's exact archived output and receipt family pins."""

import argparse
from pathlib import Path

from experiments.post_training.task_curation.declaration_audit import canonical_layer
from experiments.post_training.task_curation.family_supersession import (
    RETAINED_DIRECTORY,
    FamilySupersession,
    SupersededPin,
    append_supersession,
    committed_references,
)
from experiments.post_training.task_curation.ingest_registration import REGISTRATION_DIRECTORY, IngestAdmission
from experiments.post_training.task_curation.registry import RegistryReference, read_registry_document
from experiments.post_training.task_curation.remediation_binding import RetainedReleaseReceipt


def source_reference(checkout: Path, directory: Path, source_id: str) -> RegistryReference:
    matches = [
        ref for ref in committed_references(checkout, directory).values() if source_id in read_registry_document(ref)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one committed receipt pointer for {source_id} in {directory}")
    return matches[0]


def record_source_supersession(checkout: Path, source_id: str, ruling_message_id: str) -> Path:
    admission_ref = source_reference(
        checkout, REGISTRATION_DIRECTORY.relative_to(Path(__file__).resolve().parents[3]), source_id
    )
    retained_ref = source_reference(checkout, RETAINED_DIRECTORY, source_id)
    admission = IngestAdmission.model_validate(read_registry_document(admission_ref)[source_id])
    old = RetainedReleaseReceipt.model_validate(read_registry_document(retained_ref)[source_id])
    layer, families, _, _ = canonical_layer()
    publication, upstream = admission.retained.publication, admission.policy.upstream
    selected = layer.selected.get(source_id)
    if selected is None or (selected.repo, selected.revision) != (publication.repo, publication.revision):
        raise ValueError("Common-input supersession requires the validated repair output to be selected")
    pins = [
        SupersededPin(
            family="retained release receipts",
            dataset_id=old.publication.repo,
            dataset_revision=old.publication.revision,
        )
    ]
    for family, rows in sorted(families.items()):
        pin = rows.get(source_id)
        if pin is not None and (pin.dataset_id, pin.dataset_revision) == (
            old.publication.repo,
            old.publication.revision,
        ):
            pins.append(
                SupersededPin.model_validate(
                    {
                        "family": family,
                        "dataset_id": pin.dataset_id,
                        "dataset_revision": pin.dataset_revision,
                        "converter_version": pin.converter_version,
                    }
                )
            )
    record = FamilySupersession(
        source_id=source_id,
        ruling_message_id=ruling_message_id,
        repair_admission=admission_ref,
        retained_receipt=retained_ref,
        predecessor_repository=upstream.repository,
        predecessor_revision=upstream.revision,
        old_output_repository=old.publication.repo,
        old_output_revision=old.publication.revision,
        repair_output_repository=publication.repo,
        repair_output_revision=publication.revision,
        archived_pins=tuple(pins),
    )
    return append_supersession(checkout, record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--ruling-message-id", required=True)
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[3]
    print(record_source_supersession(checkout, args.source_id, args.ruling_message_id))


if __name__ == "__main__":
    main()
