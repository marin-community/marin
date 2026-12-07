# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage a ruled subset's immutable receipt families and fingerprint selection together."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi
from rigging.filesystem.s3_compat import configure_coreweave_s3
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.datasets.oracle_admitted_releases import oracle_admitted_release_receipts
from experiments.post_training.task_curation.datasets.sample_qc_results import sample_qc_receipts
from experiments.post_training.task_curation.ingest_stages.registry_update import (
    pointers_at_revision,
    publish_update,
    receipt_family_head,
    stage_update,
)
from experiments.post_training.task_curation.oracle_admitted_release import (
    OracleAdmittedReleaseReceipt,
    bind_oracle_admitted_release,
)
from experiments.post_training.task_curation.receipt_shards import write_receipt_shards
from experiments.post_training.task_curation.registry import RegistryReference, archive_registry_documents
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification_jobs import require_clean_landed_checkout
from experiments.post_training.task_curation.ruled_subset_overlap import SubsetOverlap
from experiments.post_training.task_curation.ruled_subset_publication import RuledSubsetPublication, held_parent
from experiments.post_training.task_curation.ruled_subset_resurvey import SubsetResurveyResult, select_subset_overlap
from experiments.post_training.task_curation.source_duplicate_ci import fingerprint_input
from experiments.post_training.task_curation.source_population_cache import PopulationLocations
from experiments.post_training.task_curation.sources import sources_before_oracle_filtration

PACKAGE = Path("experiments/post_training/task_curation")


@dataclass(frozen=True)
class ReceiptFamily:
    directory: Path
    rows: dict[str, dict]


def stage_receipt_families(
    checkout: Path, families: tuple[ReceiptFamily, ...], repo: str, parent_revision: str
) -> tuple[Path, ...]:
    """Archive complete families, verify readback and stage only their pinned references."""
    with TemporaryDirectory(prefix="atlas-ruled-subset-") as temporary:
        root = Path(temporary)
        staged, references = root / "staged", root / "references"
        for family in families:
            directory = staged / family.directory
            directory.mkdir(parents=True)
            write_receipt_shards(directory, family.rows)
        archive_registry_documents(
            staged,
            references,
            repo=repo,
            parent_revision=parent_revision,
            commit_message="Record a ruled subset qualification with original observation lineage",
        )
        changed = []
        for pointer in sorted(references.rglob("*.json")):
            relative = pointer.relative_to(references)
            reference = RegistryReference.model_validate_json(pointer.read_bytes())
            target = checkout / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(reference.model_dump_json(indent=2) + "\n")
            changed.append(relative)
        return tuple(changed)


def stage_subset(
    result_ref: ArtifactRef, checkout: Path, proposal: Path, survey_ref: ArtifactRef | None = None
) -> tuple[Path, ...]:
    """Prepare a reviewable pointer update; atlas-push compares all captured heads under its lock."""
    require_clean_landed_checkout()
    result = read_ref(result_ref)
    request = RuledSubsetPublication.model_validate(result["request"])
    source_id = request.deferral.source_id
    if result["source_id"] != source_id or result["new_definition_qualification"] is not False:
        raise ValueError("Ruled subset result belongs to another source or claims a new definition qualification")
    authority = ArtifactRef.model_validate_json(
        (checkout / PACKAGE / "release_stages/definition_qualifications.ref.json").read_text()
    )
    parent = held_parent(request, authority)
    receipt = OracleAdmittedReleaseReceipt.model_validate(result["receipt"])
    if receipt.source_id != source_id or receipt.ruled_subset is None:
        raise ValueError("Ruled subset result lacks its typed parent and unchanged-task binding")
    receipt.verify_ruled_subset()
    if (
        receipt.ruled_subset.parent_receipt != request.parent
        or receipt.ruled_subset.parent_qualification != parent.consumer
    ):
        raise ValueError("Ruled subset result differs from the held canonical parent")
    proof = read_ref(ArtifactRef.model_validate(receipt.ruled_subset.proof.model_dump()))
    if (
        proof["execution_job"] != request.deferral.publication_job
        or proof["producer_revision"] != request.producer_revision
    ):
        raise ValueError("Ruled subset result was not produced by its frozen registered publication job")
    if proof["exclusions"] != [entry.model_dump(mode="json") for entry in request.deferral.required_exclusions]:
        raise ValueError("Ruled subset result changed its exact authorized task exclusions")
    bound = bind_oracle_admitted_release(sources_before_oracle_filtration()[source_id], receipt)
    original_overlap = SubsetOverlap.model_validate(result["overlap"])
    if original_overlap.registry != request.registry:
        raise ValueError("Subset publication changed its frozen registry")
    refreshed = SubsetResurveyResult.model_validate(read_ref(survey_ref)) if survey_ref is not None else None
    overlap = select_subset_overlap(result_ref, source_id, original_overlap, refreshed)
    expected = overlap.registry
    if pointers_at_revision(checkout, "HEAD") != expected:
        raise ValueError("Registry pointers moved; repeat the in-region overlap survey before landing")
    fingerprint = overlap.fingerprint
    if fingerprint.input_sha256 != canonical_sha256(
        fingerprint_input(bound.declaration.model_dump(mode="json")).model_dump(mode="json")
    ):
        raise ValueError("Subset fingerprint belongs to another selected declaration")
    survey = read_ref(ArtifactRef(uri=fingerprint.uri, sha256=fingerprint.sha256))
    if survey["fingerprints"][source_id]["task_count"] != receipt.actor.input.measured_tasks:
        raise ValueError("Subset fingerprint does not measure the complete new population")
    admitted = {key: row.model_dump(mode="json") for key, row in oracle_admitted_release_receipts().items()}
    samples = {key: row.model_dump(mode="json") for key, row in sample_qc_receipts().items()}
    families = (
        ReceiptFamily(
            PACKAGE / "datasets/oracle_admitted_release_receipts",
            {**admitted, source_id: receipt.model_dump(mode="json")},
        ),
        ReceiptFamily(
            PACKAGE / "datasets/sample_qc_receipts", {**samples, source_id: receipt.sample.model_dump(mode="json")}
        ),
    )
    heads = {family.directory.as_posix(): receipt_family_head(checkout, "HEAD", family.directory) for family in families}
    api = HfApi()
    changed = stage_receipt_families(
        checkout,
        families,
        expected.fingerprints.repo,
        api.repo_info(expected.fingerprints.repo, repo_type="dataset").sha,
    )
    update = publish_update(
        expected,
        {source_id: fingerprint},
        PopulationLocations.model_validate(read_ref(overlap.locators)),
        registry_head=api.repo_info(expected.fingerprints.repo, repo_type="dataset").sha,
    ).model_copy(update={"receipt_families": heads})
    stage_update(checkout, update, proposal)
    return (*changed, PACKAGE / "source_fingerprint_index.json", PACKAGE / "source_population_locators.json", proposal)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-ref", type=Path, required=True)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--survey-ref", type=Path)
    args = parser.parse_args()
    configure_coreweave_s3()
    checkout = Path(__file__).resolve().parents[3]
    survey = ArtifactRef.model_validate_json(args.survey_ref.read_text()) if args.survey_ref else None
    for path in stage_subset(
        ArtifactRef.model_validate_json(args.result_ref.read_text()), checkout, args.proposal, survey
    ):
        print(path.as_posix())


if __name__ == "__main__":
    main()
