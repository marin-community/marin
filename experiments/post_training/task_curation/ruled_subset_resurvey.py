# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Refresh only a sealed subset's overlap survey after a registry landing race."""

import argparse
from pathlib import Path
from typing import Literal

from iris.cluster.client.job_info import get_job_info
from iris.cluster.types import ResourceSpec
from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Duration
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_deployment import region_deployment
from experiments.post_training.task_curation.ingest_stages.registry_update import RegistryPointers, pointers_at_revision
from experiments.post_training.task_curation.lexical_artifacts import population_for_census
from experiments.post_training.task_curation.oracle_admitted_release import (
    OracleAdmittedReleaseReceipt,
    bind_oracle_admitted_release,
)
from experiments.post_training.task_curation.release_stages import guard
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification_jobs import (
    WorkerSubmission,
    require_clean_landed_checkout,
    submit_worker,
)
from experiments.post_training.task_curation.ruled_subset_evidence import RuledSubsetProof, evidence_document
from experiments.post_training.task_curation.ruled_subset_overlap import SubsetOverlap, measure_subset_overlap
from experiments.post_training.task_curation.ruled_subset_publication import RuledSubsetPublication, held_parent
from experiments.post_training.task_curation.sources import sources_before_oracle_filtration


class SubsetResurveyRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    publication: ArtifactRef
    registry: RegistryPointers
    catalog: ArtifactRef
    artifact_root: str
    cluster: str
    region_prefix: str
    producer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    job_name: str = Field(min_length=1)


class SubsetResurveyResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-ruled-subset-overlap-refresh-v1"] = "atlas-ruled-subset-overlap-refresh-v1"
    publication: ArtifactRef
    source_id: str
    request: SubsetResurveyRequest
    execution_job: str
    producer_revision: str
    overlap: SubsetOverlap


def select_subset_overlap(
    publication: ArtifactRef, source_id: str, original: SubsetOverlap, refreshed: SubsetResurveyResult | None
) -> SubsetOverlap:
    """Accept a fresh registry survey only for the exact unchanged publication."""
    if refreshed is None:
        return original
    request = refreshed.request
    if (
        refreshed.publication != publication
        or request.publication != publication
        or refreshed.source_id != source_id
        or refreshed.execution_job != request.job_name
        or refreshed.producer_revision != request.producer_revision
        or refreshed.overlap.registry != request.registry
    ):
        raise ValueError("Subset overlap refresh differs from its publication, source, execution or registry")
    return refreshed.overlap


def resurvey_receipt(request: SubsetResurveyRequest) -> OracleAdmittedReleaseReceipt:
    """Recheck the fixed publication and its still-active hold without changing payload state."""
    region = StoragePath(region_deployment(request.cluster).region_prefix)
    for reference in (request.publication, request.catalog):
        StoragePath(reference.uri).relative_to(region)
    result = read_ref(request.publication)
    publication = RuledSubsetPublication.model_validate(result["request"])
    if StoragePath(request.region_prefix) != region or publication.region_prefix != request.region_prefix:
        raise ValueError("Subset overlap refresh must remain in the publication's region")
    if not StoragePath(request.artifact_root).relative_to(region):
        raise ValueError("Subset overlap refresh requires its own regional artifact directory")
    if StoragePath(request.artifact_root) == StoragePath(publication.artifact_root):
        raise ValueError("Subset overlap refresh cannot reuse the sealed publication directory")
    repo = Path(__file__).resolve().parents[3]
    authority = ArtifactRef.model_validate_json(
        (repo / "experiments/post_training/task_curation/release_stages/definition_qualifications.ref.json").read_text()
    )
    parent = held_parent(publication, authority)
    receipt = OracleAdmittedReleaseReceipt.model_validate(result["receipt"])
    if (
        result["source_id"] != publication.deferral.source_id
        or receipt.source_id != result["source_id"]
        or result["new_definition_qualification"] is not False
    ):
        raise ValueError("Subset overlap refresh requires the exact non-qualifying source publication")
    if (
        receipt.ruled_subset is None
        or receipt.ruled_subset.parent_qualification != parent.consumer
        or receipt.ruled_subset.parent_receipt != publication.parent
    ):
        raise ValueError("Subset overlap refresh names a foreign qualified parent")
    receipt.verify_ruled_subset()
    proof = RuledSubsetProof.model_validate(evidence_document(receipt.ruled_subset.proof))
    if (
        proof.producer_revision != publication.producer_revision
        or proof.execution_job != publication.deferral.publication_job
        or proof.exclusions != publication.deferral.required_exclusions
    ):
        raise ValueError("Subset overlap refresh differs from the registered publication and ruled rows")
    return receipt


def run_resurvey(request: SubsetResurveyRequest) -> ArtifactRef:
    """Run the existing regional population and overlap scans, with no publication or controls."""
    repo = Path(__file__).resolve().parents[3]
    guard.assert_submission_allowed(repo)
    job = get_job_info()
    if guard.repo_head(repo) != request.producer_revision or job is None or str(job.job_id) != request.job_name:
        raise ValueError("Subset overlap refresh must run at its registered frozen producer")
    receipt = resurvey_receipt(request)
    bound = bind_oracle_admitted_release(sources_before_oracle_filtration()[receipt.source_id], receipt)
    population = population_for_census(receipt.actor.input.evidence_url, receipt.source_id)
    overlap = measure_subset_overlap(
        population,
        bound,
        registry=request.registry,
        catalog=request.catalog,
        artifact_root=request.artifact_root,
        region_prefix=request.region_prefix,
        snapshot_id=canonical_sha256(request.model_dump(mode="json")),
    )
    result = SubsetResurveyResult(
        publication=request.publication,
        source_id=receipt.source_id,
        request=request,
        execution_job=str(job.job_id),
        producer_revision=request.producer_revision,
        overlap=overlap,
    )
    return seal(str(StoragePath(request.artifact_root) / "result.json"), result.model_dump(mode="json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "submit", "run"))
    parser.add_argument("--request-ref", type=Path, required=True)
    parser.add_argument("--request", type=Path)
    args = parser.parse_args()
    configure_coreweave_s3()
    repo = Path(__file__).resolve().parents[3]
    if args.mode == "seal":
        if args.request is None:
            parser.error("seal requires --request")
        request = SubsetResurveyRequest.model_validate_json(args.request.read_text())
        if (
            require_clean_landed_checkout() != request.producer_revision
            or pointers_at_revision(repo, "HEAD") != request.registry
        ):
            raise ValueError("Subset overlap request differs from the landed producer or registry")
        resurvey_receipt(request)
        reference = seal(str(StoragePath(request.artifact_root) / "request.json"), request.model_dump(mode="json"))
        args.request_ref.write_text(reference.model_dump_json() + "\n")
        print(reference.model_dump_json())
        return
    reference = ArtifactRef.model_validate_json(args.request_ref.read_text())
    request = SubsetResurveyRequest.model_validate(read_ref(reference))
    if args.mode == "submit":
        if (
            require_clean_landed_checkout() != request.producer_revision
            or pointers_at_revision(repo, "HEAD") != request.registry
        ):
            raise ValueError("Subset overlap submission differs from its frozen producer or registry")
        resurvey_receipt(request)
        name = submit_worker(
            request,
            WorkerSubmission(
                name=request.job_name.rsplit("/", 1)[-1],
                resources=ResourceSpec(cpu=8, memory="32GiB", disk="200GiB"),
                timeout=Duration.from_hours(2),
                secrets=(),
                references={"subset-resurvey-ref.json": reference},
                command=(
                    "uv",
                    "run",
                    "--frozen",
                    "python",
                    "-m",
                    __spec__.name,
                    "run",
                    "--request-ref",
                    "subset-resurvey-ref.json",
                ),
            ),
        )
        print("SUBMITTED " + name)
        return
    print(run_resurvey(request).model_dump_json())


if __name__ == "__main__":
    main()
