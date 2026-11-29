# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish a ruled subset without repeating its oracle or model observations."""

import argparse
import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.curation import (
    RULED_EXCLUSION,
    ContentEvidenceReference,
    DatasetRelease,
    OracleFiltrationEvidence,
    WithinSourceDedupEvidence,
)
from iris.cluster.client.job_info import get_job_info
from iris.cluster.types import ResourceSpec
from marin.execution.artifact import ArtifactRecord, result_type_name, write_record
from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Duration
from taskcompendium.identity import canonical_sha256
from taskcompendium.pipeline.models import IntendedUse
from taskcompendium.pipeline.source_processing import SourceProcessingMode

from experiments.post_training.task_curation.admission_inventory import inventory_population
from experiments.post_training.task_curation.atlas_deployment import region_deployment
from experiments.post_training.task_curation.census_binding import (
    ActorCensusReceipt,
    integrity_summary_for_actor,
    receipt_from_census,
)
from experiments.post_training.task_curation.datasets.oracle_admitted_releases import oracle_admitted_release_receipts
from experiments.post_training.task_curation.ingest_stages.overlap import baseline_survey_at, review_population
from experiments.post_training.task_curation.ingest_stages.population import fingerprint_population
from experiments.post_training.task_curation.ingest_stages.registry_update import RegistryPointers
from experiments.post_training.task_curation.lexical_artifacts import SourceTextPopulation
from experiments.post_training.task_curation.license_publication import (
    PublishedLicensedPopulation,
    publish_licensed_population,
)
from experiments.post_training.task_curation.oracle_admitted_release import (
    OracleAdmittedReleaseReceipt,
    bind_oracle_admitted_release,
)
from experiments.post_training.task_curation.oracle_release import verify_oracle_release
from experiments.post_training.task_curation.published_census import CensusConfig, measure_population
from experiments.post_training.task_curation.registry import RegistryReference, read_registry_document
from experiments.post_training.task_curation.release_stages import guard
from experiments.post_training.task_curation.release_stages.census import (
    CensusSourceRow,
    declared_binding,
    measure_source,
)
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.package_inputs import derive_package_inputs, ruling_citations
from experiments.post_training.task_curation.release_stages.qualification_catalog import read_qualifications
from experiments.post_training.task_curation.release_stages.reverification_deferral import ReverificationDeferral
from experiments.post_training.task_curation.release_stages.reverification_jobs import (
    WorkerSubmission,
    require_clean_landed_checkout,
    submit_worker,
)
from experiments.post_training.task_curation.retained_census import StoredPopulationInput, stored_spec_population
from experiments.post_training.task_curation.retained_grading import RetainedGradingReceipt, grading_receipt
from experiments.post_training.task_curation.retained_release import RetainedCohort, RetainedImport, run_retained_import
from experiments.post_training.task_curation.ruled_subset_carry import carry_sample, carry_zero_overlap
from experiments.post_training.task_curation.ruled_subset_evidence import RuledSubsetBinding, RuledSubsetProof
from experiments.post_training.task_curation.ruled_subset_population import SubsetPopulation, write_ruled_subset
from experiments.post_training.task_curation.source import RlDataSource
from experiments.post_training.task_curation.source_duplicate_ci import FingerprintReference, fingerprint_input
from experiments.post_training.task_curation.sources import sources_before_oracle_filtration
from experiments.post_training.task_curation.within_source_census import DROP_SCHEMA
from infra.marina.apps.rl_data_catalog.server.source_counts import SourceCounts


class RuledSubsetPublication(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    parent: RegistryReference
    qualification_authority: ArtifactRef
    deferral: ReverificationDeferral
    output_repo: str
    artifact_root: str
    cluster: str
    region_prefix: str
    producer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    registry: RegistryPointers
    catalog: ArtifactRef
    prior_counts: ArtifactRef


def qualified_parent(request: RuledSubsetPublication) -> OracleAdmittedReleaseReceipt:
    """Validate the canonical source, held population and region without reading task payloads."""
    repo = Path(__file__).resolve().parents[3]
    pointer = repo / "experiments/post_training/task_curation/release_stages/definition_qualifications.ref.json"
    if ArtifactRef.model_validate_json(pointer.read_text()) != request.qualification_authority:
        raise ValueError("Ruled subset request differs from the selected qualification authority")
    return held_parent(request, request.qualification_authority)


def held_parent(request: RuledSubsetPublication, authority_ref: ArtifactRef) -> OracleAdmittedReleaseReceipt:
    """Permit an advancing catalog only while this exact source hold and parent remain unchanged."""
    source_id = request.deferral.source_id
    authority = read_qualifications(authority_ref)
    if authority.deferrals.get(source_id) != request.deferral or source_id in authority.deferral_resolutions:
        raise ValueError("Ruled subset publication requires the exact unresolved qualification hold")
    prefix = StoragePath(region_deployment(request.cluster).region_prefix)
    if StoragePath(request.region_prefix) != prefix:
        raise ValueError("Ruled subset artifacts must remain in the registered region")
    if not StoragePath(request.artifact_root).relative_to(prefix):
        raise ValueError("Ruled subset publication requires a dedicated regional artifact directory")
    parent = OracleAdmittedReleaseReceipt.model_validate(read_registry_document(request.parent)[source_id])
    if oracle_admitted_release_receipts().get(source_id) != parent:
        raise ValueError("Ruled subset request differs from the selected canonical parent")
    if parent.actor.input != request.deferral.current_input or parent.static_retention is not None:
        raise ValueError("Ruled subset input differs from its held complete oracle population")
    if parent.full_content is not None:
        raise ValueError("This ruled subset path requires a separate carry proof for whole-source reviews")
    if request.output_repo == parent.filtration.filtered_release.repo:
        raise ValueError("Ruled publication requires a separate immutable subset repository")
    return parent


def regional_copy(reference: ContentEvidenceReference, destination: Path) -> None:
    """Copy and verify an artifact inside the regional worker."""
    digest = hashlib.sha256()
    with StoragePath(reference.uri).open("rb") as source, destination.open("wb") as target:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            target.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != reference.sha256:
        raise ValueError(f"Ruled publication artifact bytes changed: {reference.uri}")


@dataclass(frozen=True)
class PublishedSubset:
    release: DatasetRelease
    publication: PublishedLicensedPopulation
    population: SourceTextPopulation
    identities: SubsetPopulation
    output_cohort: Path
    stored_tasks: ContentEvidenceReference


def publish_subset_payload(
    request: RuledSubsetPublication, parent: OracleAdmittedReleaseReceipt, workspace: Path
) -> PublishedSubset:
    """Publish and read back unchanged retained rows, then render their regional public text."""
    source_id = request.deferral.source_id
    root = StoragePath(request.artifact_root)
    folder = workspace / "publication"
    folder.mkdir()
    previous = workspace / "previous.parquet"
    regional_copy(parent.filtration.tasks_parquet, previous)
    selected = folder / "tasks.parquet"
    subset = write_ruled_subset(previous, selected, parent.actor.input, request.deferral.required_exclusions)
    published = publish_licensed_population(
        source_id,
        request.output_repo,
        folder,
        ("tasks.parquet",),
        body=(
            f"Byte-preserving ruled subset of {parent.filtration.filtered_release.url}. "
            f"Original qualification: {parent.consumer.uri}. "
            "Retained task and runtime bytes are unchanged; no new oracle or model observations."
        ),
        pretty_name=source_id,
        use=parent.intended_use.value,
    )
    release = DatasetRelease(
        repo=request.output_repo,
        revision=published.revision,
        url=f"https://huggingface.co/datasets/{request.output_repo}/tree/{published.revision}",
    )
    specs = root / "specs"
    tasks = specs / "tasks.parquet"
    with selected.open("rb") as source, tasks.open("wb", auto_mkdir=True) as target:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            target.write(chunk)
    population = stored_spec_population(
        StoredPopulationInput(
            source_id, release, str(specs), len(subset.retained), parent.lexical.text_renderer_version
        ),
        str(root / "population"),
        parent.actor.input.converter_revision,
    )
    if population.task_specs_sha256 != subset.task_specs_sha256:
        raise ValueError("Subset public population differs from the published task bytes")
    return PublishedSubset(
        release,
        published,
        population,
        subset,
        selected,
        ContentEvidenceReference(uri=str(tasks), sha256=subset.tasks_parquet_sha256),
    )


@dataclass(frozen=True)
class SubsetActorMeasurements:
    actor: ActorCensusReceipt
    grading: RetainedGradingReceipt


def measure_subset_actor(
    request: RuledSubsetPublication, parent: OracleAdmittedReleaseReceipt, payload: PublishedSubset
) -> SubsetActorMeasurements:
    """Recount every retained actor and grading contract without executing source commands."""
    original = sources_before_oracle_filtration()[request.deferral.source_id]
    if original.dataset is None:
        raise ValueError("The original qualified source lacks its dataset identity")
    source_id = request.deferral.source_id
    root = StoragePath(request.artifact_root)
    release, population, subset = payload.release, payload.population, payload.identities
    census = measure_population(CensusConfig(population.path, str(root / "actor")))
    write_record(
        ArtifactRecord(
            output_path=census.path, result_type=result_type_name(type(census)), result=census.result_payload()
        )
    )
    record = census.model_dump(mode="json")
    actor = receipt_from_census(
        record, integrity_summary_for_actor(record, {**record, "summary": census.integrity_contracts})
    )
    cohort = RetainedCohort(
        source_id,
        parent.actor.input.converter_version,
        release,
        original.dataset,
        len(subset.retained),
        subset.tasks_parquet_sha256,
        IntendedUse(parent.intended_use.value),
        str(root / "qualification.json"),
    )
    normalized = str(root / "normalized")
    run_retained_import(
        RetainedImport(cohort, normalized, SourceProcessingMode.QUICK, None, None, None), taskspec_rows=True
    )
    grading = grading_receipt(
        {"source_id": source_id, "actor": actor.model_dump(mode="json"), "normalized_path": normalized},
        str(root / "grading"),
    )
    return SubsetActorMeasurements(actor, grading)


def survey_subset(request: RuledSubsetPublication, payload: PublishedSubset, bound: RlDataSource) -> dict:
    """Measure the new pin and run overlap gates against the frozen registry selection."""
    root = StoragePath(request.artifact_root)
    population_ref = seal(str(root / "population.json"), payload.population.model_dump(mode="json"))
    measured = fingerprint_population(
        request.deferral.source_id,
        declared_binding(bound.declaration, request.deferral.source_id),
        population_ref,
        region_prefix=request.region_prefix,
    )
    baseline, locations = baseline_survey_at(
        request.registry,
        read_ref(request.catalog),
        request.artifact_root,
        canonical_sha256(request.model_dump(mode="json")),
    )
    outputs = review_population(request.artifact_root, measured, baseline, locations, str(root / "overlap"))
    survey = outputs["survey"]
    fingerprint = FingerprintReference(
        uri=survey.uri,
        sha256=survey.sha256,
        input_sha256=canonical_sha256(
            fingerprint_input(bound.declaration.model_dump(mode="json")).model_dump(mode="json")
        ),
    )
    return {
        "registry": request.registry.model_dump(mode="json"),
        "fingerprint": fingerprint.model_dump(mode="json"),
        "locators": outputs["locators"].model_dump(mode="json"),
    }


def publish_subset(request: RuledSubsetPublication, workspace: Path) -> ArtifactRef:
    """Measure and qualify only the byte-preserving subset authorized by its active hold."""
    guard.assert_submission_allowed(Path(__file__).resolve().parents[3])
    if guard.repo_head(Path(__file__).resolve().parents[3]) != request.producer_revision:
        raise ValueError("Ruled subset worker differs from its frozen producer revision")
    job = get_job_info()
    if job is None or str(job.job_id) != request.deferral.publication_job:
        raise ValueError("Ruled subset publication must execute in its registered regional Iris job")
    source_id = request.deferral.source_id
    parent = qualified_parent(request)
    original = sources_before_oracle_filtration()[source_id]
    bind_oracle_admitted_release(original, parent)
    payload = publish_subset_payload(request, parent, workspace)
    root = StoragePath(request.artifact_root)
    release, published, population = payload.release, payload.publication, payload.population
    subset, selected, tasks = payload.identities, payload.output_cohort, StoragePath(payload.stored_tasks.uri)
    measured_actor = measure_subset_actor(request, parent, payload)
    actor, grading = measured_actor.actor, measured_actor.grading
    proof = RuledSubsetProof(
        source_id=source_id,
        producer_revision=request.producer_revision,
        execution_job=request.deferral.publication_job,
        parent_receipt=request.parent,
        parent_qualification=parent.consumer,
        original_input=parent.actor.input,
        current_input=actor.input,
        original_tasks=parent.filtration.tasks_parquet,
        current_tasks=ContentEvidenceReference(uri=str(tasks), sha256=subset.tasks_parquet_sha256),
        original=subset.original,
        retained=subset.retained,
        exclusions=request.deferral.required_exclusions,
    )
    proof_ref = ContentEvidenceReference.model_validate(
        seal(str(root / "subset-proof.json"), proof.model_dump(mode="json")).model_dump()
    )
    # Census uses the maintained inventory to freeze a current seed-zero panel.
    inventory = inventory_population(population, actor.input, str(root / "inventory"), None)
    sample = carry_sample(parent.sample, inventory, proof_ref, proof, str(root / "sample"))
    lexical = carry_zero_overlap(parent.lexical, proof_ref, proof, str(root / "lexical"))
    drops = root / "dedup/drops.parquet"
    with drops.open("wb", auto_mkdir=True) as stream:
        pq.write_table(pa.Table.from_pylist([], schema=DROP_SCHEMA), stream)
    dedup = WithinSourceDedupEvidence(
        raw_count=population.task_count,
        unique_count=population.task_count,
        within_source_duplicates=0,
        source_dataset_id=release.repo,
        source_revision=release.revision,
        converter_revision=actor.input.converter_revision,
        converter_version=actor.input.converter_version,
        drop_manifest_uri=str(drops),
        evidence_url=str(root / "qualification.json"),
    )
    qualification = seal(
        str(root / "qualification.json"),
        {
            "source_id": source_id,
            "release": release.model_dump(mode="json"),
            "actor": actor.model_dump(mode="json"),
            "grading": grading.model_dump(mode="json"),
            "sample": sample.model_dump(mode="json"),
            "lexical": lexical.model_dump(mode="json"),
            "dedup": dedup.model_dump(mode="json"),
            "subset_proof": proof_ref.model_dump(mode="json"),
            "publication": published.__dict__,
            "oracle_executions": 0,
            "model_requests": 0,
        },
    )
    consumer = ContentEvidenceReference.model_validate(qualification.model_dump())
    counts = dict(parent.filtration.exclusion_counts)
    counts[RULED_EXCLUSION] = counts.get(RULED_EXCLUSION, 0) + len(proof.exclusions)
    filtration = OracleFiltrationEvidence.model_validate(
        {
            **parent.filtration.model_dump(mode="json"),
            "filtered_release": release.model_dump(mode="json"),
            "tasks_parquet": proof.current_tasks.model_dump(mode="json"),
            "admitted_count": population.task_count,
            "exclusion_counts": counts,
            "ruled_exclusions": [
                entry.model_dump(mode="json") for entry in (*parent.filtration.ruled_exclusions, *proof.exclusions)
            ],
            "validation": consumer.model_dump(mode="json"),
        }
    )
    original_tasks, oracle_filter = workspace / "original.parquet", workspace / "oracle-filter.json"
    regional_copy(filtration.original_cohort, original_tasks)
    regional_copy(filtration.oracle_filter, oracle_filter)
    verify_oracle_release(filtration, original_tasks, oracle_filter, selected)
    receipt = OracleAdmittedReleaseReceipt.model_validate(
        {
            **parent.model_dump(mode="json"),
            "filtration": filtration.model_dump(mode="json"),
            "output_dedup": dedup.model_dump(mode="json"),
            "actor": actor.model_dump(mode="json"),
            "grading": grading.model_dump(mode="json"),
            "lexical": lexical.model_dump(mode="json"),
            "sample": sample.model_dump(mode="json"),
            "consumer": consumer.model_dump(mode="json"),
            "full_content": None,
        }
    )
    bound = bind_oracle_admitted_release(original, receipt)
    measured = measure_source(
        CensusSourceRow(source_id, bound.declaration.model_dump(mode="json"), population.path),
        str(root / "counts"),
        request.producer_revision,
        request.region_prefix.rstrip("/") + "/",
        sources_fn=lambda: {source_id: bound},
    )
    counted = derive_package_inputs(
        {"sources": 1, "results": [measured]}, 1, ruling_citations(read_ref(request.prior_counts))
    )
    count_evidence = SourceCounts.model_validate_json(counted.source_counts).sources[0]
    receipt = OracleAdmittedReleaseReceipt.model_validate(
        {
            **receipt.model_dump(mode="json"),
            "ruled_subset": (
                RuledSubsetBinding(
                    parent_receipt=request.parent,
                    parent_qualification=parent.consumer,
                    proof=proof_ref,
                    counts=ContentEvidenceReference.model_validate(measured["static_audit"]),
                    count_evidence=count_evidence,
                ).model_dump(mode="json")
            ),
        }
    )
    receipt.verify_ruled_subset()
    overlap = survey_subset(request, payload, bind_oracle_admitted_release(original, receipt))
    return seal(
        str(root / "result.json"),
        {
            "source_id": source_id,
            "request": request.model_dump(mode="json"),
            "receipt": receipt.model_dump(mode="json"),
            "counts": measured,
            "sample": sample.model_dump(mode="json"),
            "publication": published.__dict__,
            "new_definition_qualification": False,
            "overlap": overlap,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "submit", "run"))
    parser.add_argument("--request-ref", type=Path, required=True)
    parser.add_argument("--request", type=Path)
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.mode == "seal":
        if args.request is None:
            parser.error("seal requires --request")
        revision = require_clean_landed_checkout()
        request = RuledSubsetPublication.model_validate_json(args.request.read_text())
        if request.producer_revision != revision:
            raise ValueError("Subset request differs from the landed producer revision")
        qualified_parent(request)
        reference = seal(str(StoragePath(request.artifact_root) / "request.json"), request.model_dump(mode="json"))
        args.request_ref.write_text(reference.model_dump_json() + "\n")
        print(reference.model_dump_json())
        return
    reference = ArtifactRef.model_validate_json(args.request_ref.read_text())
    request = RuledSubsetPublication.model_validate(read_ref(reference))
    if args.mode == "submit":
        if require_clean_landed_checkout() != request.producer_revision:
            raise ValueError("Subset submission differs from its frozen executable producer")
        qualified_parent(request)
        print(
            "SUBMITTED "
            + submit_worker(
                request,
                WorkerSubmission(
                    name=request.deferral.publication_job.rsplit("/", 1)[-1],
                    resources=ResourceSpec(cpu=8, memory="32GiB", disk="200GiB"),
                    timeout=Duration.from_hours(2),
                    secrets=(),
                    references={"subset-publication-ref.json": reference},
                    command=(
                        "uv",
                        "run",
                        "--frozen",
                        "python",
                        "-m",
                        __spec__.name,
                        "run",
                        "--request-ref",
                        "subset-publication-ref.json",
                    ),
                ),
            )
        )
        return
    with tempfile.TemporaryDirectory(prefix="ruled-subset-") as workspace:
        print(publish_subset(request, Path(workspace)).model_dump_json())


if __name__ == "__main__":
    main()
