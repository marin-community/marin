# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read Atlas ingest qualifications through the existing retained-source binding."""

from dataclasses import replace
from functools import cache
from pathlib import Path

from finestore.rl.curation import TaskFormat
from pydantic import BaseModel, ConfigDict

from experiments.post_training.task_curation.datasets.derived_contract_measurements import derived_contract_receipts
from experiments.post_training.task_curation.derived_contract_tags import bind_derived_contract_tags
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding, load_converter
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestMode, UpstreamPin
from experiments.post_training.task_curation.oversight_binding import bind_derived_oversight
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.receipt_shards import receipts_from_documents
from experiments.post_training.task_curation.registry import read_registry_json
from experiments.post_training.task_curation.remediation_binding import (
    RetainedReleaseReceipt,
    bind_retained_release,
    retained_plan_identity,
)
from experiments.post_training.task_curation.sample_qc_binding import (
    SampleQCReceipt,
    bind_sample_result,
    require_sample_qualification,
)
from experiments.post_training.task_curation.source import RlDataSource

REGISTRATION_DIRECTORY = Path(__file__).parent / "datasets/ingest_admissions"


class IngestAdmission(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    policy: IngestConfig
    retained: RetainedReleaseReceipt
    sample: SampleQCReceipt | None = None


def original_recipe(policy: IngestConfig, binding: RowConverterBinding, version: str) -> CurationRecipe:
    """Build the same upstream recipe for publication and admission replay."""
    return CurationRecipe(
        name=policy.source_id,
        source=HfSource(
            repo=policy.upstream.repository,
            revision=policy.upstream.revision,
            files=(policy.upstream.path,),
            format=binding.source_format,
            select=binding.select,
        ),
        convert=binding.convert,
        version=version,
        intended_use=policy.intended_use[0],
        controls=binding.controls,
        grader=binding.grader,
    )


def original_source(record: IngestAdmission) -> RlDataSource[CurationRecipe]:
    recipe = original_recipe(
        record.policy, load_converter(record.policy.converter_module), record.retained.original_pipeline.version
    )
    return RlDataSource(info=record.retained.original_info, config=recipe, pipeline=process_rows)


def qualified_source(record: IngestAdmission) -> RlDataSource:
    if record.source_id != record.policy.source_id or record.source_id != record.retained.source_id:
        raise ValueError("Ingest qualification contains another source identity")
    original = original_source(record)
    retained = bind_retained_release(original, record.retained)
    # A conversion's original blend format is provenance; its private published
    # population now consists of verified TaskSpec rows.
    retained = replace(retained, info=replace(retained.info, task_format=TaskFormat.TASKSPEC, oversight=None))
    if record.sample is not None:
        require_sample_qualification(record.sample)
        # The publication's panel was drawn on the plan's pre-retention input population
        # (the flow samples before the retention decision), so it binds through the plan
        # the same way the selected-source router binds it.
        retained = bind_sample_result(retained, record.sample, retention_plan=retained_plan_identity(record.retained))
    retained = bind_derived_oversight(retained, record.sample, None)
    # The registry rebuild bypasses the selected-source binder pass, so shape
    # tags are assigned here from the measured contract, never inherited from
    # the archived original_info.
    return bind_derived_contract_tags(retained, derived_contract_receipts().get(record.source_id))


def require_repair_lineage(
    previous: RlDataSource | None,
    *,
    upstream: UpstreamPin,
    plan_source_dataset_id: str,
    plan_source_revision: str,
) -> None:
    """A landed repair supersedes the row's previous lineage.

    The strict match — the policy's upstream equals the registered source's dataset —
    covers an unchanged pin. When the lineage drifted, the declared pin moved to the
    repair's own release while the legacy binding kept an older one, the admission still
    applies if its sealed receipt binds the policy's declared conversion input: the same
    superseded-by-repair-admission relation the declaration audit accepts. Anything else
    is a real mismatch and fails.
    """
    if (plan_source_dataset_id, plan_source_revision) == (upstream.repository, upstream.revision):
        return
    dataset = None if previous is None else previous.dataset
    if dataset is None or (dataset.name, dataset.revision) != (upstream.repository, upstream.revision):
        raise ValueError("Repair qualification no longer matches its original Atlas pin")


def registered_sources(sources: dict[str, RlDataSource]) -> dict[str, RlDataSource]:
    """Apply source-specific immutable qualifications after the legacy receipt chains."""
    documents = {path.name: read_registry_json(path) for path in sorted(REGISTRATION_DIRECTORY.glob("*.json"))}
    records = receipts_from_documents(documents, IngestAdmission, "ingest admission")
    result = dict(sources)
    for source_id, record in records.items():
        if record.policy.mode is IngestMode.INGEST and source_id in result:
            raise ValueError("An ingested source now conflicts with another Atlas declaration")
        if record.policy.mode is IngestMode.REPAIR:
            require_repair_lineage(
                result.get(source_id),
                upstream=record.policy.upstream,
                plan_source_dataset_id=record.retained.publication.plan.source_dataset_id,
                plan_source_revision=record.retained.publication.plan.source_revision,
            )
        result[source_id] = qualified_source(record)
    return result


@cache
def repair_admission_source_ids() -> frozenset[str]:
    """The sources a registered repair admission replaces with its retained binding.

    A landed repair supersedes the source's original-admission receipt chains: the
    qualified retained binding is the source's live population, so the legacy
    oracle-admission binding no longer applies (its population is the pre-repair
    one, and a ruled drop or re-pin legitimately moves the source's measured
    state away from it).
    """
    documents = {path.name: read_registry_json(path) for path in sorted(REGISTRATION_DIRECTORY.glob("*.json"))}
    records = receipts_from_documents(documents, IngestAdmission, "ingest admission")
    return frozenset(source_id for source_id, record in records.items() if record.policy.mode is IngestMode.REPAIR)
