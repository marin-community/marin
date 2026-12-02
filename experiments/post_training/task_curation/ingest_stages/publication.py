# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish through the maintained retention path and remeasure the private pin."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.curation import (
    ActorCensusInput,
    ContentEvidenceReference,
    ConvertedExamples,
    DatasetRelease,
    DeconReceiptStatus,
    LexicalContaminationEvidence,
    LexicalReceipt,
    LexicalUse,
    NoOracleStaticRetentionEvidence,
    RuledTaskExclusion,
    SourceOrigin,
    SourceUse,
    WithinSourceDedupEvidence,
)
from finestore.rl.status_taxonomy import DataRestriction
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError
from pydantic import BaseModel, ConfigDict
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import DockerBuildExecution, TaskSpec
from taskcompendium.pipeline.static_retention import NoOracleSourceContext

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.catalog_identity import canonical_identity_survey
from experiments.post_training.task_curation.census_binding import (
    ActorCensusReceipt,
    bind_actor_census,
    integrity_summary_for_actor,
    receipt_from_census,
)
from experiments.post_training.task_curation.ingest_registration import IngestAdmission, qualified_source
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.ingest_stages.graph import StageJob, parent_receipt
from experiments.post_training.task_curation.ingest_stages.improve_binding import reconciliation_declare_record
from experiments.post_training.task_curation.ingest_stages.improve_diff import (
    RowChange,
    RowDiffManifest,
    ShardRows,
    improve_declare_record,
    served_rows,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    ImprovementChange,
    IngestConfig,
    IngestMode,
    IngestStage,
    UpstreamPin,
)
from experiments.post_training.task_curation.ingest_stages.licensing import LicenseAssessment
from experiments.post_training.task_curation.ingest_stages.overlap import baseline_survey, review_population
from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.ingest_stages.population import fingerprint_population
from experiments.post_training.task_curation.ingest_stages.qc import QCOutcome
from experiments.post_training.task_curation.ingest_stages.raw_archive import raw_archive
from experiments.post_training.task_curation.ingest_stages.receipts import verify_evidence
from experiments.post_training.task_curation.ingest_stages.ruled_exclusions import load_ruled_exclusions
from experiments.post_training.task_curation.ingest_stages.upstream import StagedUpstream, UpstreamInventory
from experiments.post_training.task_curation.lexical_artifacts import (
    ActorCensus,
    LexicalMeasurements,
    SourceTextPopulation,
)
from experiments.post_training.task_curation.lexical_binding import LexicalMeasurementReceipt
from experiments.post_training.task_curation.oracle_filter import cohort_sha256
from experiments.post_training.task_curation.oversight_binding import bind_derived_oversight
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.published_census import (
    population_documents,
)
from experiments.post_training.task_curation.published_census import (
    population_rows as published_population_rows,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.remediation_binding import (
    PublicationReceipt,
    RetainedReleaseReceipt,
    StaticRetentionBinding,
)
from experiments.post_training.task_curation.remediation_publish import (
    RawSourceArchive,
    ReleasePlan,
    publish_plan,
    read_drop_ids,
    ruled_locators,
    ruled_row_locator,
)
from experiments.post_training.task_curation.retained_census import census_release
from experiments.post_training.task_curation.retained_grading import RetainedGradingReceipt, grading_receipt
from experiments.post_training.task_curation.retention_plan import ImproveCounts, RetentionPlan
from experiments.post_training.task_curation.sample_qc_binding import SampleQCReceipt
from experiments.post_training.task_curation.shared_source_notes import TEST_PATH_DETECTION_GAP
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo
from experiments.post_training.task_curation.source_duplicate_ci import FingerprintReference, fingerprint_input
from experiments.post_training.task_curation.source_population_cache import PopulationLocations
from experiments.post_training.task_curation.static_retention import (
    NO_ORACLE_POLICY,
    collect_static_retention,
)
from experiments.post_training.task_curation.within_source_census import census_source

SOURCE_CONTRACT_ID = "shared-source"
"""The integrity-contract group id the residual-risk note attaches to."""


def shared_source_gap_note(notes: str, group_ids: Iterable[str | None]) -> str:
    """Append the shared-source residual-risk note to a shared-source population's notes.
    Coordinator ruling 2026-11-28: test-path tampering is detection-enforced at
    grading rather than filesystem-blocked; the note states that explicitly and
    cites the tamper-agent QA receipts.
    """
    if SOURCE_CONTRACT_ID in set(group_ids):
        return f"{notes} {TEST_PATH_DETECTION_GAP}".strip()
    return notes


def declaration_notes(
    starting_notes: str | None,
    group_ids: Iterable[str | None],
    substitution: Mapping[str, Any] | None,
) -> str:
    """The published declaration's notes: the starting notes, the shared-source
    residual-risk note, and the judge-substitution protocol difference when the
    conversion's marker rides."""
    notes = shared_source_gap_note("" if starting_notes is None else starting_notes, group_ids)
    if substitution is None:
        return notes
    declared_vars = substitution.get("declared_env_vars")
    declared = ", ".join(str(name) for name in (declared_vars if isinstance(declared_vars, list) else ()))
    return (
        f"{notes} Protocol difference (the source-judge-substitution ruling 2026-11-23): the staged tasks "
        f"declare the OpenAI-compatible judge environment variables ({declared}); the grading environment "
        "routes them to the served Together GLM-5.3-Flash (OPENAI_BASE_URL=api.together.xyz/v1, "
        "JUDGE_MODEL=zai-org/GLM-5.3-Flash, the Together grant as the endpoint credential); the grader "
        "payloads, rubric and contract are untouched."
    )


class DeclarationOutputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input_sha256: str
    outputs: dict[str, ArtifactRef]


def source_restriction(job: StageJob) -> DataRestriction:
    declarations = read_ref(job.inputs.artifacts["starting-declarations"])
    source_id = job.execution.policy.source_id
    if source_id in declarations:
        # Claim-only declarations predate the restriction tier: the legacy default
        # applies (a private source can never lose its tag by falling back).
        return DataRestriction(declarations[source_id].get("data_restriction") or DataRestriction.OPEN.value)
    inventory = UpstreamInventory.model_validate(read_ref(job.inputs.artifacts["stage-upstream/inventory"]))
    return DataRestriction.PRIVATE_ALWAYS if inventory.private else DataRestriction.OPEN


def source_conversion(job: StageJob) -> RlDataSource[CurationRecipe]:
    """Build the original measured source entirely from sealed stage outputs."""
    policy = job.execution.policy
    binding = load_converter(policy.converter_module)
    population = SourceTextPopulation.model_validate(read_ref(job.inputs.artifacts["dedup/population"]))
    census = ActorCensus.model_validate(read_ref(job.inputs.artifacts["census/actor-integrity"]))
    record = census.model_dump(mode="json")
    actor = receipt_from_census(
        record, integrity_summary_for_actor(record, {**record, "summary": census.integrity_contracts})
    )
    converted = read_ref(job.inputs.artifacts["convert/manifest"])
    assessment = LicenseAssessment.model_validate(read_ref(job.inputs.artifacts["license/assessment"]))
    if assessment.receipt is None:
        raise ValueError("Publication requires the original permitted ingest license record")
    recipe = CurationRecipe(
        name=policy.source_id,
        source=HfSource(
            policy.upstream.repository,
            policy.upstream.revision,
            (policy.upstream.path,),
            binding.source_format,
            select=binding.select,
        ),
        convert=binding.convert,
        version=actor.input.converter_version,
        intended_use=policy.intended_use[0],
        controls=binding.controls,
        grader=binding.grader,
    )
    dedup = population.within_source_dedup
    assert dedup is not None
    starting = read_ref(job.inputs.artifacts["starting-declarations"]).get(policy.source_id)
    notes = shared_source_gap_note(
        "" if starting is None else starting["notes"],
        (group.get("id") for group in census.integrity_contracts.get("groups") or ()),
    )
    substitution = job.inputs.artifacts.get("convert/judge-substitution")
    record = read_ref(substitution) if substitution is not None else None
    notes = declaration_notes(
        None if starting is None else starting["notes"],
        (group.get("id") for group in census.integrity_contracts.get("groups") or ()),
        record,
    )
    info = SourceInfo(
        id=policy.source_id,
        origin=SourceOrigin(policy.source_id.split(":", 1)[0]),
        upstream_dataset=policy.source_id.split(":", 1)[1],
        upstream_name=policy.source_id.split(":", 1)[1] if starting is None else starting["upstream_name"],
        build_path="atlas-ingest" if starting is None else starting["build_path"],
        data_restriction=source_restriction(job),
        family=policy.upstream.repository.split("/", 1)[1] if starting is None else starting["family"],
        tags=() if starting is None else tuple(starting["tags"]),
        notes=notes,
        task_format=binding.task_format,
        count=converted["input_rows"],
        license_receipt=assessment.receipt,
        within_source_dedup=WithinSourceDedupEvidence(
            **{
                name: dedup[name]
                for name in ("raw_count", "unique_count", "within_source_duplicates", "drop_manifest_uri")
            },
            source_dataset_id=policy.upstream.repository,
            source_revision=policy.upstream.revision,
            converter_revision=actor.input.converter_revision,
            converter_version=actor.input.converter_version,
            evidence_url=job.inputs.artifacts["dedup/population-stage"].uri,
        ),
        converted_examples=ConvertedExamples(
            count=population.task_count,
            input_rows=converted["input_rows"],
            rejections=converted["rejections"],
            admission_rejections={},
            source_dataset_id=policy.upstream.repository,
            source_revision=policy.upstream.revision,
            converter_revision=actor.input.converter_revision,
            converter_version=actor.input.converter_version,
            evidence_url=job.inputs.artifacts["convert/manifest"].uri,
        ),
    )
    return bind_derived_oversight(
        bind_actor_census(RlDataSource(info=info, config=recipe, pipeline=process_rows), actor), None, None
    )


def retention_plan(
    job: StageJob, population: SourceTextPopulation, root: str
) -> tuple[ReleasePlan, LexicalMeasurementReceipt]:
    report = LexicalMeasurements.model_validate(read_ref(job.inputs.artifacts["lexical/report"]))
    measured = LexicalContaminationEvidence.model_validate(report.measurements[population.source_id])
    use = LexicalUse(job.execution.policy.intended_use[0].value)
    if use is LexicalUse.EVAL:
        ruled_count = len(load_ruled_exclusions(job.execution.policy.source_id))
        measured = measured.model_copy(
            update={
                "receipt": LexicalReceipt(
                    use=use,
                    status=DeconReceiptStatus.BENCHMARK_MEASURED,
                    retained_tasks=population.task_count - ruled_count,
                    dropped_tasks=0,
                    ruled_dropped_tasks=ruled_count,
                    release=None,
                )
            }
        )
    path = StoragePath(root) / "plan.json"
    if path.exists():
        plan = ReleasePlan.model_validate_json(path.read_bytes())
        if plan.task_specs_sha256 != population.task_specs_sha256 or plan.source_id != population.source_id:
            raise ValueError("Retention selection belongs to another population")
    else:
        selection = census_source(
            population, measured.model_dump(mode="json"), prefix_join(root, "selection"), lexical_use=use
        )
        plan = ReleasePlan.model_validate(
            {
                **selection,
                "multiplicities": {str(key): value for key, value in selection["multiplicities"].items()},
                "census_evidence_url": job.inputs.artifacts["census/actor-record"].uri,
                "data_restriction": source_restriction(job),
            }
        )
        seal_manifest(plan.model_dump(mode="json"), str(path))
    original = source_conversion(job)
    assert original.info.actor_census_input is not None
    return plan, LexicalMeasurementReceipt(
        source_id=population.source_id,
        input=original.info.actor_census_input,
        use=use,
        measurement=measured,
    )


@dataclass(frozen=True)
class QualifiedPublication:
    retained: RetainedReleaseReceipt
    population: SourceTextPopulation
    archive: RawSourceArchive | None


def publication_root(job: StageJob) -> str:
    """Recover the fixed publication attempt for these exact stage inputs."""
    attempt_path = StoragePath(job.output_root) / "attempt.json"
    if attempt_path.exists():
        attempt = json.loads(attempt_path.read_bytes())
        if attempt["input_sha256"] != job.inputs.digest():
            raise ValueError("Publication attempt belongs to another stage input")
        root = attempt["root"]
        StoragePath(root).relative_to(StoragePath(job.output_root))
    else:
        root = prefix_join(job.output_root, f"attempts/{uuid4().hex}")
        seal_manifest({"input_sha256": job.inputs.digest(), "root": root}, str(attempt_path))
    return root


def _store_local_copy(source: Path, destination: str) -> None:
    """Copy a locally produced evidence file to its durable regional location."""
    with source.open("rb") as incoming, StoragePath(destination).open("wb", auto_mkdir=True) as outgoing:
        copyfileobj(incoming, outgoing)


def static_retention_binding(
    policy: IngestConfig,
    source_release: DatasetRelease,
    population: SourceTextPopulation,
    actor_input: ActorCensusInput,
    root: str,
) -> StaticRetentionBinding | None:
    """Retain a complete no-oracle population under the standing no-oracle policy.

    Ruling 2026-11-28: a source whose task contracts carry no golden reference ends its
    filtration as No Oracle with a static-retention receipt. A population where any task
    yields a golden reference stays on the strict golden path and records no static
    receipt; its sampled golden controls are the oracle evidence.
    """
    golden = load_converter(policy.converter_module).controls.golden
    if golden is not None and any(
        golden(TaskSpec.model_validate_json(row["task_spec"])) is not None
        for row in published_population_rows(population)
    ):
        return None
    filter_uri = prefix_join(root, "static-retention/oracle-filter.json")
    with TemporaryDirectory(prefix="atlas-static-retention-") as scratch:
        directory = Path(scratch)
        cohort = directory / "cohort.parquet"
        # The shared specs reader is the single glob over the population's shards.
        table = pa.Table.from_pylist(list(published_population_rows(population)))
        with cohort.open("wb") as stream:
            pq.write_table(table, stream, compression="zstd")
        digest = cohort_sha256(cohort)
        context = NoOracleSourceContext(
            source_id=policy.source_id,
            source_release=source_release,
            input_cohort_sha256=digest,
            current_input=actor_input,
            intended_use=SourceUse(policy.intended_use[0].value),
            policy=NO_ORACLE_POLICY,
        )
        collect_static_retention(
            cohort,
            context,
            # The evidence binds the durable regional copy of the exact cohort bytes.
            ContentEvidenceReference(uri=prefix_join(root, "static-retention/cohort.parquet"), sha256=digest),
            directory / "static-retention",
            # These populations execute their original Docker build contexts declaratively;
            # an unresolved-build blocker would misrecord the route the controls just ran.
            docker_build=DockerBuildExecution.DECLARATIVE,
        )
        evidence = NoOracleStaticRetentionEvidence.model_validate_json(
            (directory / "static-retention" / "static-retention-evidence.json").read_text()
        )
        _store_local_copy(cohort, prefix_join(root, "static-retention/cohort.parquet"))
        _store_local_copy(directory / "static-retention" / "oracle-filter.json", filter_uri)
        if file_sha256(StoragePath(filter_uri)) != evidence.oracle_filter.sha256:
            raise ValueError("Stored static-retention filter differs from its receipt")
        evidence = evidence.model_copy(
            update={"oracle_filter": ContentEvidenceReference(uri=filter_uri, sha256=evidence.oracle_filter.sha256)}
        )
        seal_manifest(
            json.loads((directory / "static-retention" / "static-retention.json").read_text()),
            prefix_join(root, "static-retention/static-retention.json"),
        )
        seal_manifest(
            evidence.model_dump(mode="json"), prefix_join(root, "static-retention/static-retention-evidence.json")
        )
    return StaticRetentionBinding(policy=NO_ORACLE_POLICY, evidence=evidence)


def ruled_plan_drop(
    plan: ReleasePlan,
    population: SourceTextPopulation,
    exclusions: tuple[RuledTaskExclusion, ...],
    parent_plan: RetentionPlan | None = None,
    parent_locators: frozenset[str] | None = None,
) -> ReleasePlan:
    """Carry the coordinator's ruled task exclusions into the frozen retention plan.

    A task whose environment or collect is measured broken must not ship: the
    plan carries the typed ``RuledTaskExclusion`` records, the selection drops
    the ruled rows beside the combined lexical/duplicate drops, and the plan's
    ruled-exclusion records bind each typed reason with its sealed evidence
    receipt. Rulings bind the row's upstream locator (``Source.row``), stable
    under the pinned source across converter revisions.

    The ruled locator space is the pinned upstream's own row stamps, so when
    the parent release's bytes are provided (``parent_locators`` — the staged
    upstream rows' ``Source.row`` values) presence is judged THERE: a
    second-order population re-stamps its rows with the parent release's
    positions, whose strings collide with the ruled document's locators while
    naming different rows. A ruled row the parent bytes lack is absent because
    the parent already dropped it (ruling 2026-12-01): with the parent's own
    frozen plan as the witness, it is recorded as applied at the parent —
    ``ruled_applied_at_parent`` carries its typed record and no count shifts.
    The witness must name every absent row, and a ruled row the witness says
    the parent dropped must not be present: either disagreement refuses.
    Without the parent bytes the population's own stamps judge presence (the
    original upstream's own ingest, whose stamps are the ruled space): an
    absent row refuses, and a present row that already sits in the plan's
    combined drops refuses rather than silently shifting the counts.
    """
    excluded = ruled_locators(exclusions)
    if len(exclusions) != len(excluded):
        raise ValueError("Ruled exclusions repeat a row locator")
    locator_to_id = {}
    for task, _runtime in population_documents(population):
        locator_to_id[ruled_row_locator(task)] = task["id"]
    stamps = parent_locators if parent_locators is not None else frozenset(locator_to_id)
    parent_ruled = ruled_locators(parent_plan.ruled_exclusions) if parent_plan is not None else frozenset()
    present = {locator for locator in excluded if locator in stamps}
    absent = excluded - present
    unexplained = absent - parent_ruled
    if unexplained:
        raise ValueError(
            "Ruled exclusions name rows the population lacks and no parent release plan records "
            f"dropping: {sorted(unexplained)}"
        )
    inconsistent = present & parent_ruled
    if inconsistent:
        raise ValueError(
            "Ruled exclusions the parent release's plan records dropping are present in the staged "
            f"bytes: {sorted(inconsistent)}"
        )
    combined = read_drop_ids(plan)
    if present - locator_to_id.keys():
        raise ValueError(
            "Ruled exclusions present in the pinned upstream bytes cannot be matched to the "
            f"population's rows: {sorted(present - locator_to_id.keys())}"
        )
    already = {locator for locator in present if locator_to_id[locator] in combined}
    if already:
        raise ValueError(f"Ruled exclusions overlap the plan's combined drops: {sorted(already)}")
    dropped = tuple(entry for entry in exclusions if entry.task_id in present)
    applied = tuple(entry for entry in exclusions if entry.task_id in absent)
    return plan.model_copy(
        update={
            "retained_count": plan.retained_count - len(dropped),
            "ruled_drop_count": len(dropped),
            "ruled_exclusions": (*plan.ruled_exclusions, *dropped),
            "ruled_applied_at_parent": (*plan.ruled_applied_at_parent, *applied),
        }
    )


def improve_ruled_drop(
    job: StageJob,
    plan: ReleasePlan,
    exclusions: tuple[RuledTaskExclusion, ...],
    served: ShardRows,
    manifest: RowDiffManifest,
) -> ReleasePlan:
    """Carry ruled exclusions into an improve publication's plan (ruling 2026-12-01).

    An improve execution's candidate release drops its ruled rows before the
    retention selection runs, so the rows are absent from the selection's input
    and this plan's own counts cannot carry the drop: the ruled records land as
    ``ruled_applied_at_parent`` — typed, evidence-bound, no count shifts — the
    same semantics a parent-plan witness produced for a second-order repair,
    with the sealed improve-diff manifest as the witness. The ruled locator space
    is the SERVED pin's positions (the space the document binds and the diff
    translates): a locator the served release lacks is inert at this pin, and
    each remaining locator's drop must be witnessed by the manifest's
    ``DROPPED_RULED`` entry — an unwitnessed ruled row that survives refuses, a
    ruled drop the improve never declared as a change class refuses, and a
    manifest that drops rows beyond the ruled document refuses.
    """
    policy = job.execution.policy
    improvement = policy.improvement
    if improvement is None:
        raise ValueError("the improve ruled drop requires an improve policy with a typed improvement block")
    dropped_ids = {row.row_locator for row in manifest.rows if row.change is RowChange.DROPPED_RULED}
    applied: list[RuledTaskExclusion] = []
    for entry in exclusions:
        identity = served.locator_identities.get(entry.task_id)
        if identity is None:
            # The served release never carried this locator: inert at this pin.
            continue
        if identity not in dropped_ids:
            raise ValueError(
                f"RULED_EXCLUSION_MISMATCH: the ruled row {entry.task_id} survives in the candidate "
                "without a DROPPED_RULED entry in the sealed improve-diff manifest"
            )
        applied.append(entry)
    if applied and ImprovementChange.RULED_ROW_EXCLUSION not in improvement.changes:
        raise ValueError(
            "CHANGE_CLASS_REFUSED: the candidate release dropped ruled rows but the improvement "
            "block does not declare the ruled-row-exclusion change class"
        )
    if len(applied) != manifest.dropped_count:
        raise ValueError(
            f"RULED_EXCLUSION_MISMATCH: the sealed improve-diff manifest records {manifest.dropped_count} "
            f"dropped rows but the ruled document names {len(applied)} at this pin"
        )
    return plan.model_copy(
        update={
            "ruled_applied_at_parent": (*plan.ruled_applied_at_parent, *applied),
            "improve_counts": ImproveCounts(
                served_count=manifest.served_count,
                candidate_count=manifest.candidate_count,
                ruled_dropped_at_candidate=len(applied),
            ),
        }
    )


def improve_ruled_witness(job: StageJob) -> tuple[ShardRows, RowDiffManifest] | None:
    """The improve execution's sealed conservation witnesses, when present.

    The convert stage seals the improve-diff manifest and the host stages the
    served release as ``initial_artifacts['served-release']``; together they are
    the proof that the candidate release dropped exactly the ruled rows. A job
    without either (every non-improve execution) yields ``None``.
    """
    served_ref = job.execution.initial_artifacts.get("served-release")
    diff_ref = job.inputs.artifacts.get("convert/improve-diff")
    if served_ref is None or diff_ref is None:
        return None
    return served_rows(served_ref), RowDiffManifest.model_validate(read_ref(diff_ref))


def staged_parent_plan(pin: UpstreamPin) -> RetentionPlan | None:
    """The parent release's own frozen plan, when its published manifest carries one.

    The applied-at-parent verification reads the parent release's published plan
    as the witness that its publication already dropped the ruled rows (ruling
    2026-12-01). A release without a manifest plan — the original oracle wave's
    served releases — yields ``None``: the first-order path keeps its strict
    behavior.
    """
    try:
        path = hf_hub_download(pin.repository, "manifest.json", repo_type="dataset", revision=pin.revision)
    except EntryNotFoundError:
        return None
    document = json.loads(Path(path).read_text())
    return RetentionPlan.model_validate(document["plan"]) if "plan" in document else None


def staged_parent_locators(staged: StagedUpstream, path: str) -> frozenset[str]:
    """The parent release's positional row stamps — the locators the ruled document binds.

    The ruled-exclusion document binds ``tasks.parquet:<index>`` over the pinned
    upstream's file (the served-pin locator rule), and a second-order population
    re-stamps its rows with the parent release's positions, so the plan drop
    judges presence in the parent bytes' positional stamps. The space is
    content-independent: every row position of the staged file yields its stamp,
    whichever envelope shape carries the task.
    """
    reference = staged.files.get(path)
    if reference is None:
        raise ValueError(f"the staged upstream carries no {path} to judge the ruled locator space")
    verify_evidence([reference])
    stamps = set()
    with StoragePath(reference.uri).open("rb") as stream:
        parquet = pq.ParquetFile(stream)
        for index in range(parquet.metadata.num_rows):
            stamps.add(f"{path}:{index}")
    return frozenset(stamps)


def publish_retained(job: StageJob, root: str) -> QualifiedPublication:
    """Publish the selected private pin and measure its retained actor and grader contracts."""
    original = source_conversion(job)
    population = SourceTextPopulation.model_validate(read_ref(job.inputs.artifacts["dedup/population"]))
    plan, measurement = retention_plan(job, population, root)
    exclusions = load_ruled_exclusions(job.execution.policy.source_id)
    if exclusions:
        improve = improve_ruled_witness(job)
        if improve is not None:
            # The improve publication's ruled branch (ruling 2026-12-01): the candidate
            # release already dropped the ruled rows, witnessed by the sealed diff.
            plan = improve_ruled_drop(job, plan, exclusions, *improve)
        else:
            staged = StagedUpstream.model_validate(read_ref(job.inputs.artifacts["stage-upstream/staged"]))
            plan = ruled_plan_drop(
                plan,
                population,
                exclusions,
                staged_parent_plan(job.execution.policy.upstream),
                staged_parent_locators(staged, job.execution.policy.upstream.path),
            )
    archive = None
    if plan.lexical_use is LexicalUse.TRAIN and plan.raw_lexical_count:
        archive = raw_archive(job, original, root)
    assert original.info.license_receipt is not None
    with TemporaryDirectory(prefix="atlas-publish-license-") as temporary:
        index = Path(temporary) / "license.json"
        index.write_text(
            json.dumps({job.execution.policy.source_id: original.info.license_receipt.model_dump(mode="json")})
        )
        publication = PublicationReceipt.model_validate(
            publish_plan(
                plan,
                job.inputs.source_revision,
                prefix_join(root, "publication"),
                original.info.license_receipt,
                archive,
                measurement_receipt=measurement,
                index_path=index,
            )
        )
    census_path = StoragePath(root) / "retained-census.json"
    if census_path.exists():
        census = json.loads(census_path.read_bytes())
    else:
        evidence = job.execution.policy.acceptance_evidence
        census = census_release(
            publication,
            prefix_join(root, f"census-attempts/{uuid4().hex}"),
            job.inputs.source_revision,
            acceptance_job=evidence.job if evidence is not None else None,
            acceptance_cluster=evidence.cluster if evidence is not None else None,
        )
        seal_manifest(census, str(census_path))
    grading_path = StoragePath(root) / "retained-grading.json"
    if grading_path.exists():
        grading = RetainedGradingReceipt.model_validate_json(grading_path.read_bytes())
    else:
        grading = grading_receipt(census, prefix_join(root, f"grading-attempts/{uuid4().hex}"))
        seal_manifest(grading.model_dump(mode="json"), str(grading_path))
    retained_population = SourceTextPopulation.model_validate(census["population"])
    actor = ActorCensusReceipt.model_validate(census["actor"])
    retained = RetainedReleaseReceipt(
        source_id=job.execution.policy.source_id,
        publication=publication,
        actor=actor,
        grading=grading,
        original_pipeline=original.pipeline_reference,
        original_info=original.info,
        retained_dedup=census["dedup"],
        static_retention=static_retention_binding(
            job.execution.policy,
            publication.release,
            retained_population,
            actor.input,
            root,
        ),
    )
    return QualifiedPublication(retained, retained_population, archive)


def publication_fingerprint(
    job: StageJob, qualified: QualifiedPublication, declaration: dict, root: str
) -> dict[str, ArtifactRef]:
    """Reuse overlap only for unchanged bytes; otherwise remeasure the retained population."""
    retained = qualified.retained
    source_id = retained.source_id
    population = SourceTextPopulation.model_validate(read_ref(job.inputs.artifacts["dedup/population"]))
    population_ref = seal_manifest(qualified.population.model_dump(mode="json"), prefix_join(root, "population.json"))
    measured = fingerprint_population(source_id, retained.actor.input, population_ref, region_prefix=job.output_root)
    baseline, locations = baseline_survey(job, read_ref(job.inputs.artifacts["catalog-declarations"]))
    previous = canonical_identity_survey(read_ref(job.inputs.artifacts["fingerprint-overlap/survey"]))
    unchanged_baseline = {key: value for key, value in previous.fingerprints.items() if key != source_id} == {
        key: value for key, value in baseline.fingerprints.items() if key != source_id
    }
    if measured.population.task_specs_sha256 == population.task_specs_sha256 and unchanged_baseline:
        survey = previous.model_copy(update={"fingerprints": {**previous.fingerprints, source_id: measured.fingerprint}})
        survey_ref = seal_manifest(survey.model_dump(mode="json"), prefix_join(root, "survey.json"))
        locations = PopulationLocations.model_validate(read_ref(job.inputs.artifacts["fingerprint-overlap/locators"]))
        prepared = locations.prepared[source_id].model_copy(
            update={"inputs_sha256": canonical_sha256(measured.fingerprint.inputs)}
        )
        locations = measured.locations.model_copy(update={"prepared": {source_id: prepared}})
    else:
        reviewed = review_population(
            job.execution.artifact_root, measured, baseline, locations, prefix_join(root, "retained-overlap")
        )
        survey_ref = reviewed["survey"]
        locations = PopulationLocations.model_validate(read_ref(reviewed["locators"]))
    fingerprint_ref = FingerprintReference(
        uri=survey_ref.uri,
        sha256=survey_ref.sha256,
        input_sha256=canonical_sha256(fingerprint_input(declaration).model_dump(mode="json")),
    )
    return {
        "population": population_ref,
        "fingerprint-reference": seal_manifest(
            fingerprint_ref.model_dump(mode="json"), prefix_join(root, "fingerprint-reference.json")
        ),
        "locators": seal_manifest(locations.model_dump(mode="json"), prefix_join(root, "locators.json")),
    }


def declare_stage(job: StageJob) -> dict[str, ArtifactRef]:
    """Publish, remeasure and seal a qualification for host-side Git landing."""
    regional_worker(job.execution.policy.cluster, job.execution.artifact_root, job.output_root)
    parent_receipt(job.execution, IngestStage.SAMPLE_QC, job.inputs.dependencies[IngestStage.SAMPLE_QC])
    policy = job.execution.policy
    if (
        policy.mode is IngestMode.IMPROVE
        and policy.improvement is not None
        and policy.improvement.changes == (ImprovementChange.BINDING_RECONCILIATION,)
    ):
        # Binding-only: no candidate release exists, so the declare stage verifies the
        # reconciled census binding and seals the record; it never publishes a new
        # qualification (the served version and populations stay unchanged).
        return reconciliation_declare_record(job)
    outputs = publish_qualification(job)
    if policy.mode is IngestMode.IMPROVE:
        outputs.update(improve_declare_record(job))
    return outputs


def publish_qualification(job: StageJob) -> dict[str, ArtifactRef]:
    """Publish after the worker has validated its exact original SAMPLE parent."""
    complete = StoragePath(job.output_root) / "completed.json"
    if complete.exists():
        previous = DeclarationOutputs.model_validate_json(complete.read_bytes())
        if previous.input_sha256 != job.inputs.digest():
            raise ValueError("Completed publication belongs to another stage input")
        verify_evidence(list(previous.outputs.values()))
        return previous.outputs
    root = publication_root(job)
    qualified = publish_retained(job, root)
    retained = qualified.retained
    outcome = QCOutcome.model_validate(read_ref(job.inputs.artifacts["sample-qc/outcome"]))
    sample = None
    if outcome.sample_passed:
        assert outcome.review is not None
        sample = SampleQCReceipt.model_validate(read_ref(outcome.review))
    admission = IngestAdmission(
        source_id=job.execution.policy.source_id, policy=job.execution.policy, retained=retained, sample=sample
    )
    source = qualified_source(admission)
    declaration = source.declaration.model_dump(mode="json")
    starting = read_ref(job.inputs.artifacts["starting-declarations"]).get(admission.source_id)
    changes = {
        "starting": starting,
        "result": declaration,
        "changed_fields": sorted(
            key for key in set(starting or {}) | set(declaration) if (starting or {}).get(key) != declaration.get(key)
        ),
    }
    plan, publication, archive = qualified.retained.publication.plan, qualified.retained.publication, qualified.archive
    outputs = {
        **publication_fingerprint(job, qualified, declaration, root),
        "selection": ArtifactRef(
            uri=plan.combined_drop_manifest_uri, sha256=file_sha256(StoragePath(plan.combined_drop_manifest_uri))
        ),
        "changes": seal_manifest(changes, prefix_join(root, "changes.json")),
        "admission": seal_manifest(admission.model_dump(mode="json"), prefix_join(root, "admission.json")),
        "declaration": seal_manifest(declaration, prefix_join(root, "declaration.json")),
        "private-tasks": ArtifactRef(
            uri=str(StoragePath(publication.specs_output_dir) / "part-000000.parquet"),
            sha256=publication.tasks_parquet_sha256,
        ),
    }
    if archive is not None:
        outputs["raw-archive"] = seal_manifest(
            archive.model_dump(mode="json"), prefix_join(root, "raw-source-archive.json")
        )
    verify_evidence(list(outputs.values()))
    seal_manifest(
        DeclarationOutputs(input_sha256=job.inputs.digest(), outputs=outputs).model_dump(mode="json"), str(complete)
    )
    return outputs
