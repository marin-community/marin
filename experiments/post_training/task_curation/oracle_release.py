# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind private oracle-filtered releases independently of lexical retention."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pyarrow.parquet as pq
from finestore.rl.curation import (
    CONTROL_FAILED,
    RULED_EXCLUSION,
    OracleFiltrationEvidence,
    OraclePendingExclusionReason,
    PipelineReference,
    WithinSourceDedupEvidence,
)
from huggingface_hub import HfApi, hf_hub_download
from pydantic import BaseModel, ConfigDict, TypeAdapter, model_validator
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.derived_contract import SHAPE_TAGS
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import task_spec_sha256
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.oracle_filter import MechanicalOracleTaskReceipt, OracleExclusionReason, OracleFilterReceipt
from taskcompendium.pipeline.static_retention import NoOracleSourceContext, StaticRetainedTaskReceipt

from experiments.post_training.task_curation.census_binding import bind_actor_census
from experiments.post_training.task_curation.harbor_inspection import native_task_checksums
from experiments.post_training.task_curation.oracle_filter import row_runtime, row_runtime_hash, row_task
from experiments.post_training.task_curation.publication_gate import require_no_restriction_downgrade
from experiments.post_training.task_curation.receipt_shards import write_receipt_shards
from experiments.post_training.task_curation.remediation_binding import stripped_shape_tags
from experiments.post_training.task_curation.retained_release import (
    RETAINED_IMPORT_VERSION,
    RetainedCohort,
    import_retained,
)
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceReference


class OracleFilteredReleaseReceipt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    original_pipeline: PipelineReference
    original_info: SourceInfo
    filtration: OracleFiltrationEvidence
    output_dedup: WithinSourceDedupEvidence

    @model_validator(mode="after")
    def _exact_population(self) -> "OracleFilteredReleaseReceipt":
        evidence, dedup = self.filtration, self.output_dedup
        if evidence.admitted_count:
            raise ValueError("Oracle release binding currently supports only empty outputs")
        if self.source_id != self.original_info.id:
            raise ValueError("Oracle filtration belongs to another source")
        if (self.original_pipeline.source, self.original_pipeline.revision) != (
            evidence.original_release.repo,
            evidence.original_release.revision,
        ):
            raise ValueError("Oracle filtration belongs to another original pin")
        original = self.original_info.within_source_dedup
        if original is None or original.unique_count != evidence.original_count:
            raise ValueError("Oracle filtration does not cover the original retained population")
        for reason in evidence.exclusion_counts:
            OracleExclusionReason(reason)
        if (
            dedup.source_dataset_id,
            dedup.source_revision,
            dedup.converter_version,
            dedup.raw_count,
            dedup.unique_count,
            dedup.within_source_duplicates,
        ) != (
            evidence.filtered_release.repo,
            evidence.filtered_release.revision,
            RETAINED_IMPORT_VERSION,
            evidence.admitted_count,
            evidence.admitted_count,
            0,
        ):
            raise ValueError("Output uniqueness evidence does not cover the filtered pin")
        return self


def _context_digest(build: dict) -> str:
    """The digest a sealed build-job receipt keys the row's build context under."""
    return hashlib.sha256(json.dumps(build, sort_keys=True).encode()).hexdigest()


def _normalized_build_fields(document: dict) -> dict:
    """The task document with the build/image environment fields stripped, per role.

    The resolution equivalence normalizes exactly one field per role: the inline
    Dockerfile build (canonical) and the digest-pinned registry image (published)
    are the same build in two forms; everything else must be byte-identical.
    """
    document = json.loads(json.dumps(document))
    for role in ("environment_requirements", "grader", "verifier"):
        holder = document.get(role)
        if not isinstance(holder, dict):
            continue
        environment = holder.get("environment") if role in {"grader", "verifier"} else holder
        if not isinstance(environment, dict):
            continue
        environment.pop("docker_build", None)
        environment.pop("docker_image", None)
    return document


def verify_build_resolution(task: TaskSpec, row: dict, canonical_row: dict, inventory: dict, bindings: dict) -> None:
    """Prove one row's only delta is its build context resolved to a pinned image.

    The 2026-12-01 repaired-pin ruling (option alpha): row by row, the ONLY
    delta from the canonical task bytes is the docker_build(context) ->
    docker_image(digest) substitution with every other field byte-identical
    after normalizing that one field, the pinned context equals the canonical
    row's build context, and the sealed build-job receipt binds exactly that
    context to exactly that image digest. Any failing row is refused.
    """
    entry = inventory.get(task.id)
    if entry is None:
        raise ValueError(f"Resolution inventory lacks row {task.id}")
    published = json.loads(row["task_spec"])
    canonical = json.loads(canonical_row["task_spec"])
    for role, environment_key in (("actor", "environment_requirements"), ("grader", "grader")):
        bound = entry.get("images", {}).get(role)
        if not isinstance(bound, dict):
            raise ValueError(f"Resolution inventory lacks the {role} image binding for {task.id}")
        pinned = published.get(environment_key)
        original = canonical.get(environment_key)
        if environment_key == "grader":
            pinned = pinned.get("environment") if isinstance(pinned, dict) else None
            original = original.get("environment") if isinstance(original, dict) else None
        if not isinstance(pinned, dict):
            pinned = {}
        if not isinstance(original, dict):
            original = {}
        if pinned.get("docker_build") is not None or original.get("docker_image") is not None:
            raise ValueError(f"Row {task.id} does not resolve its {role} build to a pinned image")
        if not original.get("docker_build") or not pinned.get("docker_image"):
            raise ValueError(f"Row {task.id} lacks its {role} build/image pair")
        if _context_digest(original["docker_build"]) != bound["context_sha256"]:
            raise ValueError(f"Row {task.id}'s pinned context differs from its canonical build context")
        if pinned["docker_image"] != bound["image"]:
            raise ValueError(f"Row {task.id}'s pinned image differs from its inventory binding")
        if bindings.get(bound["context_sha256"]) != bound["image"]:
            raise ValueError(f"The sealed build-job receipt does not bind row {task.id}'s context to its image")
    if _normalized_build_fields(published) != _normalized_build_fields(canonical):
        raise ValueError(f"Row {task.id} changes more than its build substitution")
    if row_runtime_hash(row) != canonical_row.get("runtime") and row_runtime_hash(row) != row_runtime_hash(
        canonical_row
    ):
        raise ValueError(f"Row {task.id}'s runtime differs from its canonical runtime")


def verify_oracle_release(
    evidence: OracleFiltrationEvidence,
    original_cohort: Path,
    oracle_filter: Path,
    output_cohort: Path,
    *,
    source_context: NoOracleSourceContext | None = None,
) -> OracleFilterReceipt:
    """Verify complete source IDs, canonical outcomes and exact published task/runtime bytes."""
    for path, reference in (
        (original_cohort, evidence.original_cohort),
        (oracle_filter, evidence.oracle_filter),
        (output_cohort, evidence.tasks_parquet),
    ):
        if file_sha256(StoragePath(str(path))) != reference.sha256:
            raise ValueError("Oracle publication evidence bytes changed")
    receipt = OracleFilterReceipt.model_validate_json(oracle_filter.read_text())
    if receipt.no_oracle_source != source_context:
        raise ValueError("Oracle publication differs from its independently configured static source context")
    if (receipt.version, receipt.input_cohort_sha256, receipt.input_rows, receipt.conversion_rejections) != (
        evidence.oracle_filter_version,
        evidence.original_cohort.sha256,
        evidence.original_count,
        0,
    ):
        raise ValueError("Canonical oracle receipt belongs to another complete input")
    seen = set()
    canonical_rows: dict[str, dict] = {}
    for batch in pq.ParquetFile(original_cohort).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            canonical_rows[row_task(row).id] = row
            task = row_task(row)
            if task.id in seen or task.id not in receipt.tasks:
                raise ValueError("Original task coverage is duplicated or incomplete")
            entry = receipt.tasks[task.id]
            source_sha = (
                entry.task_sha256
                if isinstance(entry, (MechanicalOracleTaskReceipt, StaticRetainedTaskReceipt))
                else entry.source_task_sha256
            )
            if source_sha != task_spec_sha256(task) or row_runtime_hash(row) != entry.runtime_sha256:
                raise ValueError("Original task/runtime differs from canonical filtration")
            seen.add(task.id)
    if seen != receipt.tasks.keys() or len(seen) != evidence.original_count:
        raise ValueError("Oracle receipt omits original IDs")
    ruled = {entry.task_id: entry for entry in evidence.ruled_exclusions}
    controls = {entry.task_id: entry for entry in evidence.control_verifications}
    for entry in ruled.values():
        receipt_entry = receipt.tasks.get(entry.task_id)
        if receipt_entry is None or not receipt_entry.passed:
            raise ValueError(f"A ruled exclusion removes an unpassing or unknown task: {entry.task_id}")
        for reference in entry.evidence:
            if file_sha256(StoragePath(reference.uri)) != reference.sha256:
                raise ValueError(f"Ruled exclusion evidence bytes changed: {entry.task_id}")
    resolution = evidence.build_resolutions
    inventory: dict[str, dict] = {}
    bindings: dict[str, str] = {}
    if resolution is not None:
        if file_sha256(StoragePath(resolution.inventory.uri)) != resolution.inventory.sha256:
            raise ValueError("Resolution inventory bytes changed")
        if file_sha256(StoragePath(resolution.bindings.uri)) != resolution.bindings.sha256:
            raise ValueError("Build-binding receipt bytes changed")
        inventory = {
            row["id"]: row
            for row in (json.loads(line) for line in StoragePath(resolution.inventory.uri).read_text().splitlines())
        }
        bindings = json.loads(StoragePath(resolution.bindings.uri).read_text())["bindings"]
    kept = set()
    for batch in pq.ParquetFile(output_cohort).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            task = row_task(row)
            if task.id in kept:
                raise ValueError("Published task duplicated")
            if task.id in ruled:
                raise ValueError(f"A ruled exclusion's row is published: {task.id}")
            entry = receipt.tasks.get(task.id)
            if entry is None:
                raise ValueError(f"Oracle filter receipt omits task {task.id}")
            # The 2026-12-01 repaired-pin ruling: unchanged rows keep the canonical
            # byte-level admission; a changed row verifies only through its fresh
            # oracle/noop control pair run at the current bytes.
            unchanged = task_spec_sha256(task) == entry.task_sha256 and row_runtime_hash(row) == entry.runtime_sha256
            if unchanged:
                checksum = native_task_checksums((task,)).get(task.id) if source_context is not None else None
                if not receipt.admits(
                    task, row_runtime(row), source_context=source_context, native_task_checksum=checksum
                ):
                    raise ValueError("Published task/runtime lacks exact canonical admission")
            else:
                control = controls.get(task.id)
                if control is not None:
                    if control.task_sha256 != task_spec_sha256(task) or control.runtime_sha256 != row_runtime_hash(row):
                        raise ValueError(f"Fresh control verifies other bytes: {task.id}")
                    if not control.passing:
                        raise ValueError(f"A published row's fresh control failed: {task.id}")
                    if file_sha256(StoragePath(control.evidence.uri)) != control.evidence.sha256:
                        raise ValueError(f"Fresh control evidence bytes changed: {task.id}")
                elif resolution is not None:
                    verify_build_resolution(task, row, canonical_rows[task.id], inventory, bindings)
                else:
                    raise ValueError(f"Changed bytes without a fresh control: {task.id}")
            kept.add(task.id)
    failed_controls = {entry.task_id for entry in evidence.control_verifications if not entry.passing}
    expected_kept = {tid for tid, entry in receipt.tasks.items() if entry.passed} - set(ruled) - failed_controls
    if kept != expected_kept or len(kept) != evidence.admitted_count:
        raise ValueError("Published subset differs from canonical passing outcomes")
    counts = Counter(
        entry.exclusion_reason.value for entry in receipt.tasks.values() if entry.exclusion_reason is not None
    )
    if ruled:
        counts[RULED_EXCLUSION] = len(ruled)
    if failed_controls:
        counts[CONTROL_FAILED] = len(failed_controls)
        if failed_controls & kept:
            raise ValueError("A row with a failing fresh control is published")
    if dict(counts) != evidence.exclusion_counts:
        raise ValueError("Published exclusions differ from canonical typed outcomes")
    pending = {
        task_id: OraclePendingExclusionReason.INFRASTRUCTURE
        for task_id, entry in receipt.tasks.items()
        if entry.exclusion_reason is OracleExclusionReason.INFRASTRUCTURE
    }
    if {entry.task_id: entry.reason for entry in evidence.pending_exclusions} != pending:
        raise ValueError("Published pending exclusions differ from canonical infrastructure outcomes")
    return receipt


def bind_oracle_filtered_release(
    source: RlDataSource, receipt: OracleFilteredReleaseReceipt
) -> RlDataSource[RetainedCohort]:
    """Select verified output bytes and clear qualification from the previous population."""
    evidence = receipt.filtration
    if source.info.id != receipt.source_id or source.pipeline_reference != receipt.original_pipeline:
        raise ValueError("Oracle release belongs to another configured conversion")
    if (
        source.current_release != evidence.original_release
        or source.info.within_source_dedup != receipt.original_info.within_source_dedup
    ):
        raise ValueError("Oracle release belongs to another original population")
    config = RetainedCohort(
        name=source.name + "-oracle-filtered",
        version=RETAINED_IMPORT_VERSION,
        release=evidence.filtered_release,
        original_dataset=SourceReference(
            evidence.original_release.repo, evidence.original_release.revision, evidence.original_release.url
        ),
        expected_rows=evidence.admitted_count,
        tasks_parquet_sha256=evidence.tasks_parquet.sha256,
        intended_use=source.config.intended_use,
        evidence_url=evidence.validation.uri,
    )
    tags = tuple(tag for tag in source.info.tags if tag not in SHAPE_TAGS)
    if evidence.admitted_count == 0:
        tags = tuple(tag for tag in tags if tag != "deprecated")
        if "excluded" not in tags:
            tags = (*tags, "excluded")
    info = replace(
        source.info,
        current_release=evidence.filtered_release,
        inherited_admission=None,
        dataset=config.dataset,
        count=evidence.admitted_count,
        oracle_filtration=evidence,
        within_source_dedup=receipt.output_dedup,
        lexical_contamination=None,
        grading_environment=None,
        oracle_validation=None,
        oversight=None,
        quality_result=None,
        quality_result_finalization=None,
        quality_result_waiver=None,
        full_content_result_binding=None,
        independent_qc=None,
        converted_examples=None,
        daytona_run_evidence=None,
        tags=tags,
        notes=(
            f"Oracle filtration retained {evidence.admitted_count}/{evidence.original_count}; "
            f"typed exclusions: {dict(evidence.exclusion_counts)}. Evidence: {evidence.validation.uri}. "
            "Earlier qualification and retention accounting are archived in the oracle release receipt. "
            + source.info.notes
        ),
    )
    bound = bind_actor_census(RlDataSource(info=info, config=config, pipeline=import_retained), None)
    require_no_restriction_downgrade(source.info, bound.info, "oracle-filtered release")
    return bound


class OracleReleaseInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    filtration: OracleFiltrationEvidence
    output_dedup: WithinSourceDedupEvidence
    original_cohort: Path
    oracle_filter: Path
    output_cohort: Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    # Source declarations import this module when loading installed release shards.
    from experiments.post_training.task_curation.sources import sources_before_oracle_filtration  # noqa: PLC0415

    sources = sources_before_oracle_filtration()
    inputs = TypeAdapter(list[OracleReleaseInput]).validate_json(args.manifest.read_bytes())
    receipts = {}
    for item in inputs:
        if item.source_id in receipts:
            raise ValueError(f"Duplicate oracle release input: {item.source_id}")
        source = sources[item.source_id]
        receipt = OracleFilteredReleaseReceipt(
            source_id=item.source_id,
            original_pipeline=source.pipeline_reference,
            original_info=stripped_shape_tags(source.info),
            filtration=item.filtration,
            output_dedup=item.output_dedup,
        )
        verify_oracle_release(item.filtration, item.original_cohort, item.oracle_filter, item.output_cohort)
        release = item.filtration.filtered_release
        if not HfApi().repo_info(release.repo, repo_type="dataset", revision=release.revision).private:
            raise ValueError("Oracle-filtered publication is not private")
        published = hf_hub_download(
            repo_id=release.repo, repo_type="dataset", revision=release.revision, filename="tasks.parquet"
        )
        if file_sha256(StoragePath(published)) != item.filtration.tasks_parquet.sha256:
            raise ValueError("Pinned publication differs from the verified output")
        if bind_oracle_filtered_release(source, receipt).current_release != release:
            raise ValueError("Configured oracle release differs from publication")
        receipts[item.source_id] = receipt.model_dump(mode="json")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_receipt_shards(args.output_dir, receipts)


if __name__ == "__main__":
    main()
