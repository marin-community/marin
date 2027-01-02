# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared declaration builder for repaired #155 sources pinned to canonical TaskSpec releases."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from enum import StrEnum
from functools import partial

from finestore.rl.curation import huggingface_dataset_url
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.models import EnvironmentRequirements
from taskcompendium.pipeline.models import IntendedUse
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, ReadTask, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, TaskFormat

REPAIR_COMMIT = "2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9"
PRODUCER_REF = "marin-community/marin-logbooks#155"
UPSTREAM_RECIPE_BUILD_PATH = "Pinned upstream full-train CurationRecipe"
DEFECT_KEY_LISTING_LIMIT = 4
"""Dropped keys a declaration's notes name individually; a larger audit is summarized by reason."""


class ReductionReason(StrEnum):
    """Why a full release holds fewer rows than its upstream source population.

    Every value names a row-level, non-sampling reduction; a #155 rollout-manifest
    subset is provenance only, never a population cap.
    """

    USER_EXCLUDED_ROWS = "user_excluded_rows"
    LICENSE_EXCLUSION = "license_exclusion"
    DEDUPLICATION = "deduplication"
    DECONTAMINATION = "decontamination"
    CONTENT_FILTER = "content_filter"
    FAILED_REPAIR = "failed_repair"
    QC_REJECTED_ROWS = "qc_rejected_rows"
    EVAL_SPLIT_HOLDOUT = "eval_split_holdout"


def validate_population(
    source_id: str,
    *,
    rows: int,
    upstream_rows: int | None,
    filter_reason: ReductionReason | None = None,
) -> None:
    """Fail fast when a declaration is not the full upstream source population.

    ``rows == upstream_rows`` declares the full source. A smaller release requires an explicit
    typed ``ReductionReason`` for its non-sampling reduction; a #155 manifest subset cannot be
    passed off as the population size, and a release cannot declare more rows than upstream.
    A declaration that names no ``upstream_rows`` is not cap-checked: it predates the guard and
    neither claims the full population nor gets the check.
    """
    if upstream_rows is None:
        if rows <= 0:
            raise ValueError(f"{source_id}: rows must be positive, got {rows}")
        return
    if upstream_rows <= 0:
        raise ValueError(f"{source_id}: upstream_rows must be positive, got {upstream_rows}")
    if rows <= 0:
        raise ValueError(f"{source_id}: rows must be positive, got {rows}")
    if rows > upstream_rows:
        raise ValueError(f"{source_id}: declared {rows} rows exceeds full upstream population {upstream_rows}")
    if filter_reason is not None and not isinstance(filter_reason, ReductionReason):
        raise ValueError(
            f"{source_id}: filter_reason must be a ReductionReason, got {filter_reason!r}; "
            "sampling caps such as #155 manifest subsets are not reduction reasons"
        )
    if rows < upstream_rows and filter_reason is None:
        raise ValueError(
            f"{source_id}: declared {rows:,} rows is below the full upstream population {upstream_rows:,}; "
            "record a #155 manifest subset as provenance only and pass an explicit non-sampling "
            "ReductionReason (license exclusion, dedup, decontamination, content filter, failed repair, "
            "or eval-split holdout)"
        )


def require_defects_accounted(
    source_id: str, *, rows: int, upstream_rows: int | None, defect_keys: Mapping[str, str] | None
) -> None:
    """Fail when a declaration's admitted rows leave no room under upstream for its pinned defects."""
    if not defect_keys:
        return
    if upstream_rows is None or rows + len(defect_keys) > upstream_rows:
        raise ValueError(
            f"{source_id}: the declared {rows:,} rows must exclude its {len(defect_keys)} pinned defective tasks"
        )


def defect_note(defect_keys: Mapping[str, str] | None) -> str:
    """The note a source records about the tasks it drops as audited source defects."""
    if not defect_keys:
        return ""
    counts = Counter(defect_keys.values())
    summary = ", ".join(f"{count:,} {reason}" for reason, count in sorted(counts.items()))
    listed = (
        ": " + ", ".join(f"{key} ({reason})" for key, reason in sorted(defect_keys.items()))
        if len(defect_keys) <= DEFECT_KEY_LISTING_LIMIT
        else ""
    )
    return f" {len(defect_keys):,} audited source defects dropped ({summary}){listed}."


def docker_environment(dockerfile: str) -> EnvironmentRequirements:
    """The shellbox environment for a task whose Dockerfile is installed inline."""
    return EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=DockerBuildContext(files=(inline_resource("Dockerfile", dockerfile.encode()),)),
        network=NetworkPolicy.ALLOW,
    )


def license_receipt(source_id, repo, revision, readme_sha256, license_ids, license_line, *, resolved_at):
    return LicenseReceipt(
        source_id=source_id,
        dataset_id=repo,
        revision=revision,
        resolved_at=resolved_at,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{repo}/blob/{revision}/README.md",
                kind="readme_license",
                sha256=readme_sha256,
                license_ids=list(license_ids),
                quoted_lines=[license_line],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def release(
    source_id,
    origin,
    upstream_dataset,
    subset,
    variant,
    upstream_name,
    family,
    tags,
    notes,
    repo,
    revision,
    rows,
    readme_sha256,
    license_ids,
    license_line,
    *,
    upstream_rows: int | None = None,
    release_version,
    resolved_at,
    build_path,
    upstream_url: str | None = None,
    filter_reason: ReductionReason | None = None,
    manifest_subset_rows: int | None = None,
    intended_use: IntendedUse = IntendedUse.TRAIN,
    defect_keys: Mapping[str, str] | None = None,
    read_task: ReadTask | None = None,
):
    validate_population(source_id, rows=rows, upstream_rows=upstream_rows, filter_reason=filter_reason)
    require_defects_accounted(source_id, rows=rows, upstream_rows=upstream_rows, defect_keys=defect_keys)
    if manifest_subset_rows is not None and manifest_subset_rows <= 0:
        raise ValueError(f"{source_id}: manifest_subset_rows must be positive, got {manifest_subset_rows}")
    provenance = (
        f" #155 manifest subset provenance: {manifest_subset_rows:,} distinct rollout keys (provenance only; "
        "not the source population cap)."
        if manifest_subset_rows is not None
        else ""
    )
    cohort = PrebuiltCohort(
        name=source_id.replace(":", "-").replace("/", "-").replace("@", "-").lower(),
        version=release_version,
        repo=repo,
        revision=revision,
        expected_rows=rows,
        intended_use=intended_use,
        defect_keys=frozenset(defect_keys or ()),
    )
    info = SourceInfo(
        origin=origin,
        upstream_dataset=upstream_dataset,
        upstream_name=upstream_name,
        subset=subset,
        variant=variant,
        build_path=build_path,
        data_restriction=DataRestriction.OPEN,
        family=family,
        tags=tags,
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url=upstream_url or huggingface_dataset_url(repo, revision),
        license_receipt=license_receipt(
            source_id, repo, revision, readme_sha256, license_ids, license_line, resolved_at=resolved_at
        ),
        notes=f"{notes}{provenance}{defect_note(defect_keys)} Repair commit {REPAIR_COMMIT}; producer {PRODUCER_REF}.",
    )
    pipeline = (
        import_canonical_prebuilt if read_task is None else partial(import_canonical_prebuilt, read_task=read_task)
    )
    return RlDataSource(info=replace(info, dataset=cohort.dataset), config=cohort, pipeline=pipeline)
