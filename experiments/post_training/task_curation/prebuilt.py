# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import an already-published TaskCompendium cohort as a runnable source.

A converted dataset is published once and then read back, never regenerated: the
published revision is the artifact a reader and a run both consume. This stage
downloads the pinned revision through the cached Hugging Face login, validates every
row as a task spec under the admission predicates, and records what it admitted.

It converts nothing, so it cannot improve on the published cohort's review; the
source's oversight level and evidence describe the qualification the publish recorded.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.curation import huggingface_dataset_url
from huggingface_hub import hf_hub_download
from marin.execution.lazy import ArtifactStep
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.audit_schema import NORMALIZED_SCHEMA
from taskcompendium.pipeline.conversion import normalization_columns
from taskcompendium.pipeline.models import SourceStatus
from taskcompendium.pipeline.source_processing import SourceProcessingMode

from experiments.post_training.task_curation.calibforge_publish import TASKS_FILENAME
from experiments.post_training.task_curation.campaign import CampaignArtifact, PipelineResult
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.environment_fidelity import missing_environment
from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN, LoweredSpec
from experiments.post_training.task_curation.source import EXCLUDED_TAG, RlDataSource, SourceReference


@dataclass(frozen=True)
class PrebuiltCohort:
    """Where a published cohort lives and how much of it this source expects."""

    name: str
    version: str
    repo: str
    revision: str
    expected_rows: int
    excluded_ids: tuple[str, ...] = ()

    @property
    def dataset(self) -> SourceReference:
        return SourceReference(self.repo, self.revision, huggingface_dataset_url(self.repo, self.revision))

    @property
    def files(self) -> tuple[str, ...]:
        return (TASKS_FILENAME,)


TASK_SPEC_COLUMN = "task_spec"
TASK_SPEC_SHA256_COLUMN = "task_sha256"


def _validate_excluded_ids(config: PrebuiltCohort, seen: set[str]) -> None:
    if len(set(config.excluded_ids)) != len(config.excluded_ids):
        raise ValueError(f"{config.repo}@{config.revision} lists duplicate excluded task IDs")
    missing = sorted(set(config.excluded_ids) - seen)
    if missing:
        raise ValueError(f"{config.repo}@{config.revision} is missing excluded task IDs: {missing}")


def canonical_cohort(config: PrebuiltCohort) -> str:
    """Download a cohort published as canonical task specs, validating every row.

    Rows carrying data this schema never defined fail validation; only their sibling-publisher
    explicit nulls are dropped by the schema upgrade. A cohort whose size differs from the recorded
    count fails here: admitting it would put tasks into training the published cohort never held.
    """
    local = Path(
        hf_hub_download(repo_id=config.repo, repo_type="dataset", filename=TASKS_FILENAME, revision=config.revision)
    )
    seen = set()
    for batch in pq.ParquetFile(local).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            task = TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN])
            if hashlib.sha256(row[TASK_SPEC_COLUMN].encode()).hexdigest() != row[TASK_SPEC_SHA256_COLUMN]:
                raise ValueError(f"Published task differs from its recorded hash: {task.id}")
            if task.id in seen:
                raise ValueError(f"Duplicate published task: {task.id}")
            seen.add(task.id)
            reason = missing_environment(task)
            if reason is not None:
                raise ValueError(f"{task.id}: {reason}")
    if len(seen) != config.expected_rows:
        raise ValueError(f"{config.repo}@{config.revision} has {len(seen)} rows, expected {config.expected_rows}")
    _validate_excluded_ids(config, seen)
    return str(local)


def import_cohort(config: PrebuiltCohort) -> str:
    """Download the pinned cohort, validate every row, and return the local path.

    A row without a usable environment, or a cohort whose size differs from the
    recorded count, fails here: admitting it would put tasks into training that the
    published cohort never qualified.
    """
    local = Path(
        hf_hub_download(repo_id=config.repo, repo_type="dataset", filename=TASKS_FILENAME, revision=config.revision)
    )
    rows = pq.read_table(local).to_pylist()
    if len(rows) != config.expected_rows:
        raise ValueError(f"{config.repo}@{config.revision} has {len(rows)} rows, expected {config.expected_rows}")
    seen = set()
    for row in rows:
        # A lowered row is the rollout envelope: the task spec plus its machine shapes.
        envelope = json.loads(row[LOWERED_TASK_SPEC_COLUMN])
        lowered = LoweredSpec.from_document(envelope)
        if not envelope.get("runtime"):
            raise ValueError(f"{row['path']}: envelope carries no runtime machines")
        reason = missing_environment(lowered.task)
        if reason is not None:
            raise ValueError(f"{row['path']}: {reason}")
        seen.add(lowered.task.id)
    _validate_excluded_ids(config, seen)
    return str(local)


@dataclass(frozen=True)
class PrebuiltImport:
    output_path: str
    cohort: PrebuiltCohort
    mode: SourceProcessingMode
    read_rows: Callable[[Path], list[tuple[TaskSpec, str]]]


def _lowered_rows(local: Path) -> list[tuple[TaskSpec, str]]:
    """The lowered envelopes' tasks: each row is the task spec plus its machine shapes."""
    return [
        (LoweredSpec.from_document(json.loads(row[LOWERED_TASK_SPEC_COLUMN])).task, row["path"])
        for row in _table_rows(local)
    ]


def _canonical_rows(local: Path) -> list[tuple[TaskSpec, str]]:
    """The canonical task specs, re-validated under the admission predicates by ``canonical_cohort``."""
    return [(TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN]), row["path"]) for row in _table_rows(local)]


def _table_rows(local: Path) -> list[dict]:
    return pq.read_table(local).to_pylist()


def import_prebuilt(source: RlDataSource[PrebuiltCohort], options: PipelineOptions) -> ArtifactStep[CampaignArtifact]:
    """Read a published lowered cohort back and admit its tasks."""
    return _prebuilt_artifact(source, options, import_cohort, _lowered_rows)


def import_canonical_prebuilt(
    source: RlDataSource[PrebuiltCohort], options: PipelineOptions
) -> ArtifactStep[CampaignArtifact]:
    """Read a cohort published as canonical task specs back and admit its tasks."""
    return _prebuilt_artifact(source, options, canonical_cohort, _canonical_rows)


def _write_tasks_parquet(local: Path, destination: StoragePath, keep_mask: list[bool]) -> StoragePath:
    tasks_path = destination / TASKS_FILENAME
    if all(keep_mask):
        tasks_path.upload_from(str(local))
        return tasks_path
    filtered_table = pq.read_table(local).filter(pa.array(keep_mask, type=pa.bool_()))
    with tasks_path.open("wb") as handle:
        pq.write_table(filtered_table, handle)
    return tasks_path


def _write_normalized_views(destination: StoragePath, kept_rows: list[tuple[TaskSpec, str]]) -> None:
    tasks = [
        normalization_columns(task.id, task.source, task, None, (), original_path) for task, original_path in kept_rows
    ]
    table = pa.Table.from_pylist(tasks, schema=NORMALIZED_SCHEMA)
    for view in ("normalize", "final"):
        folder = destination / view
        folder.mkdirs(exist_ok=True)
        with (folder / "part-00000.parquet").open("wb") as handle:
            pq.write_table(table, handle)


def _prebuilt_artifact(
    source: RlDataSource[PrebuiltCohort],
    options: PipelineOptions,
    import_cohort_rows: Callable[[PrebuiltCohort], str],
    read_rows: Callable[[Path], list[tuple[TaskSpec, str]]],
) -> ArtifactStep[CampaignArtifact]:
    """Read the published cohort back and admit its tasks."""
    if EXCLUDED_TAG in source.info.tags:
        raise ValueError(f"Published cohort is excluded pending qualification: {source.name}")
    config = source.config
    assert config is not None
    if options.mode is SourceProcessingMode.QUICK:
        raise ValueError(f"A published cohort is imported for admission, not for a quick pass: {source.name}")

    def build_config(context) -> PrebuiltImport:
        return PrebuiltImport(context.output_path, config, options.mode, read_rows)

    def run(invocation: PrebuiltImport) -> CampaignArtifact:
        local = Path(import_cohort_rows(invocation.cohort))
        destination = StoragePath(invocation.output_path)
        destination.mkdirs(exist_ok=True)
        excluded = frozenset(invocation.cohort.excluded_ids)
        all_rows = invocation.read_rows(local)
        keep_mask = [task.id not in excluded for task, _ in all_rows]
        kept_rows = [row for row, keep in zip(all_rows, keep_mask, strict=True) if keep]
        tasks_path = _write_tasks_parquet(local, destination, keep_mask)
        _write_normalized_views(destination, kept_rows)
        excluded_count = len(all_rows) - len(kept_rows)
        manifest = {
            "mode": invocation.mode.value,
            "intended_use": "train",
            "input_rows": len(all_rows),
            "converted_rows": len(kept_rows),
            "admitted_rows": len(kept_rows),
            "rejections": {"excluded": excluded_count} if excluded_count else {},
            "status": "completed",
            "repo": config.repo,
            "revision": config.revision,
            "row_count": len(kept_rows),
            "tasks_sha256": file_sha256(tasks_path),
        }
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return CampaignArtifact(
            status="completed",
            result=PipelineResult(
                status=SourceStatus.COMPLETED,
                outputs={"tasks": str(destination / TASKS_FILENAME)},
                evidence={"manifest": str(destination / "manifest.json")},
                stages=("download", "validate"),
            ),
        )

    return ArtifactStep(
        name=config.name,
        version=config.version,
        artifact_type=CampaignArtifact,
        run=run,
        build_config=build_config,
        deps=(),
    )
