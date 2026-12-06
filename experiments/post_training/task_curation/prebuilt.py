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

    @property
    def dataset(self) -> SourceReference:
        return SourceReference(self.repo, self.revision, huggingface_dataset_url(self.repo, self.revision))

    @property
    def files(self) -> tuple[str, ...]:
        return (TASKS_FILENAME,)


TASK_PATH_COLUMN = "path"
TASK_SPEC_COLUMN = "task_spec"
TASK_SPEC_SHA256_COLUMN = "task_sha256"


def import_canonical_cohort(config: PrebuiltCohort) -> str:
    """Download a cohort published as canonical task specs, validating every row.

    A cohort whose size differs from the recorded count, or whose rows fail schema or hash
    validation, fails here: admitting it would put tasks into training the published cohort never held.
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
    for row in rows:
        # A lowered row is the rollout envelope: the task spec plus its machine shapes.
        envelope = json.loads(row[LOWERED_TASK_SPEC_COLUMN])
        lowered = LoweredSpec.from_document(envelope)
        if not envelope.get("runtime"):
            raise ValueError(f"{row[TASK_PATH_COLUMN]}: envelope carries no runtime machines")
        reason = missing_environment(lowered.task)
        if reason is not None:
            raise ValueError(f"{row[TASK_PATH_COLUMN]}: {reason}")
    return str(local)


@dataclass(frozen=True)
class _PublishedFormat:
    """Paired validator and row reader for a published cohort parquet layout."""

    download_and_validate: Callable[[PrebuiltCohort], str]
    read_rows: Callable[[Path], list[tuple[TaskSpec, str]]]


@dataclass(frozen=True)
class PrebuiltImport:
    output_path: str
    cohort: PrebuiltCohort
    mode: SourceProcessingMode
    published_format: _PublishedFormat


def _lowered_rows(local: Path) -> list[tuple[TaskSpec, str]]:
    """The lowered envelopes' tasks: each row is the task spec plus its machine shapes."""
    return [
        (LoweredSpec.from_document(json.loads(row[LOWERED_TASK_SPEC_COLUMN])).task, row[TASK_PATH_COLUMN])
        for row in _table_rows(local)
    ]


def _canonical_rows(local: Path) -> list[tuple[TaskSpec, str]]:
    """Parse canonical task specs from a validated parquet file."""
    return [(TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN]), row[TASK_PATH_COLUMN]) for row in _table_rows(local)]


def _table_rows(local: Path) -> list[dict]:
    return pq.read_table(local).to_pylist()


LOWERED_FORMAT = _PublishedFormat(import_cohort, _lowered_rows)
CANONICAL_FORMAT = _PublishedFormat(import_canonical_cohort, _canonical_rows)


def import_prebuilt(source: RlDataSource[PrebuiltCohort], options: PipelineOptions) -> ArtifactStep[CampaignArtifact]:
    """Read a published lowered cohort back and admit its tasks."""
    return _prebuilt_artifact(source, options, LOWERED_FORMAT)


def import_canonical_prebuilt(
    source: RlDataSource[PrebuiltCohort], options: PipelineOptions
) -> ArtifactStep[CampaignArtifact]:
    """Read a cohort published as canonical task specs back and admit its tasks."""
    return _prebuilt_artifact(source, options, CANONICAL_FORMAT)


def _prebuilt_artifact(
    source: RlDataSource[PrebuiltCohort],
    options: PipelineOptions,
    published_format: _PublishedFormat,
) -> ArtifactStep[CampaignArtifact]:
    """Read the published cohort back and admit its tasks."""
    if EXCLUDED_TAG in source.info.tags:
        raise ValueError(f"Published cohort is excluded pending qualification: {source.name}")
    config = source.config
    assert config is not None
    if options.mode is SourceProcessingMode.QUICK:
        raise ValueError(f"A published cohort is imported for admission, not for a quick pass: {source.name}")

    def build_config(context) -> PrebuiltImport:
        return PrebuiltImport(context.output_path, config, options.mode, published_format)

    def run(invocation: PrebuiltImport) -> CampaignArtifact:
        local = Path(invocation.published_format.download_and_validate(invocation.cohort))
        destination = StoragePath(invocation.output_path)
        destination.mkdirs(exist_ok=True)
        tasks_path = destination / TASKS_FILENAME
        tasks_path.upload_from(str(local))
        tasks = []
        for task, original_path in invocation.published_format.read_rows(local):
            tasks.append(normalization_columns(task.id, task.source, task, None, (), original_path))
        for view in ("normalize", "final"):
            folder = destination / view
            folder.mkdirs(exist_ok=True)
            with (folder / "part-00000.parquet").open("wb") as handle:
                pq.write_table(pa.Table.from_pylist(tasks, schema=NORMALIZED_SCHEMA), handle)
        manifest = {
            "mode": invocation.mode.value,
            "intended_use": "train",
            "input_rows": len(tasks),
            "converted_rows": len(tasks),
            "admitted_rows": len(tasks),
            "rejections": {},
            "status": "completed",
            "repo": config.repo,
            "revision": config.revision,
            "row_count": config.expected_rows,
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
