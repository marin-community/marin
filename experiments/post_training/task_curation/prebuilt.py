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
import itertools
import json
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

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


TASK_SPEC_COLUMN = "task_spec"
TASK_SPEC_SHA256_COLUMN = "task_sha256"
ROW_BATCH = 256
"""Rows read and written at once, so an import's memory does not grow with the cohort."""

ReadTask = Callable[[dict[str, Any]], tuple[TaskSpec, str | None]]
"""Reads a published row's task spec and the package path it was published from, if the cohort records one."""


def canonical_task(row: dict[str, Any]) -> tuple[TaskSpec, str | None]:
    """A canonical row's task spec and its package path."""
    return TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN]), row["path"]


def canonical_cohort(config: PrebuiltCohort, read_task: ReadTask = canonical_task) -> str:
    """Download a cohort published as canonical task specs, validating every row.

    Rows carrying data this schema never defined fail validation; only their sibling-publisher
    explicit nulls are dropped by the schema upgrade. A source whose published rows need more
    than that supplies its own ``read_task``; the recorded hash still covers the published
    document. A cohort whose size differs from the recorded count fails here: admitting it would
    put tasks into training the published cohort never held.
    """
    local = Path(
        hf_hub_download(repo_id=config.repo, repo_type="dataset", filename=TASKS_FILENAME, revision=config.revision)
    )
    seen = set()
    for batch in pq.ParquetFile(local).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            task, _path = read_task(row)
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
            raise ValueError(f"{row['path']}: envelope carries no runtime machines")
        reason = missing_environment(lowered.task)
        if reason is not None:
            raise ValueError(f"{row['path']}: {reason}")
    return str(local)


@dataclass(frozen=True)
class PrebuiltImport:
    output_path: str
    cohort: PrebuiltCohort
    mode: SourceProcessingMode
    read_rows: Callable[[Path], Iterator[tuple[TaskSpec, str | None]]]


def _lowered_rows(local: Path) -> Iterator[tuple[TaskSpec, str | None]]:
    """The lowered envelopes' tasks: each row is the task spec plus its machine shapes."""
    for row in _table_rows(local):
        yield LoweredSpec.from_document(json.loads(row[LOWERED_TASK_SPEC_COLUMN])).task, row["path"]


def _canonical_rows(local: Path, read_task: ReadTask) -> Iterator[tuple[TaskSpec, str | None]]:
    """The canonical task specs, re-validated under the admission predicates by ``canonical_cohort``."""
    return map(read_task, _table_rows(local))


def _table_rows(local: Path) -> Iterator[dict[str, Any]]:
    for batch in pq.ParquetFile(local).iter_batches(batch_size=ROW_BATCH):
        yield from batch.to_pylist()


def import_prebuilt(source: RlDataSource[PrebuiltCohort], options: PipelineOptions) -> ArtifactStep[CampaignArtifact]:
    """Read a published lowered cohort back and admit its tasks."""
    return _prebuilt_artifact(source, options, import_cohort, _lowered_rows)


def import_canonical_prebuilt(
    source: RlDataSource[PrebuiltCohort], options: PipelineOptions, read_task: ReadTask = canonical_task
) -> ArtifactStep[CampaignArtifact]:
    """Read a cohort published as canonical task specs back and admit its tasks."""
    return _prebuilt_artifact(
        source,
        options,
        partial(canonical_cohort, read_task=read_task),
        partial(_canonical_rows, read_task=read_task),
    )


def _prebuilt_artifact(
    source: RlDataSource[PrebuiltCohort],
    options: PipelineOptions,
    import_cohort_rows: Callable[[PrebuiltCohort], str],
    read_rows: Callable[[Path], Iterator[tuple[TaskSpec, str | None]]],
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
        tasks_path = destination / TASKS_FILENAME
        tasks_path.upload_from(str(local))
        admitted = 0
        with ExitStack() as stack:
            writers = []
            for view in ("normalize", "final"):
                folder = destination / view
                folder.mkdirs(exist_ok=True)
                handle = stack.enter_context((folder / "part-00000.parquet").open("wb"))
                writers.append(stack.enter_context(pq.ParquetWriter(handle, NORMALIZED_SCHEMA)))
            for batch in itertools.batched(invocation.read_rows(local), ROW_BATCH):
                rows = [normalization_columns(task.id, task.source, task, None, (), path) for task, path in batch]
                table = pa.Table.from_pylist(rows, schema=NORMALIZED_SCHEMA)
                for writer in writers:
                    writer.write_table(table)
                admitted += len(rows)
        manifest = {
            "mode": invocation.mode.value,
            "intended_use": "train",
            "input_rows": admitted,
            "converted_rows": admitted,
            "admitted_rows": admitted,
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
