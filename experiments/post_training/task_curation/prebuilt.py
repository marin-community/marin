# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import an already-published TaskCompendium cohort as a runnable source.

A converted dataset is published once and then read back, never regenerated: the
published revision is the artifact a reader and a run both consume. This stage
downloads the pinned revision from the cached Hugging Face login or from the
cohort's configured storage URL, validates every row as a task spec under the
admission predicates, and records what it admitted.

It converts nothing, so it cannot improve on the published cohort's review; the
source's oversight level and evidence describe the qualification the publish recorded.
"""

import hashlib
import json
import logging
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol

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
from experiments.post_training.task_curation.pipeline import download_verified
from experiments.post_training.task_curation.source import (
    EXCLUDED_TAG,
    CurationPipeline,
    RlDataSource,
    SourceReference,
)

logger = logging.getLogger(__name__)

TASK_SPEC_COLUMN = "task_spec"
TASK_SPEC_SHA256_COLUMN = "task_sha256"
_SHA256_PREFIX = "sha256:"
_COHORT_TEMP_PREFIX = "prebuilt-cohort-"

RowReader = Callable[[dict], tuple[TaskSpec, str]]
"""Decode one published Parquet row into its task spec and original path or task id."""


def read_canonical_row(row: dict) -> tuple[TaskSpec, str]:
    """Decode a canonical ``task_spec`` row, verifying its recorded hash."""
    serialized = row[TASK_SPEC_COLUMN]
    task = TaskSpec.model_validate_json(serialized)
    if hashlib.sha256(serialized.encode()).hexdigest() != row[TASK_SPEC_SHA256_COLUMN]:
        raise ValueError(f"Published task differs from its recorded hash: {task.id}")
    return task, row["path"]


class CohortSource(Protocol):
    """A published cohort's identity and location."""

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def repo(self) -> str: ...

    @property
    def revision(self) -> str: ...

    @property
    def expected_rows(self) -> int: ...

    @property
    def dataset(self) -> SourceReference: ...

    @property
    def files(self) -> tuple[str, ...]: ...

    def local_copy(self) -> AbstractContextManager[Path]:
        """Yield the cohort's local Parquet copy and release it on exit."""
        ...


@dataclass(frozen=True)
class PrebuiltCohort:
    """A cohort published to the Hugging Face Hub under a pinned revision."""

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

    @contextmanager
    def local_copy(self) -> Iterator[Path]:
        """Yield the cached Hub file; other readers share that cache entry."""
        yield Path(
            hf_hub_download(repo_id=self.repo, repo_type="dataset", filename=TASKS_FILENAME, revision=self.revision)
        )


@dataclass(frozen=True)
class StorageCohort:
    """A cohort read from a pinned object-store URL instead of the Hub."""

    name: str
    version: str
    repo: str
    expected_rows: int
    url: str
    sha256: str

    @property
    def revision(self) -> str:
        return f"{_SHA256_PREFIX}{self.sha256}"

    @property
    def dataset(self) -> SourceReference:
        return SourceReference(self.repo, self.revision, self.url)

    @property
    def files(self) -> tuple[str, ...]:
        return (TASKS_FILENAME,)

    @contextmanager
    def local_copy(self) -> Iterator[Path]:
        """Copy the pinned bytes, verify them against ``sha256``, and remove them on exit."""
        local = Path(tempfile.mkdtemp(prefix=_COHORT_TEMP_PREFIX)) / TASKS_FILENAME
        try:
            download_verified(self.url, self.sha256, StoragePath(str(local)))
            yield local
        finally:
            try:
                shutil.rmtree(local.parent)
            except OSError:
                logger.warning("Could not remove the downloaded cohort at %s", local.parent, exc_info=True)


@contextmanager
def canonical_cohort(config: CohortSource, read_row: RowReader = read_canonical_row) -> Iterator[Path]:
    """Yield a downloaded published cohort after validating every row.

    ``read_row`` decodes the publisher's envelope and validates its task spec, so rows carrying
    data this schema never defined fail there. A cohort whose size differs from the recorded
    count fails here: admitting it would put tasks into training the published cohort never held.
    """
    with config.local_copy() as local:
        seen = set()
        for batch in pq.ParquetFile(local).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                task, _ = read_row(row)
                if task.id in seen:
                    raise ValueError(f"Duplicate published task: {task.id}")
                seen.add(task.id)
                reason = missing_environment(task)
                if reason is not None:
                    raise ValueError(f"{task.id}: {reason}")
        if len(seen) != config.expected_rows:
            raise ValueError(f"{config.repo}@{config.revision} has {len(seen)} rows, expected {config.expected_rows}")
        yield local


@contextmanager
def import_cohort(config: CohortSource) -> Iterator[Path]:
    """Yield a downloaded lowered cohort after validating every row.

    A row without a usable environment, or a cohort whose size differs from the
    recorded count, fails here: admitting it would put tasks into training that the
    published cohort never qualified.
    """
    with config.local_copy() as local:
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
        yield local


@dataclass(frozen=True)
class PrebuiltImport:
    output_path: str
    cohort: CohortSource
    mode: SourceProcessingMode
    read_rows: Callable[[Path], list[tuple[TaskSpec, str]]]


def _lowered_rows(local: Path) -> list[tuple[TaskSpec, str]]:
    """The lowered envelopes' tasks: each row is the task spec plus its machine shapes."""
    return [
        (LoweredSpec.from_document(json.loads(row[LOWERED_TASK_SPEC_COLUMN])).task, row["path"])
        for row in _table_rows(local)
    ]


def _table_rows(local: Path) -> list[dict]:
    return pq.read_table(local).to_pylist()


def _write_normalized_views(destination: StoragePath, tasks: list[dict]) -> None:
    """Write the normalize and final views from the same admitted rows."""
    for view in ("normalize", "final"):
        folder = destination / view
        folder.mkdirs(exist_ok=True)
        with (folder / "part-00000.parquet").open("wb") as handle:
            pq.write_table(pa.Table.from_pylist(tasks, schema=NORMALIZED_SCHEMA), handle)


def _write_manifest(
    destination: StoragePath,
    config: CohortSource,
    row_count: int,
    tasks_path: StoragePath,
    mode: SourceProcessingMode,
) -> None:
    """Record the publish mode, source pin, row counts, and published digest."""
    manifest = {
        "mode": mode.value,
        "intended_use": "train",
        "input_rows": row_count,
        "converted_rows": row_count,
        "admitted_rows": row_count,
        "rejections": {},
        "status": "completed",
        "repo": config.repo,
        "revision": config.revision,
        "row_count": config.expected_rows,
        "tasks_sha256": file_sha256(tasks_path),
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _publish_cohort(invocation: PrebuiltImport, local: Path) -> CampaignArtifact:
    """Write the admitted tasks, their normalized views, and the manifest for one import."""
    destination = StoragePath(invocation.output_path)
    destination.mkdirs(exist_ok=True)
    tasks_path = destination / TASKS_FILENAME
    tasks_path.upload_from(str(local))
    tasks = [
        normalization_columns(task.id, task.source, task, None, (), original_path)
        for task, original_path in invocation.read_rows(local)
    ]
    _write_normalized_views(destination, tasks)
    _write_manifest(destination, invocation.cohort, len(tasks), tasks_path, invocation.mode)
    return CampaignArtifact(
        status="completed",
        result=PipelineResult(
            status=SourceStatus.COMPLETED,
            outputs={"tasks": str(tasks_path)},
            evidence={"manifest": str(destination / "manifest.json")},
            stages=("download", "validate"),
        ),
    )


def import_prebuilt(source: RlDataSource[PrebuiltCohort], options: PipelineOptions) -> ArtifactStep[CampaignArtifact]:
    """Read a published lowered cohort back and admit its tasks."""
    return _prebuilt_artifact(source, options, import_cohort, _lowered_rows)


def canonical_prebuilt_pipeline(read_row: RowReader = read_canonical_row) -> CurationPipeline[CohortSource]:
    """A pipeline that reads a cohort published as canonical task specs through ``read_row``."""

    def import_rows(local: Path) -> list[tuple[TaskSpec, str]]:
        return [read_row(row) for row in _table_rows(local)]

    def import_canonical_prebuilt(
        source: RlDataSource[CohortSource], options: PipelineOptions
    ) -> ArtifactStep[CampaignArtifact]:
        return _prebuilt_artifact(source, options, partial(canonical_cohort, read_row=read_row), import_rows)

    return import_canonical_prebuilt


import_canonical_prebuilt = canonical_prebuilt_pipeline()


def _prebuilt_artifact(
    source: RlDataSource[CohortSource],
    options: PipelineOptions,
    cohort_copy: Callable[[CohortSource], AbstractContextManager[Path]],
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
        with cohort_copy(invocation.cohort) as local:
            return _publish_cohort(invocation, local)

    return ArtifactStep(
        name=config.name,
        version=config.version,
        artifact_type=CampaignArtifact,
        run=run,
        build_config=build_config,
        deps=(),
    )
