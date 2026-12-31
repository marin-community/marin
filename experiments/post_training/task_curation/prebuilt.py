# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate a pinned cohort and record the repairs and admission decision for each task.

The published file keeps its original bytes. Only the derived views contain repaired tasks.
"""

import hashlib
import itertools
import json
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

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
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, NormalizedTask, SourceStatus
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
    def intended_use(self) -> IntendedUse:
        return IntendedUse.TRAIN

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

ReadTask = Callable[[str], NormalizedTask]
RejectTask = Callable[[TaskSpec], ImportRejection | None]


def _published_task(document: str) -> NormalizedTask:
    return NormalizedTask(TaskSpec.model_validate_json(document))


def _download(config: PrebuiltCohort) -> Path:
    return Path(
        hf_hub_download(repo_id=config.repo, repo_type="dataset", filename=TASKS_FILENAME, revision=config.revision)
    )


def _check_size(config: PrebuiltCohort, count: int) -> None:
    if count != config.expected_rows:
        raise ValueError(f"{config.repo}@{config.revision} has {count} rows, expected {config.expected_rows}")


def canonical_cohort(config: PrebuiltCohort, read_task: ReadTask = _published_task) -> str:
    """Download and validate a canonical release for verification without writing views."""
    local = _download(config)
    _check_size(config, sum(1 for _ in _canonical_rows(local, read_task)))
    return str(local)


@dataclass(frozen=True)
class PrebuiltImport:
    """An import's fingerprinted settings.

    ``reader`` identifies the reader and any rejection policy. Change the source version
    when the behavior of either function changes.
    """

    output_path: str
    cohort: PrebuiltCohort
    mode: SourceProcessingMode
    reader: str


def _qualified_name(function: Callable) -> str:
    return f"{function.__module__}.{function.__qualname__}"


def _lowered_rows(local: Path) -> Iterator[tuple[NormalizedTask, str | None]]:
    for row in _table_rows(local):
        # A lowered row is the rollout envelope: the task spec plus its machine shapes.
        envelope = json.loads(row[LOWERED_TASK_SPEC_COLUMN])
        lowered = LoweredSpec.from_document(envelope)
        if not envelope.get("runtime"):
            raise ValueError(f"{row['path']}: envelope carries no runtime machines")
        reason = missing_environment(lowered.task)
        if reason is not None:
            raise ValueError(f"{row['path']}: {reason}")
        yield NormalizedTask(lowered.task), row["path"]


def _canonical_rows(local: Path, read_task: ReadTask) -> Iterator[tuple[NormalizedTask, str | None]]:
    """Validate each task and check the checksum of the original document."""
    seen = set()
    for row in _table_rows(local):
        document = row[TASK_SPEC_COLUMN]
        if hashlib.sha256(document.encode()).hexdigest() != row[TASK_SPEC_SHA256_COLUMN]:
            raise ValueError(f"Published task differs from its recorded hash: {row[TASK_SPEC_SHA256_COLUMN]}")
        item = read_task(document)
        task = item.task
        if task.id in seen:
            raise ValueError(f"Duplicate published task: {task.id}")
        seen.add(task.id)
        reason = missing_environment(task)
        if reason is not None:
            raise ValueError(f"{task.id}: {reason}")
        yield item, row.get("path")


def _table_rows(local: Path) -> Iterator[dict]:
    with pq.ParquetFile(local) as parquet:
        for batch in parquet.iter_batches(batch_size=ROW_BATCH):
            yield from batch.to_pylist()


def import_prebuilt(source: RlDataSource[PrebuiltCohort], options: PipelineOptions) -> ArtifactStep[CampaignArtifact]:
    """Read a published lowered cohort back and admit its tasks."""
    return _prebuilt_artifact(source, options, _lowered_rows, _qualified_name(_lowered_rows))


def import_canonical_prebuilt(
    source: RlDataSource[PrebuiltCohort],
    options: PipelineOptions,
    read_task: ReadTask = _published_task,
    *,
    reject_task: RejectTask | None = None,
) -> ArtifactStep[CampaignArtifact]:
    """Apply the source admission policy to each repaired canonical task."""
    return _prebuilt_artifact(
        source,
        options,
        partial(_canonical_rows, read_task=read_task),
        _qualified_name(read_task),
        reject_task=reject_task,
    )


def _normalized_row(item: NormalizedTask, path: str | None, reject_task: RejectTask | None) -> dict:
    task = item.task
    rejection = reject_task(task) if reject_task is not None else None
    return normalization_columns(
        task.id, task.source, task if rejection is None else None, rejection, item.changes, path
    )


def _write_views(
    items: Iterator[tuple[NormalizedTask, str | None]],
    normalized: Path,
    final: Path,
    reject_task: RejectTask | None,
) -> tuple[int, Counter[str]]:
    admitted = 0
    rejections: Counter[str] = Counter()
    with (
        pq.ParquetWriter(normalized, NORMALIZED_SCHEMA) as normalized_writer,
        pq.ParquetWriter(final, NORMALIZED_SCHEMA) as final_writer,
    ):
        for batch in itertools.batched(items, ROW_BATCH):
            rows = [_normalized_row(item, path, reject_task) for item, path in batch]
            rejections.update(row["normalization_reason"] for row in rows if row["normalization_reason"] is not None)
            table = pa.Table.from_pylist(rows, schema=NORMALIZED_SCHEMA)
            normalized_writer.write_table(table)
            accepted = table.filter(table["task_json"].is_valid()) if table["task_json"].null_count else table
            if accepted.num_rows:
                final_writer.write_table(accepted)
            admitted += accepted.num_rows
    return admitted, rejections


def _prebuilt_artifact(
    source: RlDataSource[PrebuiltCohort],
    options: PipelineOptions,
    read_rows: Callable[[Path], Iterator[tuple[NormalizedTask, str | None]]],
    reader: str,
    *,
    reject_task: RejectTask | None = None,
) -> ArtifactStep[CampaignArtifact]:
    """Read the published cohort back and admit its tasks."""
    if EXCLUDED_TAG in source.info.tags:
        raise ValueError(f"Published cohort is excluded pending qualification: {source.name}")
    config = source.config
    assert config is not None
    if options.mode is SourceProcessingMode.QUICK:
        raise ValueError(f"A published cohort is imported for admission, not for a quick pass: {source.name}")

    def build_config(context) -> PrebuiltImport:
        policy = reader if reject_task is None else f"{reader} with {_qualified_name(reject_task)}"
        return PrebuiltImport(context.output_path, config, options.mode, policy)

    def run(invocation: PrebuiltImport) -> CampaignArtifact:
        local = _download(invocation.cohort)
        destination = StoragePath(invocation.output_path)
        tasks_path = destination / TASKS_FILENAME
        with TemporaryDirectory() as scratch:
            normalized = Path(scratch) / "normalize.parquet"
            final = Path(scratch) / "final.parquet"
            admitted, rejections = _write_views(read_rows(local), normalized, final, reject_task)
            count = admitted + sum(rejections.values())
            _check_size(invocation.cohort, count)

            destination.mkdirs(exist_ok=True)
            tasks_path.upload_from(str(local))
            for view in (normalized, final):
                directory = destination / view.stem
                directory.mkdirs(exist_ok=True)
                (directory / "part-00000.parquet").upload_from(str(view))
        manifest = {
            "mode": invocation.mode.value,
            "intended_use": config.intended_use.value,
            "input_rows": count,
            "converted_rows": admitted,
            "admitted_rows": admitted,
            "rejections": dict(rejections),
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
                outputs={
                    "tasks": str(tasks_path),
                    "normalize": str(destination / "normalize"),
                    "final": str(destination / "final"),
                },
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
