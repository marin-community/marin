# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import a published TaskCompendium cohort as a runnable source.

A converted dataset is published once and then read back, never regenerated: the
published revision is the artifact a reader and a run both consume. Read it from
Hugging Face or from a checksum-pinned staged copy, validate every row and record
the admission result.

Sources that publish native wrappers supply a reader to lower them and can screen
the resulting tasks before admission. The source's oversight level and evidence
describe the qualification the publisher recorded.
"""

import hashlib
import itertools
import json
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.curation import huggingface_dataset_url
from huggingface_hub import hf_hub_download
from marin.execution.lazy import ArtifactStep
from rigging.filesystem.storage_path import StoragePath
from rigging.filesystem.transfer import copy
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.audit_schema import NORMALIZED_SCHEMA
from taskcompendium.pipeline.conversion import normalization_columns
from taskcompendium.pipeline.models import ImportRejection, SourceStatus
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
    sha256: str | None = None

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

ReadTask = Callable[[str], TaskSpec]
"""Reads the task spec from a published row's task-spec document."""
RejectTask = Callable[[TaskSpec], ImportRejection | None]
ReadRows = Callable[[StoragePath], Iterator[tuple[TaskSpec, str | None]]]
"""The rows a published cohort yields: each task spec with the package path it was published from."""


def canonical_cohort(
    config: PrebuiltCohort,
    read_task: ReadTask = TaskSpec.model_validate_json,
    *,
    input_root: str | None = None,
) -> str:
    """Locate a cohort published as canonical task specs and validate every row.

    Rows carrying data this schema never defined fail validation; only their sibling-publisher
    explicit nulls are dropped by the schema upgrade. A source whose published rows need more
    than that supplies its own ``read_task``; the recorded hash still covers the published
    document. A cohort whose size differs from the recorded count fails here: admitting it would
    put tasks into training the published cohort never held.
    """
    if input_root is None:
        published = StoragePath(
            hf_hub_download(repo_id=config.repo, repo_type="dataset", filename=TASKS_FILENAME, revision=config.revision)
        )
    else:
        if config.sha256 is None:
            raise ValueError(f"A staged cohort requires a pinned SHA-256: {config.name}")
        published = StoragePath(input_root) / TASKS_FILENAME
    if config.sha256 is not None and file_sha256(published) != config.sha256:
        raise ValueError(f"Published cohort differs from its pinned SHA-256: {config.name}")
    seen = set()
    for row in _table_rows(published):
        if hashlib.sha256(row[TASK_SPEC_COLUMN].encode()).hexdigest() != row[TASK_SPEC_SHA256_COLUMN]:
            raise ValueError(f"Published task differs from its recorded hash: {row.get('path')}")
        task = read_task(row[TASK_SPEC_COLUMN])
        if task.id in seen:
            raise ValueError(f"Duplicate published task: {task.id}")
        seen.add(task.id)
        reason = missing_environment(task)
        if reason is not None:
            raise ValueError(f"{task.id}: {reason}")
    if len(seen) != config.expected_rows:
        raise ValueError(f"{config.repo}@{config.revision} has {len(seen)} rows, expected {config.expected_rows}")
    return str(published)


def import_cohort(config: PrebuiltCohort) -> str:
    """Download the pinned cohort, validate every row, and return the local path.

    A row without a usable environment, or a cohort whose size differs from the
    recorded count, fails here: admitting it would put tasks into training that the
    published cohort never qualified.
    """
    local = StoragePath(
        hf_hub_download(repo_id=config.repo, repo_type="dataset", filename=TASKS_FILENAME, revision=config.revision)
    )
    row_count = 0
    for row in _table_rows(local):
        row_count += 1
        # A lowered row is the rollout envelope: the task spec plus its machine shapes.
        envelope = json.loads(row[LOWERED_TASK_SPEC_COLUMN])
        lowered = LoweredSpec.from_document(envelope)
        if not envelope.get("runtime"):
            raise ValueError(f"{row['path']}: envelope carries no runtime machines")
        reason = missing_environment(lowered.task)
        if reason is not None:
            raise ValueError(f"{row['path']}: {reason}")
    if row_count != config.expected_rows:
        raise ValueError(f"{config.repo}@{config.revision} has {row_count} rows, expected {config.expected_rows}")
    return str(local)


@dataclass(frozen=True)
class PrebuiltImport:
    """An import's fingerprinted settings.

    ``reader`` names the function that reads each row, so switching a source's reader changes the
    fingerprint. A change inside a reader needs a source version bump.
    """

    output_path: str
    cohort: PrebuiltCohort
    mode: SourceProcessingMode
    reader: str


def _qualified_name(function: Callable) -> str:
    return f"{function.__module__}.{function.__qualname__}"


def _lowered_rows(published: StoragePath) -> Iterator[tuple[TaskSpec, str | None]]:
    """The lowered envelopes' tasks: each row is the task spec plus its machine shapes."""
    for row in _table_rows(published):
        yield LoweredSpec.from_document(json.loads(row[LOWERED_TASK_SPEC_COLUMN])).task, row["path"]


def _canonical_rows(published: StoragePath, read_task: ReadTask) -> Iterator[tuple[TaskSpec, str | None]]:
    """Each canonical task spec, with the package path it was published from if the cohort records one.

    ``canonical_cohort`` already validated the rows under the admission predicates.
    """
    for row in _table_rows(published):
        yield read_task(row[TASK_SPEC_COLUMN]), row.get("path")


def _table_rows(published: StoragePath) -> Iterator[dict]:
    with published.open("rb") as stream:
        for batch in pq.ParquetFile(stream).iter_batches(batch_size=ROW_BATCH):
            yield from batch.to_pylist()


def import_prebuilt(source: RlDataSource[PrebuiltCohort], options: PipelineOptions) -> ArtifactStep[CampaignArtifact]:
    """Read a published lowered cohort back and admit its tasks."""
    return _prebuilt_artifact(source, options, import_cohort, _lowered_rows, _qualified_name(_lowered_rows))


def import_canonical_prebuilt(
    source: RlDataSource[PrebuiltCohort],
    options: PipelineOptions,
    read_task: ReadTask = TaskSpec.model_validate_json,
    *,
    reject_task: RejectTask | None = None,
) -> ArtifactStep[CampaignArtifact]:
    """Read a canonical cohort and admit the tasks that pass the source's rejection policy."""
    return _prebuilt_artifact(
        source,
        options,
        partial(canonical_cohort, read_task=read_task, input_root=options.inputs.root),
        partial(_canonical_rows, read_task=read_task),
        _qualified_name(read_task),
        reject_task=reject_task,
    )


def _write_views(
    published: StoragePath,
    normalized: StoragePath,
    final: StoragePath,
    read_rows: ReadRows,
    reject_task: RejectTask | None,
) -> tuple[int, Counter[str]]:
    """Write the normalized and final views, returning the admitted count and rejection tally.

    The normalized view keeps every published row, rejected rows without a task spec and with the
    rejecting reason; the final view keeps only the admitted tasks.
    """
    admitted = 0
    rejections: Counter[str] = Counter()
    with (
        normalized.open("wb") as normalized_handle,
        final.open("wb") as final_handle,
        pq.ParquetWriter(normalized_handle, NORMALIZED_SCHEMA) as normalized_writer,
        pq.ParquetWriter(final_handle, NORMALIZED_SCHEMA) as final_writer,
    ):
        for batch in itertools.batched(read_rows(published), ROW_BATCH):
            rows = [_normalized_row(task, path, reject_task, rejections) for task, path in batch]
            accepted = [row for row in rows if row["task_json"] is not None]
            normalized_writer.write_table(pa.Table.from_pylist(rows, schema=NORMALIZED_SCHEMA))
            final_writer.write_table(pa.Table.from_pylist(accepted, schema=NORMALIZED_SCHEMA))
            admitted += len(accepted)
    return admitted, rejections


def _normalized_row(
    task: TaskSpec,
    path: str | None,
    reject_task: RejectTask | None,
    rejections: Counter[str],
) -> dict:
    """One normalized row, tallied under its reason when the source rejects the task."""
    rejection = None if reject_task is None else reject_task(task)
    if rejection is not None:
        rejections[rejection.reason] += 1
    return normalization_columns(task.id, task.source, task if rejection is None else None, rejection, (), path)


def _prebuilt_artifact(
    source: RlDataSource[PrebuiltCohort],
    options: PipelineOptions,
    import_cohort_rows: Callable[[PrebuiltCohort], str],
    read_rows: ReadRows,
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
        published = StoragePath(import_cohort_rows(invocation.cohort))
        destination = StoragePath(invocation.output_path)
        destination.mkdirs(exist_ok=True)
        tasks_path = destination / TASKS_FILENAME
        copy(str(published), str(tasks_path))
        normalized, final = (destination / view / "part-00000.parquet" for view in ("normalize", "final"))
        for path in (normalized, final):
            path.parent.mkdirs(exist_ok=True)
        admitted, rejections = _write_views(published, normalized, final, read_rows, reject_task)
        manifest = {
            "mode": invocation.mode.value,
            "intended_use": "train",
            "input_rows": admitted + sum(rejections.values()),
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
                outputs={"tasks": str(tasks_path), "normalize": str(normalized.parent), "final": str(final.parent)},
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
