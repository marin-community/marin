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
from dataclasses import dataclass
from functools import partial
from pathlib import Path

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
    defect_keys: frozenset[str] = frozenset()
    """Published task ids this release cannot grade, pinned from an audit of their own reference.

    ``expected_rows`` counts the gradeable rows. Every pinned key must still be in the published
    cohort, so a moved pin fails here instead of silently admitting a defective task.
    """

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


def canonical_cohort(config: PrebuiltCohort, read_task: ReadTask = TaskSpec.model_validate_json) -> str:
    """Download a cohort published as canonical task specs, validating the rows it admits.

    Rows carrying data this schema never defined fail validation; only their sibling-publisher
    explicit nulls are dropped by the schema upgrade. A source whose published rows need more
    than that supplies its own ``read_task``; the recorded hash still covers the published
    document. A pinned defect is read but not admitted or counted, and a cohort whose size differs
    from the recorded count fails here: admitting it would put tasks into training the published
    cohort never held.
    """
    local = Path(
        hf_hub_download(repo_id=config.repo, repo_type="dataset", filename=TASKS_FILENAME, revision=config.revision)
    )
    seen = set()
    absent = set(config.defect_keys)
    for row in _table_rows(local):
        task = read_task(row[TASK_SPEC_COLUMN])
        if pinned_defect(task.id, config, absent):
            continue
        if hashlib.sha256(row[TASK_SPEC_COLUMN].encode()).hexdigest() != row[TASK_SPEC_SHA256_COLUMN]:
            raise ValueError(f"Published task differs from its recorded hash: {task.id}")
        if task.id in seen:
            raise ValueError(f"Duplicate published task: {task.id}")
        seen.add(task.id)
        reason = missing_environment(task)
        if reason is not None:
            raise ValueError(f"{task.id}: {reason}")
    require_defects_pinned(config, absent)
    if len(seen) != config.expected_rows:
        raise ValueError(f"{config.repo}@{config.revision} has {len(seen)} rows, expected {config.expected_rows}")
    return str(local)


def pinned_defect(task_id: str, config: PrebuiltCohort, absent: set[str]) -> bool:
    """Whether the task is one the cohort pins as defective, dropping it from the outstanding pins."""
    if task_id not in config.defect_keys:
        return False
    absent.discard(task_id)
    return True


def require_defects_pinned(config: PrebuiltCohort, absent: set[str]) -> None:
    """Fail when the cohort no longer holds a task this source pins as defective."""
    if absent:
        raise ValueError(f"{config.repo}@{config.revision} no longer holds the pinned defective tasks {sorted(absent)}")


def import_cohort(config: PrebuiltCohort) -> str:
    """Download the pinned cohort, validate every row, and return the local path.

    A row without a usable environment, or a cohort whose size differs from the
    recorded count, fails here: admitting it would put tasks into training that the
    published cohort never qualified. A pinned defective key is counted out of the population
    before its runtime and environment checks, and must still be present in the cohort.
    """
    local = Path(
        hf_hub_download(repo_id=config.repo, repo_type="dataset", filename=TASKS_FILENAME, revision=config.revision)
    )
    row_count = 0
    absent = set(config.defect_keys)
    for row in _table_rows(local):
        # A lowered row is the rollout envelope: the task spec plus its machine shapes.
        envelope = json.loads(row[LOWERED_TASK_SPEC_COLUMN])
        lowered = LoweredSpec.from_document(envelope)
        if pinned_defect(lowered.task.id, config, absent):
            continue
        row_count += 1
        if not envelope.get("runtime"):
            raise ValueError(f"{row['path']}: envelope carries no runtime machines")
        reason = missing_environment(lowered.task)
        if reason is not None:
            raise ValueError(f"{row['path']}: {reason}")
    require_defects_pinned(config, absent)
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


def _lowered_task(row: dict) -> TaskSpec:
    return LoweredSpec.from_document(json.loads(row[LOWERED_TASK_SPEC_COLUMN])).task


def _admitted_rows(
    local: Path, config: PrebuiltCohort, decode: Callable[[dict], TaskSpec]
) -> Iterator[tuple[TaskSpec, dict]]:
    """The cohort's gradeable rows, each decoded to its task and without the pinned defects."""
    absent = set(config.defect_keys)
    for row in _table_rows(local):
        task = decode(row)
        if pinned_defect(task.id, config, absent):
            continue
        yield task, row
    require_defects_pinned(config, absent)


def _lowered_rows(local: Path, config: PrebuiltCohort) -> Iterator[tuple[TaskSpec, str | None]]:
    """The lowered envelopes' tasks, with the package path each was published from."""
    for task, row in _admitted_rows(local, config, _lowered_task):
        yield task, row["path"]


def _canonical_rows(local: Path, config: PrebuiltCohort, read_task: ReadTask) -> Iterator[tuple[TaskSpec, str | None]]:
    """Each canonical task spec, with the package path it was published from if the cohort records one."""
    for task, row in _admitted_rows(local, config, lambda row: read_task(row[TASK_SPEC_COLUMN])):
        yield task, row.get("path")


def _table_rows(local: Path) -> Iterator[dict]:
    for batch in pq.ParquetFile(local).iter_batches(batch_size=ROW_BATCH):
        yield from batch.to_pylist()


def import_prebuilt(source: RlDataSource[PrebuiltCohort], options: PipelineOptions) -> ArtifactStep[CampaignArtifact]:
    """Read a published lowered cohort back and admit its tasks."""
    return _prebuilt_artifact(source, options, import_cohort, _lowered_rows, _qualified_name(_lowered_rows))


def import_canonical_prebuilt(
    source: RlDataSource[PrebuiltCohort],
    options: PipelineOptions,
    read_task: ReadTask = TaskSpec.model_validate_json,
) -> ArtifactStep[CampaignArtifact]:
    """Read a cohort published as canonical task specs back and admit its tasks."""
    return _prebuilt_artifact(
        source,
        options,
        partial(canonical_cohort, read_task=read_task),
        partial(_canonical_rows, read_task=read_task),
        _qualified_name(read_task),
    )


def _prebuilt_artifact(
    source: RlDataSource[PrebuiltCohort],
    options: PipelineOptions,
    import_cohort_rows: Callable[[PrebuiltCohort], str],
    read_rows: Callable[[Path, PrebuiltCohort], Iterator[tuple[TaskSpec, str | None]]],
    reader: str,
) -> ArtifactStep[CampaignArtifact]:
    """Read the published cohort back and admit its tasks.

    The advertised ``tasks`` output is the published file, kept as the artifact's input; the
    admitted rows, without the pinned defects, are the ``normalize`` and ``final`` parquet views.
    """
    if EXCLUDED_TAG in source.info.tags:
        raise ValueError(f"Published cohort is excluded pending qualification: {source.name}")
    config = source.config
    assert config is not None
    if options.mode is SourceProcessingMode.QUICK:
        raise ValueError(f"A published cohort is imported for admission, not for a quick pass: {source.name}")

    def build_config(context) -> PrebuiltImport:
        return PrebuiltImport(context.output_path, config, options.mode, reader)

    def run(invocation: PrebuiltImport) -> CampaignArtifact:
        local = Path(import_cohort_rows(invocation.cohort))
        destination = StoragePath(invocation.output_path)
        destination.mkdirs(exist_ok=True)
        tasks_path = destination / TASKS_FILENAME
        tasks_path.upload_from(str(local))
        admitted = 0
        normalized, final = (destination / view / "part-00000.parquet" for view in ("normalize", "final"))
        for path in (normalized, final):
            path.parent.mkdirs(exist_ok=True)
        with normalized.open("wb") as handle, pq.ParquetWriter(handle, NORMALIZED_SCHEMA) as writer:
            for batch in itertools.batched(read_rows(local, invocation.cohort), ROW_BATCH):
                rows = [normalization_columns(task.id, task.source, task, None, (), path) for task, path in batch]
                writer.write_table(pa.Table.from_pylist(rows, schema=NORMALIZED_SCHEMA))
                admitted += len(rows)
        copy(str(normalized), str(final))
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
