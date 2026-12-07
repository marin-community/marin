# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import an already-published TaskCompendium cohort as a runnable source.

A converted dataset is published once and then read back, never regenerated: the
published revision is the artifact a reader and a run both consume. This stage
downloads the pinned release from Hugging Face or from a direct object URL,
validates every row as a task spec under the admission predicates, and records
what it admitted.

A cohort is published either as a Hugging Face dataset at a git revision
(``repo`` plus ``revision``) or as one object in object storage (``url`` plus a
``revision`` of ``sha256:<hex>``). ``repo`` names the release in the catalog and
in the import manifest.

It converts nothing, so it cannot improve on the published cohort's review; the
source's oversight level and evidence describe the qualification the publish recorded.
"""

import hashlib
import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.curation import huggingface_dataset_url
from huggingface_hub import hf_hub_download
from marin.execution.lazy import ArtifactStep
from rigging.filesystem.factory import url_to_fs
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

SHA256_REVISION_PREFIX = "sha256:"
"""The revision prefix a direct-URL cohort uses to pin its file digest."""

_HEX_DIGITS = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class PrebuiltCohort:
    """Where a published cohort lives and how much of it this source expects.

    A Hugging Face cohort pins ``repo`` (the dataset id) to a git ``revision``. A
    direct object-storage cohort sets ``url`` and pins ``revision`` to the file's
    ``sha256:<hex>`` digest, which every read verifies.
    """

    name: str
    version: str
    repo: str
    revision: str
    expected_rows: int
    url: str | None = None

    def __post_init__(self) -> None:
        if self.url is not None and _sha256_digest(self.revision) is None:
            raise ValueError(
                f"A direct-URL cohort requires its file sha256 as revision: {self.name} has {self.revision!r}"
            )

    @property
    def dataset(self) -> SourceReference:
        return SourceReference(
            self.repo,
            self.revision,
            self.url if self.url is not None else huggingface_dataset_url(self.repo, self.revision),
        )

    @property
    def files(self) -> tuple[str, ...]:
        return (TASKS_FILENAME,)


TASK_SPEC_COLUMN = "task_spec"
TASK_SPEC_SHA256_COLUMN = "task_sha256"

# Atlas v2 owns the qc-drop row schema read here: experiments/post_training/atlas_v2/enrichment/qc_drop.py
# prunes defective tasks and republishes the cohort's tasks.parquet, and stages/qc_review.py produces
# the Sample QC panels. Those modules are in PR #12948, so this importer duplicates three column names
# until atlas_v2.models exports them.
_ATLAS_TASK_ID_COLUMN = "task_id"
_ATLAS_GRADER_CONFIG_COLUMN = "grader_config_json"
_ATLAS_TASK_SPEC_KEY = "taskcompendium_spec"


def _sha256_digest(revision: str) -> str | None:
    """The lowercase hex digest of a ``sha256:<hex>`` revision, or ``None`` for any other revision."""
    digest = revision.removeprefix(SHA256_REVISION_PREFIX)
    if digest == revision or len(digest) != 64 or not set(digest) <= _HEX_DIGITS:
        return None
    return digest


def _download_cohort(config: PrebuiltCohort, directory: Path) -> Path:
    """Download the cohort into ``directory`` and verify a direct-URL cohort against its digest."""
    if config.url is None:
        return Path(
            hf_hub_download(repo_id=config.repo, repo_type="dataset", filename=TASKS_FILENAME, revision=config.revision)
        )
    expected = _sha256_digest(config.revision)
    assert expected is not None  # PrebuiltCohort refuses a URL cohort without a digest
    fs, path = url_to_fs(config.url)
    local = directory / TASKS_FILENAME
    hasher = hashlib.sha256()
    with fs.open(path, "rb") as source, local.open("wb") as sink:
        while chunk := source.read(4 * 1024 * 1024):
            hasher.update(chunk)
            sink.write(chunk)
    actual = hasher.hexdigest()
    if actual != expected:
        raise ValueError(f"{config.url} sha256 mismatch: expected {expected}, got {actual}")
    return local


def _canonical_task_from_row(row: dict) -> TaskSpec:
    """The row's task spec, checked against the per-row hash the publish recorded."""
    if TASK_SPEC_SHA256_COLUMN not in row:
        raise ValueError(f"Published row records no task hash: {row.get('path')}")
    task = TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN])
    if hashlib.sha256(row[TASK_SPEC_COLUMN].encode()).hexdigest() != row[TASK_SPEC_SHA256_COLUMN]:
        raise ValueError(f"Published task differs from its recorded hash: {task.id}")
    return task


def _atlas_task_id(row: dict) -> str:
    """The upstream ``task_id`` an Atlas qc-drop row records."""
    task_id = row.get(_ATLAS_TASK_ID_COLUMN)
    if not task_id:
        raise ValueError("Atlas qc-drop row records no task_id")
    return str(task_id)


def _atlas_task_from_row(row: dict) -> TaskSpec:
    """The task spec an Atlas qc-drop row records under ``grader_config_json``."""
    _atlas_task_id(row)
    return TaskSpec.model_validate(json.loads(row[_ATLAS_GRADER_CONFIG_COLUMN])[_ATLAS_TASK_SPEC_KEY])


def _row_path(row: dict) -> str:
    """The original path a published row records; an empty path is indistinguishable from a real one."""
    path = row.get("path")
    if not path:
        raise ValueError(f"Published row records no path: {row.get('task_id')}")
    return str(path)


def _validated_cohort(config: PrebuiltCohort, directory: Path, task_from_row: Callable[[dict], TaskSpec]) -> str:
    """Download a cohort, validate every row, and return the local path."""
    local = _download_cohort(config, directory)
    seen = set()
    for batch in pq.ParquetFile(local).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            task = task_from_row(row)
            if task.id in seen:
                raise ValueError(f"Duplicate published task: {task.id}")
            seen.add(task.id)
            reason = missing_environment(task)
            if reason is not None:
                raise ValueError(f"{task.id}: {reason}")
    if len(seen) != config.expected_rows:
        raise ValueError(f"{config.repo}@{config.revision} has {len(seen)} rows, expected {config.expected_rows}")
    return str(local)


def canonical_cohort(config: PrebuiltCohort, directory: Path) -> str:
    """Download a cohort published as canonical task specs, validating every row.

    Rows carrying data this schema never defined fail validation; only their sibling-publisher
    explicit nulls are dropped by the schema upgrade. A cohort whose size differs from the recorded
    count fails here: admitting it would put tasks into training the published cohort never held.
    """
    return _validated_cohort(config, directory, _canonical_task_from_row)


def atlas_cohort(config: PrebuiltCohort, directory: Path) -> str:
    """Download a cohort published as Atlas qc-drop rows, validating every row."""
    return _validated_cohort(config, directory, _atlas_task_from_row)


def import_cohort(config: PrebuiltCohort, directory: Path) -> str:
    """Download the pinned cohort, validate every row, and return the local path.

    A row without a usable environment, or a cohort whose size differs from the
    recorded count, fails here: admitting it would put tasks into training that the
    published cohort never qualified.
    """
    local = _download_cohort(config, directory)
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
    read_rows: Callable[[Path], list[tuple[TaskSpec, str]]]


def _lowered_rows(local: Path) -> list[tuple[TaskSpec, str]]:
    """The lowered envelopes' tasks: each row is the task spec plus its machine shapes."""
    return [
        (LoweredSpec.from_document(json.loads(row[LOWERED_TASK_SPEC_COLUMN])).task, _row_path(row))
        for row in _table_rows(local)
    ]


def _canonical_rows(local: Path) -> list[tuple[TaskSpec, str]]:
    """The canonical task specs, re-validated under the admission predicates by ``canonical_cohort``."""
    return [(_canonical_task_from_row(row), _row_path(row)) for row in _table_rows(local)]


def _atlas_rows(local: Path) -> list[tuple[TaskSpec, str]]:
    """The Atlas qc-drop tasks, keyed by the upstream ``task_id`` each row records."""
    return [(_atlas_task_from_row(row), _atlas_task_id(row)) for row in _table_rows(local)]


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


def import_atlas_prebuilt(
    source: RlDataSource[PrebuiltCohort], options: PipelineOptions
) -> ArtifactStep[CampaignArtifact]:
    """Read a cohort published as Atlas qc-drop rows back and admit its tasks."""
    return _prebuilt_artifact(source, options, atlas_cohort, _atlas_rows)


def _prebuilt_artifact(
    source: RlDataSource[PrebuiltCohort],
    options: PipelineOptions,
    import_cohort_rows: Callable[[PrebuiltCohort, Path], str],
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
        with tempfile.TemporaryDirectory(prefix="prebuilt-cohort-") as scratch:
            local = Path(import_cohort_rows(invocation.cohort, Path(scratch)))
            destination = StoragePath(invocation.output_path)
            destination.mkdirs(exist_ok=True)
            tasks_path = destination / TASKS_FILENAME
            tasks_path.upload_from(str(local))
            tasks = []
            for task, original_path in invocation.read_rows(local):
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
