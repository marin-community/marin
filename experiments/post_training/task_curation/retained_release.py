# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import a verified retention release without changing its stored task contracts."""

import hashlib
import json
import shutil
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.curation import DatasetRelease
from huggingface_hub import hf_hub_download
from marin.execution.lazy import ArtifactStep
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.audit_schema import NORMALIZED_SCHEMA
from taskcompendium.pipeline.conversion import normalization_columns
from taskcompendium.pipeline.models import IntendedUse, SourceStatus
from taskcompendium.pipeline.source_processing import SourceProcessingMode

from experiments.post_training.task_curation.calibforge_publish import TASKS_FILENAME
from experiments.post_training.task_curation.campaign import CampaignArtifact, PipelineResult
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.source import EXCLUDED_TAG, RlDataSource, SourceReference

RETAINED_IMPORT_VERSION = "2026.12.01.1"
RETAINED_SCHEMA = NORMALIZED_SCHEMA.append(pa.field("runtime", pa.large_string()))


@dataclass(frozen=True)
class RetainedCohort:
    """Where a published retention release lives and what population it retains."""

    name: str
    version: str
    release: DatasetRelease
    original_dataset: SourceReference
    expected_rows: int
    tasks_parquet_sha256: str
    intended_use: IntendedUse
    evidence_url: str

    @property
    def dataset(self) -> SourceReference:
        return SourceReference(self.release.repo, self.release.revision, self.release.url)

    @property
    def files(self) -> tuple[str, ...]:
        return (TASKS_FILENAME,)



@dataclass(frozen=True)
class RetainedImport:
    cohort: RetainedCohort
    output_path: str
    mode: SourceProcessingMode


def read_stored_task(serialized: str) -> TaskSpec:
    """Decode the exact immutable payload used by the retained import."""
    return TaskSpec.model_validate_json(serialized)


def run_retained_import(invocation: RetainedImport) -> CampaignArtifact:
    """Read exact published bytes, preserving the retention's original qualification provenance."""
    cohort = invocation.cohort
    local = Path(
        hf_hub_download(cohort.release.repo, TASKS_FILENAME, repo_type="dataset", revision=cohort.release.revision)
    )
    if file_sha256(StoragePath(str(local))) != cohort.tasks_parquet_sha256:
        raise ValueError("Retained release differs from its publication readback receipt")
    output = StoragePath(invocation.output_path)
    normalized = output / "normalize/part-000000.parquet"
    seen = set()
    with normalized.open("wb", auto_mkdir=True) as stream, pq.ParquetWriter(stream, RETAINED_SCHEMA) as writer:
        for batch in pq.ParquetFile(local).iter_batches(batch_size=16):
            records = []
            for row in batch.to_pylist():
                encoded = row["task_spec"]
                task = read_stored_task(encoded)
                if task.id in seen or hashlib.sha256(encoded.encode()).hexdigest() != row["task_sha256"]:
                    raise ValueError(f"Repeated or changed retained task: {task.id}")
                seen.add(task.id)
                records.append(
                    {
                        **normalization_columns(task.id, task.source, task, None, (), task.source.row),
                        "task_json": encoded,
                        "runtime": row["runtime"],
                    }
                )
            writer.write_table(pa.Table.from_pylist(records, schema=RETAINED_SCHEMA))
    if len(seen) != cohort.expected_rows:
        raise ValueError("Retained release count differs from its frozen plan")
    with local.open("rb") as source, (output / "tasks.parquet").open("wb") as destination:
        shutil.copyfileobj(source, destination)
    outputs = {"tasks": str(output / "tasks.parquet"), "normalize": str(normalized.parent)}
    final = output / "final/part-000000.parquet"
    with normalized.open("rb") as source, final.open("wb", auto_mkdir=True) as destination:
        shutil.copyfileobj(source, destination)
    outputs["final"] = str(final.parent)
    manifest = {
        "mode": invocation.mode.value,
        "status": SourceStatus.COMPLETED.value,
        "intended_use": cohort.intended_use.value,
        "input_rows": len(seen),
        "converted_rows": len(seen),
        "admitted_rows": len(seen) if invocation.mode is not SourceProcessingMode.QUICK else 0,
        "rejections": {},
        "repo": cohort.release.repo,
        "revision": cohort.release.revision,
        "original_dataset": {
            "repo": cohort.original_dataset.name,
            "revision": cohort.original_dataset.revision,
            "url": cohort.original_dataset.url,
        },
        "tasks_parquet_sha256": cohort.tasks_parquet_sha256,
        "retention_evidence": cohort.evidence_url,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return CampaignArtifact(
        status="completed",
        result=PipelineResult(
            status=SourceStatus.COMPLETED,
            outputs=outputs,
            evidence={"manifest": str(output / "manifest.json")},
            stages=("download", "validate", "normalize"),
        ),
    )


def import_retained(source: RlDataSource[RetainedCohort], options: PipelineOptions) -> ArtifactStep[CampaignArtifact]:
    """Admit a verified retention release through its published task bytes."""
    if EXCLUDED_TAG in source.info.tags:
        raise ValueError(f"Retained cohort is excluded pending qualification: {source.name}")
    config = source.config
    assert config is not None
    if options.mode is SourceProcessingMode.QUICK:
        raise ValueError(f"A retained release is imported for admission, not for a quick pass: {source.name}")

    def build_config(context) -> RetainedImport:
        return RetainedImport(config, context.output_path, options.mode)

    return ArtifactStep(
        name=f"retained/{options.mode.value}/{config.release.repo}/{config.release.revision}",
        version=RETAINED_IMPORT_VERSION,
        artifact_type=CampaignArtifact,
        run=run_retained_import,
        build_config=build_config,
        deps=(),
    )
