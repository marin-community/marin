# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 3: convert (raw archive -> schema-validated TaskSpecs parquet)."""

import io
import json
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.post_training.atlas_v2.db import AtlasDb, commit_stage_exclusion
from experiments.post_training.atlas_v2.models import (
    DEFAULT_STORAGE_ROOT,
    GraderType,
    PrerequisiteMissingError,
    RLSource,
    SourceFormat,
    StageName,
    StageReceipt,
    TaskSpec,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

CONVERT_LEASE_TTL = 600


@dataclass(frozen=True)
class ConvertStats:
    raw_rows: int
    converted_rows: int
    no_grader_count: int


def _discover_matching_files(
    manifest: dict[str, Any],
    source_format: SourceFormat,
) -> list[dict[str, Any]]:
    files = list(manifest.get("files") or ())
    if source_format == SourceFormat.JSONL:
        return [f for f in files if str(f["relpath"]).endswith((".jsonl", ".json"))]
    if source_format == SourceFormat.PARQUET:
        return [f for f in files if str(f["relpath"]).endswith(".parquet")]
    if source_format == SourceFormat.HARBOR:
        return [f for f in files if str(f["relpath"]).endswith("task.json")]
    raise ValueError(f"Unsupported SourceFormat: {source_format}")


def _parse_raw_records(
    data: bytes,
    relpath: str,
    source_format: SourceFormat,
) -> list[dict[str, Any]]:
    if source_format == SourceFormat.JSONL:
        text_body = data.decode("utf-8").strip()
        if not text_body:
            return []
        if relpath.endswith(".json"):
            parsed = json.loads(text_body)
            if isinstance(parsed, list):
                return [dict(r) for r in parsed]
            if isinstance(parsed, dict):
                return [parsed]
            raise ValueError(f"Unsupported JSON payload in {relpath}")
        return [json.loads(line) for line in text_body.splitlines() if line.strip()]

    if source_format == SourceFormat.PARQUET:
        table = pq.read_table(io.BytesIO(data))
        return table.to_pylist()

    if source_format == SourceFormat.HARBOR:
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"Harbor task file must be JSON object: {relpath}")
        return [parsed]

    raise ValueError(f"Unsupported SourceFormat: {source_format}")


def _row_to_taskspec(raw: dict[str, Any], index: int, source: RLSource) -> TaskSpec:
    prompt = str(raw.get("prompt") or raw.get("question") or "").strip()
    if not prompt:
        raise ValueError(f"Row {index} missing non-empty prompt")

    task_id = str(raw.get("task_id") or raw.get("id") or f"{slug(source.source_id)}-{index:06d}")
    raw_grader = raw.get("grader_type")
    grader_type = GraderType(raw_grader) if raw_grader is not None else source.grader.grader_type

    grader_config: dict[str, Any] = dict(source.grader.config)
    if isinstance(raw.get("grader_config"), dict):
        grader_config.update(raw["grader_config"])
    if "answer" in raw and "answer" not in grader_config:
        grader_config["answer"] = raw["answer"]

    dockerfile = raw.get("dockerfile")
    if dockerfile is None and source.env_spec is not None:
        dockerfile = source.env_spec.dockerfile

    declared_timeout = raw.get("declared_startup_timeout")
    if declared_timeout is None and dockerfile is not None and source.env_spec is not None:
        declared_timeout = source.env_spec.declared_startup_timeout

    metadata = dict(raw.get("metadata") or {})
    if "difficulty" in raw:
        metadata["difficulty"] = raw["difficulty"]

    return TaskSpec(
        task_id=task_id,
        prompt=prompt,
        grader_type=grader_type,
        grader_config=grader_config,
        reference_solution=raw.get("reference_solution") or raw.get("oracle_solution"),
        dockerfile=dockerfile,
        declared_startup_timeout=float(declared_timeout) if declared_timeout is not None else None,
        intended_use=source.intended_use,
        metadata=metadata,
    )


def run_convert(
    *,
    db: AtlasDb,
    store: ObjectStore,
    source: RLSource,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    storage_root: str = DEFAULT_STORAGE_ROOT,
) -> StageReceipt:
    """Execute Stage 3 (convert) atomically for a single source."""
    with db.stage_lease(
        source_id=source.source_id,
        stage=StageName.CONVERT,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=CONVERT_LEASE_TTL,
    ) as lock:
        if existing := db.get_valid_receipt(source.source_id, StageName.CONVERT):
            return existing

        arch = db.get_valid_receipt(source.source_id, StageName.ARCHIVE)
        if arch is None or arch.output_ref.get("disposition") != "pass":
            raise PrerequisiteMissingError("valid archive receipt required")

        input_pin = {
            "archive_receipt_id": str(arch.receipt_id),
            "converter_digest": source.converter.digest(),
        }
        manifest = store.read_json_verified(
            arch.output_ref["manifest_uri"],
            expected_sha256=arch.output_ref["manifest_sha256"],
        )
        discovered = _discover_matching_files(manifest, source.converter.source_format)
        if not discovered:
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source.source_id,
                stage=StageName.CONVERT,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={"error": "no raw files matched source_format"},
                exclusion_reason="empty-source",
            )

        tasks: list[TaskSpec] = []
        raw_rows = 0
        no_grader_count = 0

        for entry in discovered:
            raw_bytes = store.read_bytes_verified(str(entry["s3_uri"]), expected_sha256=str(entry["sha256"]))
            relpath = str(entry["relpath"])
            try:
                records = _parse_raw_records(raw_bytes, relpath, source.converter.source_format)
                for rec in records:
                    raw_rows += 1
                    spec = _row_to_taskspec(rec, raw_rows - 1, source)
                    if spec.grader_type == GraderType.NO_GRADER:
                        no_grader_count += 1
                    tasks.append(spec)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return commit_stage_exclusion(
                    db=db,
                    lock=lock,
                    source_id=source.source_id,
                    stage=StageName.CONVERT,
                    stage_commit_sha=stage_commit_sha,
                    input_pin=input_pin,
                    output_ref={"error": str(exc)},
                    exclusion_reason="conversion-failed",
                )

        if not tasks:
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source.source_id,
                stage=StageName.CONVERT,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={},
                exclusion_reason="empty-source",
            )
        if no_grader_count > 0:
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source.source_id,
                stage=StageName.CONVERT,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={"error": f"{no_grader_count} rows declared no_grader"},
                exclusion_reason="grader-missing",
            )

        stats = ConvertStats(raw_rows=raw_rows, converted_rows=len(tasks), no_grader_count=no_grader_count)
        out_prefix = str(
            StoragePath.parse(storage_root)
            / "converted"
            / slug(source.source_id)
            / str(arch.output_ref["resolved_revision"])
            / source.converter.digest()[:12]
        )
        converted_uri, converted_sha256 = store.write_parquet_immutable(
            prefix_join(out_prefix, "converted.parquet"),
            [t.to_row() for t in tasks],
        )

        with db.transaction() as tx:
            receipt = tx.insert_stage_receipt(
                source_id=source.source_id,
                stage=StageName.CONVERT,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={
                    "disposition": "pass",
                    "converted_uri": converted_uri,
                    "converted_sha256": converted_sha256,
                    "source_format": source.converter.source_format.value,
                    "raw_rows": stats.raw_rows,
                    "converted_rows": stats.converted_rows,
                },
            )
            tx.revoke_downstream_if_output_changed(
                source_id=source.source_id,
                by_stage=StageName.CONVERT,
                stages=(
                    StageName.DEDUP,
                    StageName.BUILD_ENV,
                    StageName.RUNTIME_CHECK,
                    StageName.QC_REVIEW,
                    StageName.DECONTAMINATE,
                    StageName.COMMIT_DB,
                ),
                output_key="converted_sha256",
                new_value=converted_sha256,
            )
            tx.release_source_lock(lock)
        return receipt
