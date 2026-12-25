# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 3: convert (raw archive -> schema-validated TaskSpecs parquet)."""

import csv
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

import pyarrow.parquet as pq
from finestore.rl.status_taxonomy import ExclusionReason
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.post_training.atlas_v2.db import AtlasDb, commit_stage_exclusion
from experiments.post_training.atlas_v2.models import (
    DOWNSTREAM_CASCADE,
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
class TaskRejection:
    """One raw row a converter refused, with the reason it refused it."""

    task_id: str
    reason: str


@dataclass(frozen=True)
class ConversionResult:
    """Converted tasks and counts of recipe rejections by reason."""

    tasks: list[TaskSpec]
    raw_rows: int
    rejection_reasons: dict[str, int]
    rejections: tuple[TaskRejection, ...] = ()
    """Every rejected row, so a dropped task's reason stays recoverable per task."""

    @property
    def rejected_rows(self) -> int:
        return sum(self.rejection_reasons.values())


class RowConverter(Protocol):
    """Optional source-specific converter (e.g. origin/main CurationRecipe.convert)."""

    def convert_rows(
        self,
        *,
        source: RLSource,
        raw_rows: Sequence[Mapping[str, Any]],
        revision: str,
        stage_commit_sha: str,
    ) -> ConversionResult | None: ...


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
        # Harbor payloads arrive either as an unpacked task.json or as one package archive per task.
        return [f for f in files if str(f["relpath"]).endswith(("task.json", ".tar.gz"))]
    if source_format == SourceFormat.CSV:
        return [f for f in files if str(f["relpath"]).endswith(".csv")]
    if source_format == SourceFormat.GENERATED:
        return files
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
        return [json.loads(line) for line in text_body.split("\n") if line.strip()]

    if source_format == SourceFormat.PARQUET:
        table = pq.read_table(io.BytesIO(data))
        return table.to_pylist()

    if source_format == SourceFormat.HARBOR:
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"Harbor task file must be JSON object: {relpath}")
        return [parsed]

    if source_format == SourceFormat.CSV:
        return [dict(row) for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig")))]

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
    row_converter: RowConverter | None = None,
    storage_root: str,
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
        discovery_mode = "declared"
        if not discovered and row_converter is not None and hasattr(row_converter, "convert_archived_files"):
            # A recipe that reads its own payload can archive files the declared format does not name, such as
            # a .lean proof file or a repository tarball the recipe parses itself. Hand those archives to the
            # recipe's converter instead of excluding a source whose payload is intact; the converter still
            # decides, and a payload it cannot read is excluded below.
            discovered = _discover_matching_files(manifest, SourceFormat.GENERATED)
            discovery_mode = "recipe"
        if not discovered:
            archived_paths = sorted(str(f["relpath"]) for f in manifest.get("files") or () if isinstance(f, dict))
            archived_exts = sorted({Path(p).suffix.lower() or "<none>" for p in archived_paths})
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source.source_id,
                stage=StageName.CONVERT,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={
                    "error": (
                        f"no raw files matched expected source_format={source.converter.source_format.value!r}; "
                        f"archived_extensions={archived_exts}, archived_files={archived_paths[:20]}"
                    ),
                    "expected_source_format": source.converter.source_format.value,
                    "archived_extensions": archived_exts,
                    "archived_files": archived_paths[:20],
                },
                exclusion_reason=ExclusionReason.CONVERTER_FORMAT_MISMATCH,
            )

        resolved_revision = str(arch.output_ref["resolved_revision"])
        archived_payloads: list[tuple[str, bytes]] = [
            (
                str(entry["relpath"]),
                store.read_bytes_verified(str(entry["s3_uri"]), expected_sha256=str(entry["sha256"])),
            )
            for entry in discovered
        ]
        result: ConversionResult | None = None
        if row_converter is not None and hasattr(row_converter, "convert_archived_files"):
            try:
                result = row_converter.convert_archived_files(  # type: ignore[attr-defined]
                    source=source,
                    archived_files=archived_payloads,
                    revision=resolved_revision,
                    stage_commit_sha=stage_commit_sha,
                )
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return commit_stage_exclusion(
                    db=db,
                    lock=lock,
                    source_id=source.source_id,
                    stage=StageName.CONVERT,
                    stage_commit_sha=stage_commit_sha,
                    input_pin=input_pin,
                    output_ref={"error": str(exc)},
                    exclusion_reason=ExclusionReason.CONVERSION_FAILED,
                )

        if result is None:
            all_raw_records: list[dict[str, Any]] = []
            for relpath, raw_bytes in archived_payloads:
                try:
                    all_raw_records.extend(_parse_raw_records(raw_bytes, relpath, source.converter.source_format))
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    return commit_stage_exclusion(
                        db=db,
                        lock=lock,
                        source_id=source.source_id,
                        stage=StageName.CONVERT,
                        stage_commit_sha=stage_commit_sha,
                        input_pin=input_pin,
                        output_ref={"error": str(exc)},
                        exclusion_reason=ExclusionReason.CONVERSION_FAILED,
                    )

            raw_rows = len(all_raw_records)
            try:
                delegated = (
                    row_converter.convert_rows(
                        source=source,
                        raw_rows=all_raw_records,
                        revision=resolved_revision,
                        stage_commit_sha=stage_commit_sha,
                    )
                    if row_converter is not None
                    else None
                )
                result = (
                    delegated
                    if delegated is not None
                    else ConversionResult(
                        tasks=[_row_to_taskspec(rec, idx, source) for idx, rec in enumerate(all_raw_records)],
                        raw_rows=raw_rows,
                        rejection_reasons={},
                    )
                )
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return commit_stage_exclusion(
                    db=db,
                    lock=lock,
                    source_id=source.source_id,
                    stage=StageName.CONVERT,
                    stage_commit_sha=stage_commit_sha,
                    input_pin=input_pin,
                    output_ref={"error": str(exc)},
                    exclusion_reason=ExclusionReason.CONVERSION_FAILED,
                )
        tasks = result.tasks
        counts = {
            "raw_rows": result.raw_rows,
            "converted_rows": len(tasks),
            "rejected_rows": result.rejected_rows,
            "rejection_reasons": result.rejection_reasons,
        }
        no_grader_count = sum(1 for spec in tasks if spec.grader_type == GraderType.NO_GRADER)

        if not tasks:
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source.source_id,
                stage=StageName.CONVERT,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref=counts,
                exclusion_reason=(
                    ExclusionReason.ALL_ROWS_REJECTED if result.rejected_rows else ExclusionReason.EMPTY_SOURCE
                ),
            )
        if no_grader_count > 0:
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source.source_id,
                stage=StageName.CONVERT,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={**counts, "error": f"{no_grader_count} rows declared no_grader"},
                exclusion_reason=ExclusionReason.GRADER_MISSING,
            )

        out_prefix = str(
            StoragePath.parse(storage_root)
            / "converted"
            / slug(source.source_id)
            / str(arch.output_ref["resolved_revision"])
            / f"{source.converter.digest()[:12]}-{stage_commit_sha[:12]}"
        )
        converted_uri, converted_sha256 = store.write_parquet_immutable(
            prefix_join(out_prefix, "converted.parquet"),
            [t.to_row() for t in tasks],
        )
        rejected_uri: str | None = None
        rejected_sha256: str | None = None
        if result.rejections:
            rejected_uri, rejected_sha256 = store.write_parquet_immutable(
                prefix_join(out_prefix, "rejected.parquet"),
                [{"task_id": item.task_id, "reason": item.reason} for item in result.rejections],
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
                    "rejected_uri": rejected_uri,
                    "rejected_sha256": rejected_sha256,
                    "source_format": source.converter.source_format.value,
                    "discovery": discovery_mode,
                    **counts,
                },
            )
            tx.revoke_downstream_if_output_changed(
                source_id=source.source_id,
                by_stage=StageName.CONVERT,
                stages=DOWNSTREAM_CASCADE[StageName.CONVERT],
                output_key="converted_sha256",
                new_value=converted_sha256,
            )
            tx.release_source_lock(lock)
        return receipt
