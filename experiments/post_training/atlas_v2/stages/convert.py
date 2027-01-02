# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 3: convert (raw archive -> schema-validated TaskSpecs parquet)."""

import fnmatch
import io
import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol
from uuid import UUID

import pyarrow.csv as pacsv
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
from experiments.post_training.atlas_v2.stages.env_profiling import (
    DEFAULT_PROFILE_SAMPLE_SIZE,
    SandboxProbe,
    profile_source_environments,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

CONVERT_LEASE_TTL = 600
CSV_BLOCK_BYTES = 1 << 25
"""Releases quote whole patches in one CSV field, past pyarrow's 1 MiB default block boundary."""


@dataclass(frozen=True)
class ConversionResult:
    """Converted tasks and counts of recipe rejections by reason."""

    tasks: list[TaskSpec]
    raw_rows: int
    rejection_reasons: dict[str, int]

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
        raw_dir: Path | None = None,
    ) -> ConversionResult | None: ...


def _discover_matching_files(
    manifest: dict[str, Any],
    source_format: SourceFormat,
    declared_files: Sequence[str] = (),
) -> list[dict[str, Any]]:
    files = list(manifest.get("files") or ())
    if source_format == SourceFormat.JSONL:
        return [f for f in files if str(f["relpath"]).endswith((".jsonl", ".json"))]
    if source_format == SourceFormat.PARQUET:
        return [f for f in files if str(f["relpath"]).endswith(".parquet")]
    if source_format == SourceFormat.HARBOR:
        return [f for f in files if str(f["relpath"]).endswith("task.json")]
    if source_format in (SourceFormat.CSV, SourceFormat.XML, SourceFormat.GENERATED):
        # These releases archive whatever the declaration's own reader consumes: a CSV export, an
        # XML dump, a distribution wheel or a set of package archives. The declaration states the
        # patterns; match them against the archived relpaths instead of guessing an extension.
        patterns = [pattern for pattern in declared_files if pattern]
        if not patterns:
            return files
        matched: list[dict[str, Any]] = []
        for entry in files:
            relpath = str(entry["relpath"])
            if any(fnmatch.fnmatchcase(relpath, pattern) or fnmatch.fnmatchcase(PurePosixPath(relpath).name, pattern) for pattern in patterns):
                matched.append(entry)
        return matched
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

    if source_format == SourceFormat.CSV:
        table = pacsv.read_csv(
            io.BytesIO(data),
            read_options=pacsv.ReadOptions(block_size=CSV_BLOCK_BYTES),
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
        )
        return table.to_pylist()

    if source_format == SourceFormat.GENERATED:
        # The declaration's own ``read`` produces these rows from the archived file, so the stage
        # keeps no per-file record list for them.
        return []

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
    row_converter: RowConverter | None = None,
    sandbox_probe: SandboxProbe | None = None,
    profile_sample_size: int = DEFAULT_PROFILE_SAMPLE_SIZE,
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
            "profile_sample_size": profile_sample_size,
        }
        manifest = store.read_json_verified(
            arch.output_ref["manifest_uri"],
            expected_sha256=arch.output_ref["manifest_sha256"],
        )
        discovered = _discover_matching_files(
            manifest,
            source.converter.source_format,
            [str(f) for f in source.converter.config.get("files") or [] if str(f).strip()],
        )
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

        all_raw_records: list[dict[str, Any]] = []
        raw_files = tempfile.TemporaryDirectory(prefix="atlas-raw-files-")
        raw_dir = Path(raw_files.name)
        for entry in discovered:
            raw_bytes = store.read_bytes_verified(str(entry["s3_uri"]), expected_sha256=str(entry["sha256"]))
            relpath = str(entry["relpath"])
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
            # A recipe whose source declares a ``read`` joins its row file with sibling input files
            # by path, so the archived files are also materialized with their archived relpaths.
            materialized = raw_dir / relpath
            materialized.parent.mkdir(parents=True, exist_ok=True)
            materialized.write_bytes(raw_bytes)

        discovered_relpaths = {str(entry["relpath"]) for entry in discovered}
        for entry in manifest.get("files") or ():
            if not isinstance(entry, dict):
                continue
            relpath = str(entry["relpath"])
            if relpath in discovered_relpaths:
                continue
            raw_bytes = store.read_bytes_verified(str(entry["s3_uri"]), expected_sha256=str(entry["sha256"]))
            materialized = raw_dir / relpath
            materialized.parent.mkdir(parents=True, exist_ok=True)
            materialized.write_bytes(raw_bytes)

        raw_rows = len(all_raw_records)
        resolved_revision = str(arch.output_ref["resolved_revision"])
        try:
            delegated = (
                row_converter.convert_rows(
                    source=source,
                    raw_rows=all_raw_records,
                    revision=resolved_revision,
                    stage_commit_sha=stage_commit_sha,
                    raw_dir=raw_dir,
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
        finally:
            raw_files.cleanup()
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

        # The environment-profiling substage measures both sandboxes of a seeded sample and stamps
        # the selected sizing on every task; an unsized machine-bearing sandbox fails the stage.
        profile = profile_source_environments(
            source_id=source.source_id,
            tasks=tasks,
            probe=sandbox_probe,
            positive_controls=any(task.has_golden_control or task.reference_solution for task in tasks),
            sample_size=profile_sample_size,
        )
        tasks = profile.tasks
        environment_evidence = profile.profile.to_dict() if profile.profile is not None else None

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
                    **counts,
                    **({"environment_profile": environment_evidence} if environment_evidence is not None else {}),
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
