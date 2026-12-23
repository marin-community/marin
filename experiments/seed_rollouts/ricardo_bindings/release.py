# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Release the e2e-proven Ricardo rows from held into a new pool revision and shard manifest.

Reads each split's proof rollout parquet, keeps only tasks whose outcome carries a real grade,
and writes a new pool revision (same rows/order as the mode pool with the proven rows carrying
their runnable ENVIRONMENT, GRADER, ENVIRONMENT_FILES and blueprint_ready basis), a new shard
manifest adding their shard for every teacher, and the matching mode-map rows.

    uv run --no-sync python -m experiments.seed_rollouts.ricardo_bindings.release
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from fsspec import AbstractFileSystem
from rigging.filesystem.buckets import filesystem_for

from experiments.seed_rollouts.ricardo_bindings.config import PREFIX, SCAN_DIR, TARGET_SPLITS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ricardo-release")

POOL = f"{PREFIX}/seed_tasks.filtered.mode.parquet"
MODE_MAP = f"{PREFIX}/mode_audit/task_modes.parquet"
SHARDS = f"{PREFIX}/mode_audit/shards.mode.parquet"
PROOF_POOL = f"{SCAN_DIR}/proof/pool.parquet"
OUT_DIR = f"{SCAN_DIR}/release"
OUT_POOL = f"{OUT_DIR}/seed_tasks.filtered.mode.ricardo.parquet"
OUT_MAP = f"{OUT_DIR}/task_modes.ricardo.parquet"
OUT_SHARDS = f"{OUT_DIR}/shards.mode.ricardo.parquet"
OUT_REPORT = f"{OUT_DIR}/release_report.json"
REPORT = f"{SCAN_DIR}/bindings_v2_report.json"
EXTRA_COLUMNS = (
    ("VERIFIER_RESOURCES", pa.string()),
    ("OUTPUT_PATHS", pa.string()),
    ("ANSWER_TYPE", pa.string()),
)


def _read(fs: AbstractFileSystem, path: str) -> list[dict[str, Any]]:
    with fs.open(path, "rb") as stream:
        return pq.read_table(stream).to_pylist()


def _graded_proof_keys(fs: AbstractFileSystem, runs_prefix: str) -> dict[str, list[dict[str, Any]]]:
    """Proof rows per split that wrote a real grade (non-null numeric grade and a graded outcome)."""
    found: dict[str, list[dict[str, Any]]] = {}
    found_paths = fs.find(runs_prefix)
    iterator = found_paths.keys() if isinstance(found_paths, dict) else found_paths
    all_paths = [str(path) for path in iterator if str(path).endswith(".parquet")]
    for split in sorted(TARGET_SPLITS):
        filename = f"pilot-ricardo-stage3-{split}.parquet"
        paths = [path for path in all_paths if path.endswith(filename)]
        rows: list[dict[str, Any]] = []
        for path in sorted(paths):
            with fs.open(path, "rb") as stream:
                table = pq.read_table(stream).to_pylist()
            for row in table:
                grade = row.get("grade")
                if grade is None:
                    continue
                rows.append(
                    {
                        "pool_task_key": row.get("pool_task_key"),
                        "task_id": row.get("task_id"),
                        "grade": float(grade),
                        "outcome": row.get("outcome"),
                        "stop_reason": row.get("stop_reason"),
                        "turns": row.get("turns"),
                        "rollout": path,
                    }
                )
        # One row per task key; keep the graded row (a retry can leave earlier failed rows).
        unique = {row["pool_task_key"]: row for row in rows if row.get("pool_task_key")}
        found[split] = list(unique.values())
    return found


def _patch_pool(
    fs: AbstractFileSystem,
    source: str,
    target: str,
    patches: dict[str, dict[str, Any]],
    staged_path: Path,
) -> dict[str, Any]:
    rows = 0
    with fs.open(source, "rb") as reader:
        parquet = pq.ParquetFile(reader)
        schema = parquet.schema_arrow
        missing_extra = [(name, kind) for name, kind in EXTRA_COLUMNS if name not in schema.names]
        extended = pa.schema([*schema, *[pa.field(name, kind) for name, kind in missing_extra]])
        index_by_name = {field.name: extended.get_field_index(field.name) for field in extended}
        sink = pq.ParquetWriter(staged_path, extended, compression="zstd")
        try:
            for batch in parquet.iter_batches(batch_size=16384):
                rows += batch.num_rows
                table = pa.Table.from_batches([batch])
                columns: dict[str, list[Any]] = {}
                for field in schema:
                    columns[field.name] = table.column(field.name).to_pylist()
                keys = columns["POOL_TASK_KEY"]
                env_values = list(columns["ENVIRONMENT"])
                grader_values = list(columns["GRADER"])
                env_files_values = list(columns["ENVIRONMENT_FILES"])
                basis_values = list(columns["MODE_BASIS"])
                output_values = list(columns.get("OUTPUT_PATHS", [None] * len(keys)))
                answer_values = list(columns.get("ANSWER_TYPE", [None] * len(keys)))
                verifier_values = list(columns.get("VERIFIER_RESOURCES", [None] * len(keys)))
                for index, key in enumerate(keys):
                    patch = patches.get(key)
                    if patch is None:
                        continue
                    env_values[index] = patch.get("ENVIRONMENT")
                    grader_values[index] = patch.get("GRADER")
                    env_files_values[index] = patch.get("ENVIRONMENT_FILES")
                    basis_values[index] = "blueprint_ready"
                    output_values[index] = patch.get("OUTPUT_PATHS")
                    answer_values[index] = patch.get("ANSWER_TYPE")
                    verifier_values[index] = patch.get("VERIFIER_RESOURCES")
                columns["ENVIRONMENT"] = env_values
                columns["GRADER"] = grader_values
                columns["ENVIRONMENT_FILES"] = env_files_values
                columns["MODE_BASIS"] = basis_values
                if "OUTPUT_PATHS" in columns or "OUTPUT_PATHS" in index_by_name:
                    columns["OUTPUT_PATHS"] = output_values
                if "ANSWER_TYPE" in columns or "ANSWER_TYPE" in index_by_name:
                    columns["ANSWER_TYPE"] = answer_values
                if "VERIFIER_RESOURCES" in columns or "VERIFIER_RESOURCES" in index_by_name:
                    columns["VERIFIER_RESOURCES"] = verifier_values
                arrays = []
                for field in extended:
                    values = columns.get(field.name, [None] * len(keys))
                    arrays.append(pa.array(values, type=field.type))
                sink.write_batch(pa.RecordBatch.from_arrays(arrays, schema=extended))
        finally:
            sink.close()
    digest = hashlib.sha256()
    with open(staged_path, "rb") as source_file:
        for chunk in iter(lambda: source_file.read(1 << 20), b""):
            digest.update(chunk)
    with open(staged_path, "rb") as source_file, fs.open(target, "wb") as destination:
        shutil.copyfileobj(source_file, destination, 1 << 20)
    return {"path": target, "rows": rows, "sha256": digest.hexdigest(), "bytes": staged_path.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-prefix", default=f"{SCAN_DIR}/proof/runs")
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--report", default=OUT_REPORT)
    arguments = parser.parse_args()
    fs, _ = filesystem_for(PREFIX)

    graded = _graded_proof_keys(fs, arguments.runs_prefix)
    proven = {split: [row for row in rows if row["grade"] is not None and row["outcome"] not in ("infra_error", "unavailable")] for split, rows in graded.items()}
    proof_report = json.loads(_read_text(fs, REPORT))
    allowed = {entry["pool_task_key"] for split in proof_report["splits"].values() for entry in split["proof_tasks"]}
    proven_keys = sorted({row["pool_task_key"] for rows in proven.values() for row in rows if row["pool_task_key"] in allowed})
    if len(proven) != len(TARGET_SPLITS) or any(len(rows) < 2 for rows in proven.values()):
        raise ValueError(
            f"proof is incomplete: { {split: len(rows) for split, rows in proven.items()} }"
        )
    log.info("proven tasks: %d %s", len(proven_keys), proven_keys)

    proof_rows = {row["POOL_TASK_KEY"]: row for row in _read(fs, PROOF_POOL)}
    patches: dict[str, dict[str, Any]] = {}
    for key in proven_keys:
        row = proof_rows.get(key)
        if row is None:
            raise KeyError(f"proof pool lacks {key}")
        patches[key] = {
            "ENVIRONMENT": row.get("ENVIRONMENT"),
            "GRADER": row.get("GRADER"),
            "ENVIRONMENT_FILES": row.get("ENVIRONMENT_FILES"),
            "OUTPUT_PATHS": row.get("OUTPUT_PATHS"),
            "ANSWER_TYPE": row.get("ANSWER_TYPE"),
            "VERIFIER_RESOURCES": row.get("VERIFIER_RESOURCES"),
        }

    out_pool = f"{arguments.out_dir}/seed_tasks.filtered.mode.ricardo.parquet"
    out_map = f"{arguments.out_dir}/task_modes.ricardo.parquet"
    out_shards = f"{arguments.out_dir}/shards.mode.ricardo.parquet"
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as handle:
        staged = Path(handle.name)
    try:
        summary = _patch_pool(fs, POOL, out_pool, patches, staged)
    finally:
        staged.unlink(missing_ok=True)
    log.info("released pool %s", summary)

    # Mode map: flip the proven rows out of held with their environment document.
    with fs.open(MODE_MAP, "rb") as stream:
        map_table = pq.read_table(stream)
    map_rows = map_table.to_pylist()
    for row in map_rows:
        patch = patches.get(row["POOL_TASK_KEY"])
        if patch is None:
            continue
        row["MODE"] = "agentic"
        row["MODE_BASIS"] = "blueprint_ready"
        row["HELD"] = False
        row["NOTE"] = "Ricardo Stage 3 proof row: environment and reference judge proven end to end"
        row["ENVIRONMENT_DOC"] = patch["ENVIRONMENT"]
        row["HOSTED_RUNNER"] = None
    with fs.open(out_map, "wb") as stream:
        pq.write_table(pa.Table.from_pylist(map_rows, schema=map_table.schema), stream)

    # Manifest: keep every existing row untouched, add one shard per teacher for the released rows.
    with fs.open(SHARDS, "rb") as stream:
        shard_table = pq.read_table(stream)
    shard_rows = shard_table.to_pylist()
    schema = shard_table.schema
    ricardo_rows = [row for row in shard_rows if row["source"] == "Ricardo Stage 3"]
    templates: dict[str, dict[str, Any]] = {}
    for row in ricardo_rows:
        templates.setdefault(row["teacher"], row)
    teacher_names = sorted(templates)
    if not teacher_names:
        raise ValueError("manifest has no Ricardo Stage 3 teacher rows")
    existing_ids = {row["shard_id"] for row in shard_rows}
    next_queue = max(int(row["queue_position"]) for row in shard_rows) + 1
    task_keys = [row["pool_task_key"] for rows in proven.values() for row in rows if row["pool_task_key"] in patches]
    task_keys = sorted(dict.fromkeys(task_keys))
    task_ids_map = {row["POOL_TASK_KEY"]: row["TASK_ID"] for row in proof_rows.values()}
    task_ids = [task_ids_map[key] for key in task_keys]
    added_rows: list[dict[str, Any]] = []
    for offset, teacher in enumerate(teacher_names):
        template = templates[teacher]
        shard = {
            **{name: template.get(name) for name in schema.names},
            "shard_id": f"p1-ricardo_stage_3__{teacher}__pi__shard__proof{offset:03d}",
            "pass": 1,
            "queue_position": next_queue + offset,
            "source": "Ricardo Stage 3",
            "source_slug": "ricardo_stage_3",
            "agentic": True,
            "harness": "pi",
            "runner": "shard",
            "env_format": "json_dockerfile",
            "pool": summary["path"],
            "pool_revision": summary["sha256"],
            "n_tasks": len(task_keys),
            "task_ids": task_ids,
            "task_keys": task_keys,
            "task_keys_sha256": hashlib.sha256("\n".join(task_keys).encode("utf-8")).hexdigest(),
        }
        if shard["shard_id"] in existing_ids:
            raise ValueError(f"shard id collision: {shard['shard_id']}")
        added_rows.append(shard)
    all_shards = [*shard_rows, *added_rows]
    with fs.open(out_shards, "wb") as stream:
        pq.write_table(pa.Table.from_pylist(all_shards, schema=schema), stream)

    report = {
        "rows_released": len(proven_keys),
        "pairs_released": len(proven_keys) * len(teacher_names),
        "teachers": teacher_names,
        "proven_by_split": {
            split: sorted({row["pool_task_key"] for row in rows if row["pool_task_key"] in patches})
            for split, rows in proven.items()
        },
        "grades": {
            split: [
                {"pool_task_key": row["pool_task_key"], "grade": row["grade"], "rollout": row["rollout"]}
                for row in rows
                if row["pool_task_key"] in patches
            ]
            for split, rows in proven.items()
        },
        "pool": summary,
        "mode_map": out_map,
        "shards_manifest": out_shards,
        "added_shards": [row["shard_id"] for row in added_rows],
        "source_pool": POOL,
        "source_shards": SHARDS,
        "rows_total_in_pool": summary["rows"],
        "shards_total": len(all_shards),
    }
    with fs.open(arguments.report, "wb") as stream:
        stream.write(json.dumps(report, indent=1, sort_keys=True).encode("utf-8"))
    log.info("released %d rows / %d pairs; report %s", report["rows_released"], report["pairs_released"], arguments.report)


def _read_text(fs: AbstractFileSystem, path: str) -> str:
    with fs.open(path, "rb") as stream:
        return stream.read().decode("utf-8")


if __name__ == "__main__":
    main()
