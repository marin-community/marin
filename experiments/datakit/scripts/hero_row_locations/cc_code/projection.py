# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project physical CC Code provider rows and check file-zero text parity."""

import bisect
import hashlib
import json
import resource
import sys
import tempfile
import time
from pathlib import Path
from uuid import UUID, uuid4

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations.cc_code.io import (
    check_text_proof,
    config_parser,
    download,
    exists,
    load_config,
    parse_manifest,
    publish_file,
    publish_marker,
    read_bytes,
    read_marker,
    require,
)
from experiments.datakit.store.normalized_provider_uuids import (
    native_uuid_selected_id_set_digest,
    project_provider_uuid_locators,
)
from experiments.datakit.store.provider_reconstruction import (
    ProviderTransform,
    ReconstructionRecipe,
    provider_normalizer,
)
from experiments.datakit.store.upstream_locators import SourceRef

PARQUET_BLOCK_BYTES = 65_536
TEXT_PROOF_MAX_RSS = 6 * 1024**3
OBJECT_PIN_FIELDS = ("size", "ETag", "etag", "version_id")


def _compressed_bytes(parquet: pq.ParquetFile, columns: list[str]) -> int:
    return sum(
        group.column(column).total_compressed_size
        for group_index in range(parquet.metadata.num_row_groups)
        for group in [parquet.metadata.row_group(group_index)]
        for column in range(group.num_columns)
        if group.column(column).path_in_schema in columns
    )


def _check_pin(before: dict, after: dict, path: str) -> None:
    require(
        all(before[field] == after.get(field) for field in OBJECT_PIN_FIELDS if field in before),
        f"Input changed during provider projection: {path}",
    )


def _verify_first_file_text(native: Path, provider_path: str, expected_rows: int, config: dict, deadline: float) -> dict:
    raw = config["recipe"]
    recipe = ReconstructionRecipe(
        **{**raw, "transform": ProviderTransform(raw["transform"]), "drop_fields": tuple(raw["drop_fields"])}
    )
    require(recipe.transform is ProviderTransform.DIRECT, "CC Code text proof requires a direct provider transform")
    replay = provider_normalizer(recipe)
    rows = pq.read_table(native).to_pylist()
    expected = {row["file_row_offset"]: (row["id"], row["provider_uuid"]) for row in rows}
    require(
        len(expected) == len(rows) and all(0 <= row < expected_rows for row in expected),
        "Native locator rows are not unique and in bounds",
    )
    positions = sorted(expected)
    cursor = offset = checked = 0
    fs, key = filesystem_for(provider_path)
    before = fs.info(key)
    uuid_field = config["provider_uuid_field"]
    columns = list(dict.fromkeys([recipe.text_field, uuid_field]))
    with fs.open(key, "rb", block_size=PARQUET_BLOCK_BYTES, cache_type="none") as stream:
        parquet = pq.ParquetFile(stream, pre_buffer=False)
        require(parquet.metadata.num_rows == expected_rows, "First provider file row count differs")
        projected = _compressed_bytes(parquet, columns)
        require(projected <= config["max_reference_text_bytes"], "First-file text proof exceeds the read cap")
        for batch in parquet.iter_batches(columns=columns, batch_size=16, use_threads=False):
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
            if peak > TEXT_PROOF_MAX_RSS:
                raise MemoryError("Full first-file text check exceeded the 6 GiB peak RSS guard")
            if time.monotonic() >= deadline:
                raise TimeoutError("First-file text-check work budget exhausted")
            end = bisect.bisect_left(positions, offset + batch.num_rows, cursor)
            for row in positions[cursor:end]:
                record = {
                    name: batch.column(batch.schema.get_field_index(name))[row - offset].as_py() for name in columns
                }
                identity, provider_uuid = expected[row]
                require(UUID(record[uuid_field]).bytes == provider_uuid, "First-file UUID differs from projection")
                documents = list(replay([record]))
                require(
                    len(documents) == 1 and documents[0]["id"] == identity.hex(),
                    "Original provider text does not match the native UUID document ID",
                )
                checked += 1
            cursor = end
            offset += batch.num_rows
    _check_pin(before, fs.info(key), provider_path)
    require(offset == expected_rows and cursor == checked == len(rows), "First-file text proof is incomplete")
    return {
        "complete_file_text_check": True,
        "matching_physical_witnesses": checked,
        "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
        "provider_path": provider_path,
        "normalization_sha256": recipe.normalization_sha256,
        "transform_sha256": recipe.transform_sha256,
        "projected_text_uuid_bytes": projected,
        "complete_source": False,
    }


def _archived_id_bytes(uri: str, expected_ids: int, allowed_bytes: int) -> tuple[str, int]:
    fs, key = filesystem_for(uri)
    before = fs.info(key)
    with fs.open(key, "rb", block_size=PARQUET_BLOCK_BYTES) as stream:
        parquet = pq.ParquetFile(stream, pre_buffer=False)
        size = _compressed_bytes(parquet, ["id"])
        require(size <= allowed_bytes, "Archived candidate ID column exceeds the read cap")
        ids = parquet.read(columns=["id"], use_threads=False).column("id").to_pylist()
    _check_pin(before, fs.info(key), uri)
    require(len(ids) == len(set(ids)) == expected_ids, "Archived candidate ID counts differ from their proof")
    return native_uuid_selected_id_set_digest(bytes.fromhex(identity) for identity in ids), size


def project(config: dict) -> dict:
    """Produce or resume file projections, verifying their immutable payloads."""
    started = time.monotonic()
    deadline = started + config["work_seconds"]
    require(config["work_seconds"] > 0, "Work time must be positive")
    root = config["output_root"].rstrip("/")
    require(root, "Configure a projection output root")
    binding = config["binding_sha256"]
    index, _ = read_marker(config["uuid_index_completion"])
    require(
        index["complete_uuid_index"] and index["binding_sha256"] == binding and not index.get("group_progress"),
        "Provider UUID index completion or binding differs",
    )
    summary = index["summary"]
    require(
        summary["selected_main_rows"] == summary["main_provider_uuids"] == config["selected_main_rows"]
        and summary["indexed_shards"] == config["selected_shards"],
        "Provider UUID index coverage differs",
    )
    spec = config["source_manifest"]
    manifest = parse_manifest(spec, config["source_manifest_sha256"])
    require(manifest.source_ref == SourceRef(**config["source_ref"]), "Provider revision differs")
    old_files = config["file_markers"]
    require(
        len(manifest.files) == len(old_files)
        and sum(file.num_rows for file in manifest.files) == config["provider_rows"],
        "Provider file inventory differs",
    )
    catalogue = f"{root}/sources.json"
    complete_path = f"{root}/_complete.json"
    complete = None
    if exists(complete_path):
        complete, _ = read_marker(complete_path)
        require(
            isinstance(complete, dict)
            and complete["complete_provider_projections"] is True
            and complete["complete_source"] is False
            and complete["full_cluster_complete"] is False
            and complete["binding_sha256"] == binding
            and complete["source_manifest_sha256"] == manifest.sha256
            and complete["files"] == complete["expected_files"] == len(old_files)
            and complete["file_completions"] == [f"{root}/file={i:06d}/_complete.json" for i in range(len(old_files))]
            and complete["matching_provider_rows"] == sum(old["matching_provider_outputs"] for old in old_files),
            "Projection completion disagrees with the frozen file inventory",
        )
        saved_catalogue, _ = read_marker(catalogue)
        require(set(saved_catalogue) == {manifest.sha256}, "Completed projection catalogue differs")
        parse_manifest(saved_catalogue[manifest.sha256], manifest.sha256)
    else:
        publish_marker(catalogue, {manifest.sha256: spec})
    reports = []
    provider_bytes = candidate_bytes = matching_rows = 0
    fs, key = filesystem_for(index["index"])
    size = fs.size(key)
    require(size <= config["max_index_bytes"], "Packed UUID index exceeds the stage disk limit")
    with tempfile.TemporaryDirectory(prefix="hero-cc-code-projection-") as tmp:
        temporary = Path(tmp)
        local_index = temporary / "provider-uuids.sqlite"
        download(index["index"], local_index, size, index["index_sha256"])
        for file_index, (file, old) in enumerate(zip(manifest.files, old_files, strict=True)):
            marker = f"{root}/file={file_index:06d}/_complete.json"
            old_binding = old["binding"]
            require(
                old["complete"]
                and old_binding["file_index"] == file_index
                and old_binding["source_sha256"] == config["source_sha256"]
                and old_binding["index_sha256"] == config["selected_index_sha256"],
                f"Archived scan binding differs for {file.path}",
            )
            if exists(marker):
                report, _ = read_marker(marker)
                require(
                    report["complete_provider_file"]
                    and report["binding_sha256"] == binding
                    and report["source_manifest_sha256"] == manifest.sha256
                    and report["source_sha256"] == config["source_sha256"]
                    and report["selected_index_sha256"] == config["selected_index_sha256"]
                    and report["file_index"] == file_index
                    and report["provider_path"] == file.path
                    and report["provider_rows"] == old["raw_rows"]
                    and report["matching_provider_rows"] == old["matching_provider_outputs"]
                    and report["distinct_selected_ids"] == old["candidate_rows"],
                    f"Existing projection disagrees with the frozen file: {file.path}",
                )
                data = read_bytes(report["matches"], config["max_locator_file_bytes"])
                require(
                    hashlib.sha256(data).hexdigest() == report["matches_sha256"], "Existing projection checksum differs"
                )
                if file_index == 0:
                    check_text_proof(report, config["recipe"])
                reports.append(marker)
                matching_rows += report["matching_provider_rows"]
                continue
            require(complete is None, f"Completed projection is missing its file receipt: {marker}")
            if time.monotonic() >= deadline:
                break
            local = temporary / "native-rows.parquet"
            proof = project_provider_uuid_locators(
                file.path,
                config["provider_uuid_field"],
                str(local_index),
                binding,
                str(local),
                expected_provider_rows=old["raw_rows"],
                max_read_bytes=min(config["max_provider_file_bytes"], config["max_provider_bytes"] - provider_bytes),
                max_sort_rows=config["max_provider_sort_rows"],
            )
            provider_bytes += proof["projected_column_bytes"]
            require(
                proof["matching_provider_rows"] == old["matching_provider_outputs"]
                and proof["distinct_selected_ids"] == old["candidate_rows"],
                f"Native projection counts differ from the archived scan for {file.path}",
            )
            allowed = min(config["max_candidate_file_bytes"], config["max_candidate_bytes"] - candidate_bytes)
            expected_digest, size = _archived_id_bytes(old["candidates"], old["candidate_rows"], allowed)
            require(expected_digest == proof["selected_id_set_sha256"], "Archived and projected selected ID sets differ")
            candidate_bytes += size
            proof.update(
                source_manifest_sha256=manifest.sha256,
                source_sha256=config["source_sha256"],
                selected_index_sha256=config["selected_index_sha256"],
                old_file_scan_binding=old_binding,
                file_index=file_index,
                candidate_id_column_bytes=size,
                source_catalog=catalogue,
            )
            if file_index == 0:
                proof["original_text_verification"] = _verify_first_file_text(
                    local, file.path, old["raw_rows"], config, deadline
                )
            destination = f"{root}/file={file_index:06d}/attempt={uuid4().hex}/matches.parquet"
            proof.update(
                matches=destination,
                matches_sha256=publish_file(local, destination, config["max_locator_file_bytes"]),
                matches_bytes=local.stat().st_size,
            )
            publish_marker(marker, proof)
            reports.append(marker)
            matching_rows += proof["matching_provider_rows"]
            local.unlink()
            print(
                json.dumps(
                    {
                        "complete_files": len(reports),
                        "matching_rows": matching_rows,
                        "new_provider_uuid_bytes": provider_bytes,
                        "new_candidate_id_bytes": candidate_bytes,
                    }
                ),
                flush=True,
            )
    if complete is not None:
        return complete
    result = {
        "complete_provider_projections": len(reports) == len(old_files),
        "complete_source": False,
        "full_cluster_complete": False,
        "binding_sha256": binding,
        "source_manifest_sha256": manifest.sha256,
        "files": len(reports),
        "expected_files": len(old_files),
        "new_provider_uuid_bytes": provider_bytes,
        "new_candidate_id_bytes": candidate_bytes,
        "matching_provider_rows": matching_rows,
        "duration_seconds": time.monotonic() - started,
        "file_completions": reports,
    }
    publish_marker(f"{root}/_progress.json", result)
    if result["complete_provider_projections"]:
        publish_marker(complete_path, result)
    return result


def main() -> None:
    parser = config_parser(__doc__)
    parser.add_argument("--output-root", help="Override the projection directory in the pinned config")
    parser.add_argument("--work-seconds", type=int, help="Override the per-attempt work time in the pinned config")
    args = parser.parse_args()
    config = load_config(args.config, args.config_sha256)
    if args.output_root is not None:
        config["output_root"] = args.output_root
    if args.work_seconds is not None:
        config["work_seconds"] = args.work_seconds
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    print(json.dumps(project(config)), flush=True)


if __name__ == "__main__":
    main()
