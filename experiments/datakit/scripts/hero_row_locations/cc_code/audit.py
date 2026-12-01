# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Independently compare the CC Code source index with all sealed provider projections."""

import json
import sqlite3
from contextlib import ExitStack, closing
from heapq import merge
from itertools import groupby, zip_longest
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from experiments.datakit.scripts.hero_row_locations.cc_code.io import (
    config_parser,
    download,
    exists,
    load_config,
    parse_manifest,
    publish_marker,
    read_marker,
    require,
)
from experiments.datakit.store.normalized_provider_uuids import NATIVE_UUID_LOCATOR_SCHEMA
from experiments.datakit.store.upstream_locators import SourceFile

MAX_PROJECTION_ROWS = 5_000_000


def prepare_projection(path: Path, dest: Path, proof: dict, file: SourceFile) -> None:
    parquet = pq.ParquetFile(path)
    require(parquet.schema_arrow.equals(NATIVE_UUID_LOCATOR_SCHEMA), f"Invalid projection schema: {file.path}")
    require(parquet.metadata.num_rows == proof["matching_provider_rows"], f"Projection count changed: {file.path}")
    require(parquet.metadata.num_rows <= MAX_PROJECTION_ROWS, f"Projection exceeds row budget: {file.path}")
    fields = ["id", "file_row_offset", "is_selected_main"]
    values = parquet.read(columns=fields, use_threads=False)
    require(not any(c.null_count for c in values.columns), f"Null projection witness: {file.path}")
    if values.num_rows:
        bounds = pc.min_max(values["file_row_offset"]).as_py()
        require(0 <= bounds["min"] <= bounds["max"] < file.num_rows, f"Out-of-range projection row: {file.path}")
    result = values.sort_by([("id", "ascending"), ("file_row_offset", "ascending"), ("is_selected_main", "ascending")])
    pq.write_table(result, dest, row_group_size=32_768, compression="zstd")


def witnesses(stream: BinaryIO, file_index: int):
    for batch in pq.ParquetFile(stream).iter_batches(batch_size=8192, use_threads=False):
        ids, offsets, is_main = (c.to_pylist() for c in batch.columns)
        for identity, offset, main in zip(ids, offsets, is_main, strict=True):
            yield identity, file_index, offset, 0, int(main)


def compare_coordinates(db: sqlite3.Connection, projections: list[Path]) -> tuple[int, int, int, int]:
    primary = iter(
        db.execute("SELECT id,file_index,file_row,output_index,is_main,match_count FROM documents ORDER BY id")
    )
    alternatives = iter(
        db.execute(
            "SELECT id,file_index,file_row,output_index,is_main FROM alternatives "
            "ORDER BY id,file_index,file_row,output_index"
        )
    )
    alternative = next(alternatives, None)
    documents = physical = main_rows = alt_count = 0
    with ExitStack() as stack:
        parts = [witnesses(stack.enter_context(path.open("rb")), idx) for idx, path in enumerate(projections)]
        projected = groupby(merge(*parts), key=itemgetter(0))
        for expected_group, actual in zip_longest(projected, primary):
            require(expected_group is not None and actual is not None, "Index and projections have different ID sets")
            identity, records = expected_group
            require(identity == actual[0], "Index and projections differ on selected ID")
            first = next(records)[1:]
            if actual[5] == 1:
                require(
                    next(records, None) is None and first == actual[1:5] and first[3] == 1,
                    f"Single row differs for {identity.hex()}",
                )
                main_rows += 1
            else:
                entries = [first, *(r[1:] for r in records)]
                require(
                    len(entries) == len({row[:3] for row in entries}) == actual[5],
                    f"Witness multiplicity or uniqueness differs for {identity.hex()}",
                )
                preferred = min(entries, key=lambda row: (-row[3], *row[:3]))
                require(actual[1:5] == preferred and preferred[3] == 1, f"Primary differs for {identity.hex()}")
                other = [row for row in entries if row != preferred]
                for expected in other:
                    require(alternative == (identity, *expected), f"Alternative differs for {identity.hex()}")
                    alternative = next(alternatives, None)
                alt_count += len(other)
                main_rows += sum(row[3] for row in entries)
            documents += 1
            physical += actual[5]
            if documents % 10_000_000 == 0:
                print(json.dumps({"compared_documents": documents, "compared_locations": physical}), flush=True)
        require(alternative is None, "Index has extra alternatives")
    return documents, physical, main_rows, alt_count


def audit(config: dict) -> dict:
    """Compare every indexed coordinate and main flag against pinned projections."""
    projection, projection_sha = read_marker(config["projection_completion"])
    header, header_sha = read_marker(config["index_completion"])
    require(projection_sha == config["projection_completion_sha256"], "Projection manifest digest differs")
    require(header_sha == config["index_completion_sha256"], "Index completion digest differs")
    require(header["complete_index"] and header["complete_source_locators"], "CC Code locator index is incomplete")
    require(header["plan_sha256"] == config["plan_sha256"], "Index plan differs")
    require(projection["complete_provider_projections"], "Provider coverage incomplete")
    binding = projection["binding_sha256"]
    require(binding == header["uuid_binding_sha256"] == config["uuid_binding_sha256"], "UUID binding differs")
    catalog, catalog_sha = read_marker(header["source_catalog"])
    provider_catalog, provider_catalog_sha = read_marker(config["projection_catalog"])
    require(catalog == provider_catalog, "Index and projected provider catalogues differ")
    manifest_sha = header["binding"]["source_manifest_sha256"]
    spec = catalog[manifest_sha]
    manifest = parse_manifest(spec, manifest_sha)
    files = projection["file_completions"]
    require(manifest.sha256 == manifest_sha == projection["source_manifest_sha256"], "Provider manifest digest differs")
    require(
        len(set(files))
        == len(files)
        == len(manifest.files)
        == projection["expected_files"]
        == projection["files"]
        == header["completed_provider_files"]
        == config["provider_files"],
        "Provider inventory is incomplete",
    )
    require(header["index_bytes"] <= config["max_index_bytes"], "Index exceeds download budget")
    with TemporaryDirectory(prefix="hero-coordinate-audit-") as tmp:
        temp = Path(tmp)
        index = temp / "index.sqlite"
        download(header["index"], index, header["index_bytes"], header["index_sha256"])
        with closing(sqlite3.connect(index.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.execute("PRAGMA cache_size=-131072")
            require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "SQLite index integrity check failed")
            require(db.execute("PRAGMA foreign_key_check").fetchone() is None, "SQLite foreign key check failed")
            require(db.execute("SELECT sha256 FROM catalog").fetchall() == [(manifest_sha,)], "SQLite catalogue differs")
            require(db.execute("SELECT sha256 FROM native_binding").fetchall() == [(binding,)], "SQLite binding differs")
            require(db.execute("SELECT COUNT(*) FROM native_progress").fetchone() == (0,), "SQLite has incomplete files")
            chunks = dict(
                (path, (digest, rows)) for path, digest, rows in db.execute("SELECT path,digest,rows FROM chunks")
            )
            sorted_files = []
            projected_rows = projected_main_rows = projected_bytes = 0
            for i, (uri, file) in enumerate(zip(files, manifest.files, strict=True)):
                proof, _ = read_marker(uri)
                require(
                    proof["complete_provider_file"] and proof["proof_type"] == "retained_provider_uuid",
                    f"Incomplete file projection: {uri}",
                )
                require(
                    proof["binding_sha256"] == binding
                    and proof["source_manifest_sha256"] == manifest_sha
                    and proof["source_sha256"] == header["source_sha256"]
                    and proof["selected_index_sha256"] == header["selected_index_sha256"],
                    f"File proof binding differs: {uri}",
                )
                require(
                    proof["file_index"] == i
                    and proof["provider_path"] == file.path
                    and proof["provider_rows"] == file.num_rows,
                    f"File inventory differs: {uri}",
                )
                require(
                    chunks.pop(proof["matches"], None) == (proof["matches_sha256"], proof["matching_provider_rows"]),
                    f"SQLite chunk proof differs: {uri}",
                )
                size = proof["matches_bytes"]
                projected_bytes += size
                require(
                    size <= config["max_locator_file_bytes"] and projected_bytes <= config["max_total_locator_bytes"],
                    "Projections exceed download budget",
                )
                raw = temp / "projection.parquet"
                download(proof["matches"], raw, size, proof["matches_sha256"])
                dest = temp / f"ordered-{i:04d}.parquet"
                prepare_projection(raw, dest, proof, file)
                raw.unlink()
                sorted_files.append(dest)
                projected_rows += proof["matching_provider_rows"]
                projected_main_rows += proof["selected_main_provider_rows"]
                if (i + 1) % 8 == 0:
                    print(json.dumps({"verified_projections": i + 1, "projected_rows": projected_rows}), flush=True)
            require(not chunks, "SQLite has unknown source projections")
            docs, rows, main, alts = compare_coordinates(db, sorted_files)
    require(docs == header["summary"]["distinct_documents"] == config["expected_documents"], "Document count differs")
    require(
        rows == projected_rows == projection["matching_provider_rows"] == config["expected_witnesses"],
        "Physical row count differs",
    )
    require(
        main == projected_main_rows and alts == header["summary"]["alternate_locations"] == rows - docs,
        "Main or alternative row count differs",
    )
    return {
        "every_source_coordinate_and_main_flag_independently_checked": True,
        "deterministic_primary_and_all_alternatives_checked": True,
        "index_sha256": header["index_sha256"],
        "index_completion_sha256": header_sha,
        "projection_completion_sha256": projection_sha,
        "index_catalog_sha256": catalog_sha,
        "projection_catalog_sha256": provider_catalog_sha,
        "binding_sha256": binding,
        "plan_sha256": header["plan_sha256"],
        "source_sha256": header["source_sha256"],
        "distinct_documents": docs,
        "physical_locations": rows,
        "main_physical_rows": main,
        "alternate_locations": alts,
        "provider_files": len(files),
        "read_bytes": {"index": header["index_bytes"], "locators": projected_bytes},
        "complete_source": False,
        "full_cluster_complete": False,
    }


def main() -> None:
    parser = config_parser(__doc__)
    parser.add_argument("--output", help="Override the audit report destination in the pinned config")
    args = parser.parse_args()
    config = load_config(args.config, args.config_sha256)
    output = args.output if args.output is not None else config["audit_output"]
    require(not exists(output), "Audit output already exists")
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    report = audit(config)
    publish_marker(output, report)
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
