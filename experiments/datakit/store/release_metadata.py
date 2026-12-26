# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish bounded metadata samples only when every selected row has upstream coordinates."""

import hashlib
import json
import re
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join

from experiments.datakit.store.metadata import (
    DEFAULT_EMBEDDING_READ_BYTES,
    EMBEDDING_NOT_REQUESTED,
    METADATA_SCHEMA,
    ShardManifest,
    export_metadata_shard,
    write_metadata_bucket,
)
from experiments.datakit.store.upstream_locators import SourceManifest, validate_locator_mapping

_SOURCE_CATALOG = "sources.json"
SOURCE_ROW_TYPE = pa.struct(
    [
        pa.field("source_ref", pa.string(), nullable=False),
        pa.field("row_offset", pa.int64(), nullable=False),
        pa.field("file", pa.string(), nullable=False),
        pa.field("file_row_offset", pa.int64(), nullable=False),
    ]
)
RELEASE_SCHEMA = pa.schema(
    [
        METADATA_SCHEMA.field(name)
        for name in (
            "marin_source",
            "id",
            "cluster_id",
            "quality_bucket",
            "quality_score",
            "content_type",
            "harrier_embedding",
        )
    ]
    + [pa.field("source_rows", pa.list_(pa.field("item", SOURCE_ROW_TYPE, nullable=False)), nullable=False)]
)


def _check_public_reference(value: str) -> None:
    # Catalog entries name provider files or model revisions. Access URLs stay internal.
    if (
        not value
        or urlsplit(value).scheme
        or value.startswith("/")
        or any(c in value for c in "?#@")
        or ".." in Path(value).parts
    ):
        raise ValueError("Expected a public identifier or relative file path without credentials")


def _public_embedding_report(coverage: dict) -> dict:
    provenance = coverage["provenance"]
    if coverage["status"] == EMBEDDING_NOT_REQUESTED:
        return {**coverage, "provenance": None}
    _check_public_reference(provenance["model_name"])
    _check_public_reference(provenance["model_revision"])
    return {
        **coverage,
        "provenance": {
            "artifact_reference_sha256": hashlib.sha256(provenance["artifact"].encode()).hexdigest(),
            "model_name": provenance["model_name"],
            "model_revision": provenance["model_revision"],
            "embedding_dim": provenance["embedding_dim"],
            "quantization_scale": provenance["quantization_scale"],
            "quantization_range": provenance["quantization_range"],
        },
    }


def _attach_source_rows(
    selected: dict[tuple[str, int], dict], upstream_rows: str, source_manifests: dict[str, SourceManifest]
) -> dict:
    """Join every selected occurrence to its ordered locators and return the referenced catalog."""
    matched = set()
    referenced = set()
    fs, path = filesystem_for(upstream_rows)
    with fs.open(path, "rb") as stream:
        parquet = pq.ParquetFile(stream)
        for batch in parquet.iter_batches(columns=["id", "normalized_row", "source_rows"]):
            for mapping in batch.to_pylist():
                key = (mapping["id"], mapping["normalized_row"])
                if key not in selected:
                    continue
                if key in matched:
                    raise ValueError(f"Ambiguous upstream mapping for selected row {key}")
                locators = mapping["source_rows"]
                if not locators:
                    raise ValueError(f"No upstream rows for selected row {key}")
                for locator in locators:
                    if not locator or locator.get("source_ref") not in source_manifests:
                        raise ValueError(f"Missing or unknown upstream source reference for {key}")
                    validate_locator_mapping(source_manifests[locator["source_ref"]], locator)
                    referenced.add(locator["source_ref"])
                selected[key]["source_rows"] = locators
                matched.add(key)
    if missing := selected.keys() - matched:
        raise ValueError(f"Missing upstream coordinates for {len(missing)} selected occurrences")
    catalog = {}
    for key in sorted(referenced):
        source = source_manifests[key]
        ref = source.source_ref
        for value in (ref.dataset, ref.config, ref.split, ref.revision):
            _check_public_reference(value)
        for file in source.files:
            _check_public_reference(file.path)
        catalog[key] = source.public_record()
    return catalog


def export_release_metadata_shard(
    manifest: ShardManifest,
    upstream_rows: str,
    source_manifests: dict[str, SourceManifest],
    output_dir: str,
    *,
    cluster_view: int,
    max_rows: int,
    max_embedding_bytes: int = DEFAULT_EMBEDDING_READ_BYTES,
) -> dict:
    """Join a normalized-shard provenance sidecar and reject incomplete row mappings.

    The sidecar contains ``id``, ``normalized_row`` and ``source_rows`` for the
    normalized shard in ``manifest``. Locator lists preserve transform input
    order. This validates recorded coordinates against pinned file manifests;
    it does not prove that a transform supplied every necessary input row.
    """
    _check_public_reference(manifest.marin_source)
    destination_fs, destination = filesystem_for(output_dir)
    if destination_fs.exists(destination):
        raise FileExistsError(f"Use a fresh release output directory: {output_dir}")
    for key, source_manifest in source_manifests.items():
        if key != source_manifest.sha256:
            raise ValueError("Source catalog key does not match its pinned file manifest")
    with tempfile.TemporaryDirectory(prefix="metadata-release-") as temporary:
        result = export_metadata_shard(
            manifest, temporary, cluster_view=cluster_view, max_rows=max_rows, max_embedding_bytes=max_embedding_bytes
        )
        if result["harrier_embedding"]["budget_exhausted"]:
            raise ValueError("Embedding read budget exhausted before every candidate row group was checked")
        embedding = _public_embedding_report(result["harrier_embedding"])
        buckets = []
        selected = {}
        for output in result["outputs"]:
            rows = pq.ParquetFile(output["path"]).read().to_pylist()
            buckets.append((output, rows))
            for row in rows:
                if not re.fullmatch("[0-9a-f]{32}", row["id"]):
                    raise ValueError("Expected a normalized document hash in public metadata")
                selected[(row["id"], row["normalized_row"])] = row
        catalog = _attach_source_rows(selected, upstream_rows, source_manifests)
        # No public files are written until the whole selected sample passes.
        outputs = []
        for original, rows in buckets:
            relative = str(Path(original["path"]).relative_to(temporary))
            write_metadata_bucket(prefix_join(output_dir, relative), rows, RELEASE_SCHEMA)
            outputs.append({**original, "path": relative})
        report = {
            "status": "passed",
            "selected_occurrences": len(selected),
            "harrier_embedding": embedding,
            "outputs": outputs,
            "source_manifests": sorted(catalog),
            "source_catalog": _SOURCE_CATALOG,
            "validation": "coordinates checked; independent upstream transform replay required",
        }
        destination_fs.makedirs(destination, exist_ok=True)
        with destination_fs.open(prefix_join(destination, _SOURCE_CATALOG), "w") as stream:
            json.dump(catalog, stream, indent=2)
        with destination_fs.open(prefix_join(destination, "_complete.json"), "w") as stream:
            json.dump(report, stream, indent=2)
        return {
            **report,
            "outputs": [{**item, "path": prefix_join(output_dir, item["path"])} for item in outputs],
            "source_catalog": prefix_join(output_dir, _SOURCE_CATALOG),
        }
