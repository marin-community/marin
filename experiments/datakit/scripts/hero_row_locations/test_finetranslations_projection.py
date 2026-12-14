# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.datakit.scripts.hero_row_locations import finetranslations_projection as projection
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import sha256
from experiments.datakit.store.provider_reconstruction import (
    ProviderTransform,
    ReconstructionRecipe,
    provider_normalizer,
    reconstruction_code_digests,
)


def test_original_projection_keeps_physical_rows_after_empty_records_and_duplicates(tmp_path, monkeypatch):
    raw = tmp_path / "original.parquet"
    table = pa.table(
        {
            "id": ["a", "empty", "a", "b"],
            "translated_text": ["hello", None, "hello", None],
            "og_full_text": ["bonjour", None, "bonjour", "salut"],
            "unused_provider_field": ["ignored"] * 4,
        }
    )
    table = table.replace_schema_metadata({b"original_footer": b"x" * projection.FOOTER_CAP})
    pq.write_table(table, raw, row_group_size=2)
    transform = ProviderTransform.FINETRANSLATIONS
    normalization_sha256, transform_sha256 = reconstruction_code_digests(transform)
    recipe = ReconstructionRecipe(
        transform=transform,
        text_field="text",
        id_field="id",
        max_whitespace_run_chars=128,
        normalization_sha256=normalization_sha256,
        transform_sha256=transform_sha256,
    )

    @contextmanager
    def open_local(scope, file, *, read_cap, signed_location=None, retry_body_bytes=0):
        with raw.open("rb") as stream:
            reader = projection.BoundedRemoteFile(stream, raw.stat().st_size, read_cap)
            transfer = {
                "provider_range_response_body_bytes": 0,
                "provider_range_requests": 0,
                "provider_range_throttles": 0,
                "provider_range_transient_errors": 0,
            }
            # Set these as reads occur, like the real range transport.
            original_read = reader.read

            def count(size):
                result = original_read(size)
                transfer["provider_range_response_body_bytes"] += len(result)
                transfer["provider_range_requests"] += 1
                return result

            monkeypatch.setattr(reader, "read", count)
            yield reader, transfer

    monkeypatch.setattr(projection, "open_original", open_local)
    monkeypatch.setattr(projection, "verified_cdn_location", lambda scope, file: "https://cdn.invalid/original.parquet")
    with open_local({}, {}, read_cap=projection.FOOTER_CAP) as (reader, _):
        with pytest.raises(ValueError, match="Invalid original provider footer size"):
            projection.footer_proof(reader)
    with open_local({}, {}, read_cap=projection.MAX_FOOTER_BYTES) as (reader, _):
        _, footer = projection.footer_proof(reader)
    replay = provider_normalizer(recipe)
    original_file = {"index": 7}
    selected, report = projection.project_file({}, original_file, footer, replay, (0, 3))

    assert selected["file_index"].to_pylist() == [7, 7, 7]
    assert selected["file_row"].to_pylist() == [0, 2, 3]
    first, repeated, last = selected["provider_uuid"].to_pylist()
    assert first == repeated and last != first
    assert report["anchors"][3]["text_sha256"] == sha256(b"salut")
    assert report["raw_rows"] == 4 and report["projected_rows"] == 3
    assert report["read_bytes"] == footer["footer_bytes"] + footer["projected_bytes"]
    assert report["range_requests"] == 7

    def project(file, expected):
        return projection.project_file({}, file, expected, replay)

    root = str(tmp_path / "proofs")
    payload, receipt = projection.projection_report(7, root, {}, original_file, footer, work=tmp_path, replay=project)
    assert payload.equals(selected)
    reused, repeated_receipt = projection.projection_report(
        7, root, {}, original_file, footer, work=tmp_path, replay=None
    )
    assert reused.equals(selected) and repeated_receipt == receipt

    (parquet,) = (tmp_path / "proofs").rglob("rows.parquet")
    parquet.write_bytes(bytes(parquet.stat().st_size))
    with pytest.raises(ValueError, match="digest differs"):
        projection.projection_report(7, root, {}, original_file, footer, work=tmp_path, replay=None)
