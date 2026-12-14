# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recover current HPLT line numbers after verifying archived eligible text and UUID order."""

import hashlib
import re

import numpy as np
import pyarrow as pa

from experiments.datakit.scripts.hero_row_locations import hplt_current_text_witness as witness
from experiments.datakit.scripts.hero_row_locations import hplt_frozen_ingress, original_rows
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    require,
    sha256,
    stable_json,
)

CURRENT_SCHEMA = "hero-hplt-current-file-witness-v2"


def _pilot_file(entry: dict, receipt: dict, marker: dict) -> dict:
    """Check the pilot's split prefix/suffix comparison against its one-shot capture."""
    comparison = entry["comparison"]
    file = entry["file"]
    source = marker["source_pin"]
    require(
        file["index"] == source["index"] == witness.INDEX
        and file["uri"] == source["uri"]
        and file["original_pin"]["ETag"] == source["ETag"]
        and marker["http_before"] == marker["http_get"] == marker["http_after"]
        and comparison["inputs"]["current_snapshot_receipt_sha256"] == entry["current"]["sha256"]
        and comparison["current_body_identity"]["sha256"] == marker["observed_current_body_sha256"]
        and comparison["archived_ordered_uuid_and_text_sha256_pairs_sha256"] == receipt["archive_pair_sha256"]
        and comparison["ordered_uuid_sha256"] == receipt["uuid_sha256"]
        and comparison["uuid_order_matches"] is True
        and comparison["uuid_multiplicities_match"] is True
        and comparison["archived_eligible_rows"]
        == comparison["current_eligible_rows"]
        == comparison["exact_text_matched_rows"]
        == receipt["rows"]
        and comparison["different_text_rows"] == comparison["unverified_archived_text_rows"] == 0
        and comparison["historical_original_physical_offsets_verified"] is False,
        "HPLT pilot comparison differs from its capture",
    )
    return file


def _coordinates(marker: dict, prefix: str, receipt: dict) -> pa.Table:
    parts = marker["parts"]
    require(
        parts
        and sum(p["rows"] for p in parts) == receipt["rows"]
        and sum(p["size"] for p in parts) <= witness.MAX_TYPED_BYTES,
        "HPLT coordinate manifest changed",
    )
    previous = -1
    order = hashlib.sha256()
    pairs = hashlib.sha256()
    tables = []
    for ordinal, part in enumerate(parts):
        require(
            part["path"] == f"{prefix}/sha256={part['sha256']}/part-{ordinal:05d}.parquet"
            and 0 < part["rows"] <= witness.PART_ROWS,
            "HPLT witness part outside ordered capture",
        )
        table = original_rows.read_table(part, witness.SCHEMA, witness.MAX_PART_BYTES)
        require(all(not column.null_count for column in table.columns), "Null HPLT coordinate or fingerprint")
        offsets = table["file_row"].to_numpy()
        require(
            previous < offsets[0]
            and offsets[-1] < marker["observed_current_raw_rows"]
            and np.all(offsets[1:] > offsets[:-1]),
            "HPLT line numbers repeated, reordered or outside current body",
        )
        previous = int(offsets[-1])
        # The archive digest interleaves the 16-byte UUID and 32-byte text digest per occurrence.
        records = np.empty((len(table), 48), dtype=np.uint8)
        for name, start, width in (("provider_uuid", 0, 16), ("text_sha256", 16, 32)):
            column = table[name].combine_chunks()
            raw = np.frombuffer(
                column.buffers()[1], dtype=np.uint8, count=len(table) * width, offset=column.offset * width
            )
            records[:, start : start + width] = raw.reshape(-1, width)
            if name == "provider_uuid":
                order.update(raw)
        pairs.update(records)
        indices = pa.array(np.full(len(table), receipt["index"], dtype=np.int32))
        tables.append(
            pa.Table.from_arrays(
                [table["provider_uuid"], indices, table["file_row"]], schema=original_rows.PROVIDER_SCHEMA
            )
        )
    require(
        order.hexdigest() == receipt["uuid_sha256"] and pairs.hexdigest() == receipt["archive_pair_sha256"],
        "HPLT ordered UUID or text differs from archived eligible occurrences",
    )
    return pa.concat_tables(tables)


def current_coordinates(entry: dict, receipt: dict, plan_sha256: str) -> tuple[pa.Table, dict]:
    """Read one pinned witness in eligible order, retaining duplicate UUIDs and physical line gaps.

    The caller pins the comparison plan and its independently audited receipts.
    The returned line numbers address only the current body identified by the report.
    """
    archive = entry["archive"]
    index = archive["index"]
    current = entry["current"]
    require(
        receipt["plan"] == plan_sha256
        and receipt["binding"] == sha256(stable_json(entry))
        and receipt["index"] == index
        and archive["uri"] == hplt_frozen_ingress.archived_file(index)
        and archive["eligible_rows"] == receipt["rows"] == receipt["exact_text_rows"] > 0
        and receipt["different_text_rows"] == 0
        and receipt["uuid_sha256"] == entry["uuid_sha256"]
        and receipt["historical_physical_offsets_verified"] is False,
        "HPLT comparison does not establish exact archived eligible content",
    )
    marker = pinned_json(current["path"], current["sha256"], MIB)
    prefix = current["path"].removesuffix("/_complete.json")
    if marker["schema"] == witness.RECEIPT_SCHEMA:
        file = _pilot_file(entry, receipt, marker)
        http = marker["http_before"]
    else:
        require(
            marker["schema"] == CURRENT_SCHEMA
            and marker["archived_eligible_uuid_order_verified"] is True
            and marker["observed_current_ordered_uuid_sha256"] == receipt["uuid_sha256"]
            and marker["historical_eligible_uuid_order"]["sha256"] == receipt["uuid_sha256"]
            and marker["historical_eligible_uuid_order"]["rows"] == receipt["rows"],
            "HPLT current capture differs from historical UUID inventory",
        )
        file = marker["file"]
        http = marker["http_representation"]
    require(
        file["index"] == index
        and prefix.endswith(f"/file={index:06d}/binding={marker['scope_sha256']}")
        and marker["source_plan_sha256"] == witness.SOURCE_PLAN_SHA
        and marker["observed_current_eligible_rows"] == receipt["rows"]
        and marker["observed_current_compressed_bytes"] == file["original_pin"]["size"] == http["size"]
        and file["original_pin"]["ETag"] == http["etag"]
        and re.fullmatch("[0-9a-f]{64}", marker["observed_current_body_sha256"]) is not None
        and marker["historical_row_position_credit"] == 0,
        "HPLT witness does not match its provider representation",
    )
    table = _coordinates(marker, prefix, receipt)
    return table, {
        "index": index,
        "file": file,
        "raw_rows": marker["observed_current_raw_rows"],
        "projected_rows": len(table),
        "observed_current_body_sha256": marker["observed_current_body_sha256"],
        "observed_current_md5": marker["observed_current_md5"],
        "ordered_uuid_sha256": receipt["uuid_sha256"],
        "archive_pair_sha256": receipt["archive_pair_sha256"],
        "current": current,
        "historical_physical_offsets_verified": False,
    }
