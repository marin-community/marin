# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.datakit.scripts.hero_row_locations import (
    hplt_compact_ingress,
    hplt_frozen_ingress_scan,
    hplt_projection,
    hplt_projection_wave,
    original_rows,
    source_provider_projection,
)
from experiments.datakit.scripts.hero_row_locations import hplt_frozen_ingress as ingress
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import sha256, stable_json


def test_archive_projection_verifies_exact_uuid_order_without_text_ranges(tmp_path):
    identities = ["a" * 32, "b" * 32, "a" * 32]
    raw_archive = tmp_path / "historical.parquet"
    pq.write_table(pa.table({"text": ["private original"] * 3, "id": identities}), raw_archive, row_group_size=2)
    raw = raw_archive.read_bytes()
    length = int.from_bytes(raw[-8:-4], "little")
    trailer = raw[-length - 8 :]
    meta = pq.read_metadata(raw_archive)
    groups = []
    ranges = [(0, 4), (len(raw) - len(trailer), len(raw))]
    for row_group in range(meta.num_row_groups):
        group = meta.row_group(row_group)
        column = group.column(1)
        start = column.dictionary_page_offset or column.data_page_offset
        size = column.total_compressed_size
        groups.append({"row_group": row_group, "range_start": start, "range_size": size, "rows": group.num_rows})
        ranges.append((start, start + size))
    archive = {
        "uri": "s3://marin-na/historical.parquet",
        "bytes": len(raw),
        "etag": '"fixture"',
        "footer_sha256": hashlib.sha256(trailer).hexdigest(),
        "footer_body_bytes": length + 16,
        "archived_id_column_compressed_bytes": sum(group["range_size"] for group in groups),
        "id_projection_ranges": groups,
        "eligible_rows": len(identities),
    }

    class ObjectReader:
        def invalidate_cache(self, _key):
            pass

        def info(self, _key):
            return {"size": len(raw), "ETag": archive["etag"]}

        def cat_file(self, _key, *, start, end):
            ranges.remove((start, end))
            return raw[start:end]

    archived, transferred = ingress.archived_uuid_order(ObjectReader(), archive, tmp_path / "projected.parquet")
    assert ranges == []
    assert transferred == ingress.archived_id_body_budget(archive)
    coordinates = pa.Table.from_arrays(
        [[bytes.fromhex(value) for value in identities], [7, 7, 7], [4, 6, 9]], schema=original_rows.PROVIDER_SCHEMA
    )
    assert ingress.verify_original_order(coordinates, archived, archive) == hashlib.sha256(archived).hexdigest()
    with pytest.raises(ValueError, match="diverge from the frozen HPLT ingress order"):
        ingress.verify_original_order(coordinates.take(pa.array([1, 0, 2])), archived, archive)


def test_frozen_ingress_replay_preserves_positional_bounds_without_claiming_empty_source_reads(monkeypatch):
    root = original_rows.PRIVATE + "test-hplt-ingress"
    payloads = {}

    def save(uri, value):
        raw = stable_json(value)
        payloads[uri] = raw
        return {"uri": uri, "size": len(raw), "sha256": sha256(raw)}

    def read(uri, cap):
        raw = payloads[uri]
        assert len(raw) <= cap
        return raw

    def pinned(uri, digest, cap):
        raw = read(uri, cap)
        assert sha256(raw) == digest
        return json.loads(raw)

    monkeypatch.setattr(hplt_compact_ingress, "read_bytes", read)
    monkeypatch.setattr(hplt_compact_ingress, "pinned_json", pinned)
    files = [
        {
            "index": i,
            "uri": f"https://example.invalid/{i}.jsonl.zst",
            "rows": 17,
            "max_bytes": 67,
            "original_pin": {"size": 67, "md5": "a" * 32},
        }
        for i in range(1294)
    ]
    carrier = {
        "source": "hplt_v3",
        "kind": "native-uuid",
        "provider_files": files,
        "normalized_main_output_dir": "s3://marin-us-east-02a/marin/normalized/example/outputs/main",
        "provider_eligibility": {
            "policy": source_provider_projection.HPLT_ELIGIBILITY_POLICY,
            "implementation_sha256": "a" * 64,
            "projected_rows": 2,
        },
    }
    bundle = {"schema": hplt_compact_ingress.BUNDLE_SCHEMA}
    bundle["original_plan"] = save(root + "/source.json", carrier)
    contributing = [192, 1292]
    empty = [i for i in range(len(files)) if i not in contributing]
    bundle["empty_archive"] = save(
        root + "/empty.json",
        {
            "schema": "hero-hplt-frozen-ingress-empty-file-audit-v1",
            "eligible_rows": 0,
            "body_bytes": len(empty) * ingress.EMPTY_SIZE,
            "objects": [
                {
                    "index": i,
                    "uri": ingress.archived_file(i),
                    "eligible_rows": 0,
                    "size": ingress.EMPTY_SIZE,
                    "sha256": ingress.EMPTY_SHA256,
                    "etag": ingress.EMPTY_MD5,
                }
                for i in empty
            ],
        },
    )
    bundle["archive_empty_control_failures"] = save(
        root + "/empty-controls.json",
        {
            "schema": "hero-hplt-frozen-ingress-archive-empty-controls-terminal-v1",
            "archived_empty_scope_retained": True,
            "controls": [
                {
                    "index": i,
                    "historical_archive_verified_empty": True,
                    "provider_checkpoint_accepted": False,
                    "errors": ["ValueError: Original HPLT compressed MD5 or byte size differs"],
                }
                for i in (330, 1119)
            ],
        },
    )
    archive_rows = {
        "eligible_rows": 1,
        "footer_body_bytes": 32,
        "bytes": 45,
        "archived_id_column_compressed_bytes": 4,
        "id_projection_ranges": [{"row_group": 0, "rows": 1, "range_start": 4, "range_size": 4}],
    }
    bundle["archive_footers"] = save(
        root + "/archives.json",
        {
            "files": [{**archive_rows, "index": i, "uri": ingress.archived_file(i)} for i in contributing],
        },
    )
    bundle["archive_mapping"] = save(
        root + "/mapping.json",
        {
            "all_1294_provider_index_uris_match_archived_enumeration": True,
            "three_critical_historical_implementations_match_current_frozen_ast": True,
            "observed_raw_files": len(files),
            "actual_frozen_normalization_controls": {
                "s3://marin-na/marin/normalized/example/.executor_status": {"status": "SUCCESS"},
                "s3://marin-na/marin/normalized/example/.executor_info": {
                    "executor_info": {"dependencies": [ingress.ROOT]}
                },
            },
        },
    )
    bundle["quarantined_checksum"] = save(
        root + "/quarantine.json",
        {
            "provider_file_index": 707,
            "provider_uri": files[707]["uri"],
            "expected_body_bytes": 67,
            "official_md5": "a" * 32,
            "observed_full_body_md5": "b" * 32,
            "coordinate_checkpoint_accepted": False,
        },
    )
    file_binding = hplt_projection_wave.file_binding(carrier, bundle["original_plan"]["sha256"])
    file_root = f"{root}/binding={file_binding}/files"
    original_marker = {}
    for index in contributing:
        directory = f"{file_root}/file={index:06d}"
        digest = "c" * 64
        original_marker[index] = save(
            directory + "/_complete.json",
            {
                "schema": hplt_projection.FILE_SCHEMA,
                "binding_sha256": file_binding,
                "file": files[index],
                "raw_rows": 17,
                "projected_rows": 1,
                "read_bytes": 67,
                "original_md5": "a" * 32,
                "payload": {
                    "path": f"{directory}/sha256={digest}/rows.parquet",
                    "sha256": digest,
                    "size": 32,
                    "rows": 1,
                },
            },
        )
    ordered_uuid = "d" * 64
    bundle["pilot_archive_parity"] = save(
        root + "/pilot.json",
        {
            "ordered_id_sha256": ordered_uuid,
            "original_projection_checkpoint": original_marker[192],
        },
    )
    archive_bytes = ingress.archived_id_body_budget(archive_rows)
    schedule = {
        "schema": hplt_frozen_ingress_scan.PLAN_SCHEMA,
        "num_tasks": 1,
        "gpus": 0,
        "assignments": [
            {
                "rank": 0,
                "indices": [192],
                "maximum_new_original_body_bytes": 0,
                "maximum_historical_uuid_body_bytes": 0,
                "reused_original_markers": [{"path": original_marker[192]["uri"], "index": 192}],
            }
        ],
        "contributing_provider_indices": contributing,
        "deferred_original_indices": [1292],
        "verified_unchanged_empty_archived_indices": empty,
        "expected_eligible_original_occurrences": 2,
        "provider_checkpoint_root": file_root,
        "original_file_binding_sha256": file_binding,
        "scheduler_failure_retries": 0,
        "scheduler_preemption_retries": 0,
        "exact_total_nonempty_original_bytes": 134,
        "maximum_new_original_body_bytes": 0,
        "maximum_historical_uuid_body_bytes": 0,
        "deferred_historical_uuid_body_bytes": archive_bytes,
        "source_plan": bundle["original_plan"],
        "archive_empty_audit": bundle["empty_archive"],
        "archive_footer_plan": bundle["archive_footers"],
        "frozen_ingress_index_mapping": bundle["archive_mapping"],
        "already_computed_pilot_order_parity": bundle["pilot_archive_parity"],
        "quarantined_707_checksum_discrepancy": bundle["quarantined_checksum"],
    }
    bundle["schedule"] = save(root + "/schedule.json", schedule)
    binding = {
        "source": carrier["source"],
        "provider_inventory_sha256": source_provider_projection.provider_identity(carrier),
        "schedule_sha256": bundle["schedule"]["sha256"],
        "archive_sha256": bundle["archive_footers"]["sha256"],
        "archive_empty_sha256": bundle["empty_archive"]["sha256"],
        "file_binding_sha256": file_binding,
        "worker_sha256": sha256(Path(hplt_frozen_ingress_scan.__file__).read_bytes()),
    }
    projection = f"{root}/frozen-ingress/binding={sha256(stable_json(binding))}"
    tasks = []
    for rank, index in enumerate(contributing):
        head = f"{projection}/task={rank:05d}"
        digest = "e" * 64
        receipt = save(
            head + "/_complete.json",
            {
                "schema": hplt_frozen_ingress_scan.TASK_SCHEMA,
                "rank": rank,
                "binding": binding,
                "files": [
                    {
                        "index": index,
                        "marker_sha256": original_marker[index]["sha256"],
                        "raw_rows": 17,
                        "projected_rows": 1,
                        "read_bytes": 67,
                        "original_md5": "a" * 32,
                        "ordered_uuid_sha256": ordered_uuid,
                        "historical_uuid_body_bytes": 0 if index == 192 else archive_bytes,
                    }
                ],
                "parts": {
                    "0": {
                        "path": f"{head}/partition=000/sha256={digest}/part-000.parquet",
                        "sha256": digest,
                        "size": 64,
                        "rows": 1,
                    }
                },
            },
        )
        tasks.append({"path": receipt["uri"], "size": receipt["size"], "sha256": receipt["sha256"]})
    seal = {
        "schema": hplt_frozen_ingress_scan.SEAL_SCHEMA,
        "binding": binding,
        "tasks": tasks,
        "independently_ordered_archived_uuid_parity": True,
        "complete_frozen_ingress_uuid_scope": True,
        "complete_unfiltered_original_scope": False,
        "archive_empty_indices": empty,
        "quarantined_707_checksum_discrepancy": bundle["quarantined_checksum"],
        "contributing_original_indices": contributing,
        "file_rows": [17] * len(files),
        "partitions": source_provider_projection.PARTITIONS,
        "projected_rows": 2,
        "original_body_bytes_verified": 134,
        "historical_uuid_body_bytes_verified": archive_bytes,
    }
    bundle["frozen_ingress_seal"] = save(projection + "/_complete.json", seal)
    verified = hplt_compact_ingress.verify(carrier, bundle)
    assert verified.provider_rows == 34 and verified.projected_rows == 2
    assert verified.file_rows[192] == verified.file_rows[1292] == 17
    assert all(verified.file_rows[i] == 0 for i in empty)
    assert verified.scope["checksum_discrepancy"] == bundle["quarantined_checksum"]
    assert verified.scope["archived_empty_controls_with_unverified_original_hashes"] == [330, 1119]
    assert verified.scope["complete_unfiltered_original_scope"] is False

    seal["archive_empty_indices"] = [i for i in empty if i != 707]
    bundle["frozen_ingress_seal"] = save(projection + "/_complete.json", seal)
    with pytest.raises(ValueError, match="all and only the historical eligible rows"):
        hplt_compact_ingress.verify(carrier, bundle)
