# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise source-wide physical projection and compact selection keys."""

import gzip
import json
from copy import deepcopy
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from uuid import UUID
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import (
    compact_preserved_projection,
    compact_selection_keys,
    compact_sidecar_audit,
    compact_source_replay,
    nsf_awards_projection,
    original_rows,
    partitioned_projection,
    source_provider_projection,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21 import uuid_index
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import sha256, stable_json
from experiments.datakit.scripts.hero_row_locations.test_original_rows import _inputs
from experiments.datakit.scripts.metadata_all_cluster_selection import LEDGER_SCHEMA, SHARD_SCHEMA
from experiments.datakit.scripts.metadata_all_cluster_verification import INDEX_SCHEMA, SEAL_SCHEMA, SUMMARY_SCHEMA
from experiments.datakit.store.provider_reconstruction import (
    ProviderTransform,
    ReconstructionRecipe,
    reconstruction_code_digests,
)


def _artifact(path, raw):
    path.write_bytes(raw)
    return {"path": str(path), "size": len(raw), "sha256": sha256(raw)}


def test_nsf_awards_preserves_original_ordinals_and_defers_changed_or_ambiguous_records():
    archived = pa.table(
        {
            "awd_id": ["1", "2", "3", "4"],
            "text": ["Title\n\nCurrent abstract", "Old abstract", "Repeated abstract", "Removed award"],
        }
    )
    stream = BytesIO()
    with ZipFile(stream, "w") as source:
        source.writestr("README", "Ignored")
        source.writestr("new.json", json.dumps({"awd_id": "5", "awd_abstract_narration": "New award"}))
        source.writestr(
            "matching.json",
            json.dumps({"awd_id": "1", "awd_titl_txt": "Title", "awd_abstract_narration": "Current abstract"}),
        )
        source.writestr("changed.json", json.dumps({"awd_id": "2", "awd_abstract_narration": "Changed abstract"}))
        for name in ("duplicate-a.json", "duplicate-b.json"):
            source.writestr(name, json.dumps({"awd_id": "3", "awd_abstract_narration": "Repeated abstract"}))
    recipe = ReconstructionRecipe(
        ProviderTransform.DIRECT, "text", "awd_id", 128, *reconstruction_code_digests(ProviderTransform.DIRECT)
    )
    table, members, proof = nsf_awards_projection.archive_coordinates(stream.getvalue(), archived, 9, asdict(recipe))
    assert members == 6
    assert table["file_index"].to_pylist() == [9]
    assert table["file_row"].to_pylist() == [2]
    assert proof["historical_rows_without_unique_current_member"] == 3


def test_full_digest_native_archive_binds_origins_and_limits_total_assigned_bytes(tmp_path):
    object_size = source_provider_projection.MAX_ARCHIVE_TASK_BYTES * 3 // 4
    files = [
        {
            "index": index,
            "uri": f"s3://marin-us-east-02a/marin/raw/native/{index}.parquet",
            "origin": f"hf://datasets/owner/native@{'a' * 40}/{index}.parquet",
            "original_git_blob": "b" * 40,
            "original_pin": {"size": object_size, "sha256": "c" * 64},
            "pin": {"size": object_size, "ETag": f"archive-{index}"},
            "rows": 2,
            "max_bytes": object_size,
            "read_mode": "verified-local-parquet",
        }
        for index in range(2)
    ]
    carrier = {
        "schema": source_provider_projection.CARRIER_SCHEMA,
        "source": "native",
        "kind": "native-uuid",
        "provider_field": "uuid",
        "normalized_field": "uuid",
        "normalized_main_output_dir": "frozen/outputs/main",
        "normalized_duplicate_output_dir": "frozen/outputs/dups",
        "expected_provider_rows": 4,
        "provider_files": files,
    }
    manifest = tmp_path / "carrier.json"
    role = _artifact(manifest, stable_json(carrier))
    loaded = source_provider_projection.load_carrier(role["path"], role["sha256"], None)
    binding = {"provider_inventory_sha256": source_provider_projection.provider_identity(loaded), "scan_tasks": 1}
    with pytest.raises(ValueError, match="archive rank exceeds"):
        source_provider_projection.project_task(loaded, binding, 0, str(tmp_path), tmp_path)

    files[0]["original_pin"]["sha256"] = "invalid"
    bad = _artifact(manifest, stable_json(carrier))
    with pytest.raises(ValueError, match="full immutable original verification"):
        source_provider_projection.load_carrier(bad["path"], bad["sha256"], None)


def test_finepdfs_only_credits_unique_uuids_and_retains_conflicts():
    unique, reused, repeated, missing = (bytes([i]) * 16 for i in range(4))
    bindings = pa.Table.from_arrays(
        [
            [unique, reused, reused, repeated, missing],
            [unique, reused, unique, repeated, unique],
            [0] * 5,
            [0, 1, 2, 3, 0],
            [0, 1, 2, 3, 0],
            [True, True, True, True, False],
            [30] * 5,
        ],
        schema=compact_selection_keys.KEY_SCHEMA,
    )
    provider = pa.Table.from_arrays(
        [[unique, reused, repeated, repeated], [0, 0, 0, 1], [0, 1, 2, 0]], schema=original_rows.PROVIDER_SCHEMA
    )
    matched, unresolved, evidence = compact_source_replay._unique_native_identity_bindings(bindings, provider)
    assert matched["normalized_row"].to_pylist() == [0]
    assert unresolved["normalized_row"].to_pylist() == [1, 2, 3]
    assert evidence["deferred_bindings"]["provider_uuid"].to_pylist() == [missing, reused, reused, repeated]
    assert evidence["deferred_candidates"]["file_row"].to_pylist() == [1, 2, 0]


def test_preserved_original_projection_rejects_changed_recipe_and_repeated_offset(tmp_path):
    file = {"index": 0, "rows": None, "pin": {"size": 20}, "original_pin": {"size": 20}}
    plan = {
        "source": "example",
        "kind": "canonical-content",
        "recipe": {"transform": "direct"},
        "normalized_main_output_dir": "frozen",
        "expected_provider_rows": 2,
        "provider_files": [file],
    }
    plan_digest = sha256(stable_json(plan))
    coordinates = pa.Table.from_arrays([[bytes(16), bytes(16)], [0, 0], [0, 1]], schema=original_rows.PROVIDER_SCHEMA)
    path = tmp_path / "original-coordinates.parquet"
    pq.write_table(coordinates, path)
    receipt = {
        "plan_sha256": plan_digest,
        "file": file,
        "raw_rows": 2,
        "read_bytes": 20,
        "rows": {**_artifact(path, path.read_bytes()), "rows": 2},
    }
    seal = {
        "complete_source_locators": True,
        "source": plan["source"],
        "plan_sha256": plan_digest,
        "provider_files": 1,
        "provider_rows": 2,
        "provider_receipts_sha256": sha256(stable_json([receipt])),
    }
    proof = _artifact(tmp_path / "_complete.json", stable_json(seal))
    evidence = {
        "legacy_completion": {"uri": proof["path"], "sha256": proof["sha256"]},
        "legacy_plan": plan,
        "file_receipts": [receipt],
    }
    exact = {**file, "rows": 2, "read_mode": "verified-compressed"}
    carrier = {**plan, "provider_files": [exact]}
    assert compact_preserved_projection.bind_prior_projection(carrier, evidence) == [receipt]
    assert compact_preserved_projection.verified_file_coordinates(exact, receipt).equals(coordinates)
    with pytest.raises(ValueError, match="audited original file"):
        compact_preserved_projection.bind_prior_projection({**carrier, "recipe": {"transform": "other"}}, evidence)
    repeated = coordinates.take(pa.array([0, 0]))
    pq.write_table(repeated, path)
    repeat_receipt = {**receipt, "rows": {**_artifact(path, path.read_bytes()), "rows": 2}}
    with pytest.raises(ValueError, match="repeat"):
        compact_preserved_projection.verified_file_coordinates(exact, repeat_receipt)


def test_source_projection_preserves_all_native_file_coordinates(tmp_path, monkeypatch):
    monkeypatch.setattr(original_rows, "provider_snapshot", lambda fs, key: {"size": fs.size(key)})
    plan, _, _ = _inputs(tmp_path, "native-uuid")
    u0 = bytes.fromhex("40000000000000000000000000000001")
    u1 = bytes.fromhex("ff000000000000000000000000000011")
    for index, values in enumerate(((u0, u1, u0), (u1, u0))):
        source = tmp_path / f"original-{index}.parquet"
        pq.write_table(pa.table({"uuid": [str(UUID(bytes=value)) for value in values]}), source)
        spec = {**plan["provider_files"][0], "index": index, "uri": str(source), "rows": len(values)}
        spec["pin"] = {"size": source.stat().st_size}
        if index == 0:
            plan["provider_files"] = [spec]
        else:
            plan["provider_files"].append(spec)
    binding = {"provider_inventory_sha256": source_provider_projection.provider_identity(plan), "scan_tasks": 1}
    work = tmp_path / "work"
    work.mkdir()
    root = str(tmp_path / "output")
    original_matches = original_rows.provider_matches
    physical_reads = []

    def count_matches(plan, file, candidate_offsets):
        physical_reads.append(file["index"])
        return original_matches(plan, file, candidate_offsets)

    monkeypatch.setattr(original_rows, "provider_matches", count_matches)
    receipt = source_provider_projection.project_task(plan, binding, 0, root, work)
    assert source_provider_projection.project_task(plan, binding, 0, root, work) == receipt
    assert physical_reads == [0, 1]
    result = source_provider_projection.seal_projection(plan, binding, root)
    assert result["provider_rows"] == 5
    assert set(receipt["parts"]) == {"64", "255"}
    assert pq.ParquetFile(receipt["parts"]["64"]["path"]).read().to_pylist() == [
        {"provider_uuid": u0, "file_index": 0, "file_row": 0},
        {"provider_uuid": u0, "file_index": 0, "file_row": 2},
        {"provider_uuid": u0, "file_index": 1, "file_row": 1},
    ]


def test_partition_writer_accepts_sliced_twenty_byte_keys(tmp_path):
    schema = pa.schema([("sha1_git", pa.binary(20)), ("offset", pa.int64())])
    table = pa.Table.from_arrays(
        [[b"\x00" * 20, b"\xff" * 20, b"\x01" * 20], [0, 1, 2]],
        schema=schema,
    ).slice(1)
    parts = partitioned_projection.write_partitioned_tables(
        [table],
        tmp_path,
        str(tmp_path / "sha1"),
        schema=schema,
        key_column="sha1_git",
        partitions=256,
        max_part_bytes=1024**2,
    )
    assert sorted(parts) == ["1", "255"]
    assert pq.ParquetFile(parts["255"]["path"]).read().to_pylist() == [{"sha1_git": b"\xff" * 20, "offset": 1}]


@pytest.mark.parametrize("expected_count", ["expected_provider_rows", "expected_projected_rows"])
@pytest.mark.parametrize("read_mode", ["verified-compressed", "verified-jsonl"])
def test_canonical_archive_requires_exact_original_hash_even_with_pinned_row_count(
    tmp_path, monkeypatch, expected_count, read_mode
):
    rows = b'{"text":"one"}\n{"text":""}\n{"text":"one"}\n'
    compressed = read_mode == "verified-compressed"
    data = gzip.compress(rows) if compressed else rows
    filename = "original.json.gz" if compressed else "original.jsonl"
    local = tmp_path / filename
    local.write_bytes(data)
    worker = original_rows
    monkeypatch.setattr(worker, "filesystem_for", lambda path: filesystem_for(str(local)))
    monkeypatch.setattr(worker, "provider_snapshot", lambda fs, key: {"size": fs.size(key)})
    normalizer, transform = reconstruction_code_digests(ProviderTransform.DIRECT)
    recipe = ReconstructionRecipe(ProviderTransform.DIRECT, "text", "id", 128, normalizer, transform)
    size = len(data)
    file = {
        "index": 4,
        "uri": f"s3://marin-us-east-02a/marin/raw/fixture/{filename}",
        "origin": f"hf://datasets/fake/source@{'a' * 40}/{filename}",
        "rows": 3,
        "max_bytes": size,
        "pin": {"size": size},
        "original_pin": {"size": size, "sha256": sha256(data)},
        "read_mode": read_mode,
    }
    carrier = {"kind": "canonical-content", "recipe": asdict(recipe)}
    table, read, rows = source_provider_projection._archive_matches(carrier, file)
    assert (read, rows) == (size, 3)
    assert table["file_row"].to_pylist() == [0, 2]
    assert table["file_index"].to_pylist() == [4, 4]
    assert len(set(table["provider_uuid"].to_pylist())) == 1
    dropped_count = {
        **carrier,
        "schema": source_provider_projection.CARRIER_SCHEMA,
        "source": "fixture",
        "normalized_main_output_dir": str(tmp_path / "normalized"),
        expected_count: 3 if expected_count == "expected_provider_rows" else 2,
        "provider_files": [{**file, "index": 0, "rows": None}],
    }
    plan = _artifact(tmp_path / "carrier.json", stable_json(dropped_count))
    loaded = source_provider_projection.load_carrier(plan["path"], plan["sha256"], None)
    assert stable_json(loaded) == stable_json(dropped_count)
    binding = {"provider_inventory_sha256": source_provider_projection.provider_identity(dropped_count), "scan_tasks": 1}
    work = tmp_path / "work"
    work.mkdir()
    root = str(tmp_path / "projected")
    source_provider_projection.project_task(dropped_count, binding, 0, root, work)
    assert source_provider_projection.seal_projection(dropped_count, binding, root)["projected_rows"] == 2
    with pytest.raises(ValueError, match="pinned file and physical-row scope"):
        source_provider_projection.seal_projection({**dropped_count, expected_count: 4}, binding, root)
    file["original_pin"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Original bytes differ"):
        source_provider_projection._archive_matches(carrier, file)


def test_pinned_hub_parquet_checks_full_bytes_and_retains_physical_offsets(tmp_path, monkeypatch):
    parquet = tmp_path / "original.parquet"
    pq.write_table(pa.table({"text": ["one", "", "one"]}), parquet)
    data = parquet.read_bytes()
    size = len(data)
    uri = "hf://datasets/fake/source@" + "a" * 40 + "/original.parquet"
    local_store = filesystem_for(str(parquet))
    monkeypatch.setattr(uuid_index, "filesystem_for", lambda _: local_store)
    monkeypatch.setattr(original_rows, "filesystem_for", lambda _: local_store)
    file = {
        "index": 4,
        "uri": uri,
        "origin": uri,
        "rows": 3,
        "max_bytes": size,
        "pin": {"size": size},
        "original_pin": {"size": size, "sha256": sha256(data)},
        "read_mode": "verified-local-parquet",
    }
    normalizer, transform = reconstruction_code_digests(ProviderTransform.DIRECT)
    recipe = ReconstructionRecipe(ProviderTransform.DIRECT, "text", "id", 128, normalizer, transform)
    carrier = {"kind": "canonical-content", "recipe": asdict(recipe)}
    matches, read, rows = source_provider_projection._archive_matches(carrier, file)
    assert (read, rows) == (size, 3)
    assert matches["file_row"].to_pylist() == [0, 2]
    assert matches["file_index"].to_pylist() == [4, 4]
    parquet.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="object digest changed"):
        source_provider_projection._archive_matches(carrier, file)


def test_original_jsonl_checks_digest_even_when_pinned_row_count_matches(tmp_path, monkeypatch):
    data = b'{"text":"one"}\n{"text":""}\n{"text":"one"}\n'
    path = tmp_path / "original.jsonl"
    path.write_bytes(data)
    monkeypatch.setattr(original_rows, "filesystem_for", lambda _: filesystem_for(str(path)))
    monkeypatch.setattr(original_rows, "provider_snapshot", lambda fs, key: {"size": fs.size(key)})
    normalizer, transform = reconstruction_code_digests(ProviderTransform.DIRECT)
    recipe = ReconstructionRecipe(ProviderTransform.DIRECT, "text", "id", 128, normalizer, transform)
    file = {
        "index": 7,
        "uri": "s3://marin-us-east-02a/marin/raw/fixture/original.jsonl",
        "origin": "hf://datasets/fake/source@" + "a" * 40 + "/original.jsonl",
        "rows": 3,
        "max_bytes": len(data),
        "pin": {"size": len(data)},
        "original_pin": {"size": len(data), "sha256": sha256(data)},
        "read_mode": "verified-jsonl",
    }
    carrier = {"kind": "canonical-content", "recipe": asdict(recipe)}
    table, bytes_read, rows = source_provider_projection._archive_matches(carrier, file)
    assert (bytes_read, rows) == (len(data), 3)
    assert table["file_index"].to_pylist() == [7, 7]
    assert table["file_row"].to_pylist() == [0, 2]
    path.write_bytes(data.replace(b'"one"', b'"two"'))
    with pytest.raises(ValueError, match="Original bytes differ"):
        source_provider_projection._archive_matches(carrier, file)


def test_hplt_provider_eligibility_reconciles_all_original_and_eligible_rows(tmp_path):
    eligibility = {
        "policy": source_provider_projection.HPLT_ELIGIBILITY_POLICY,
        "implementation_sha256": "f" * 64,
        "projected_rows": 10,
    }
    provider_files = [
        {"index": i, "uri": f"fixture-{i}.jsonl.zst", "rows": None, "original_pin": {"size": size, "md5": digest}}
        for i, (size, digest) in enumerate(((104, "a" * 32), (198, "b" * 32)))
    ]
    carrier = {
        "schema": source_provider_projection.CARRIER_SCHEMA,
        "source": "hplt_v3",
        "kind": "native-uuid",
        "normalized_field": "source_id",
        "normalized_main_output_dir": "main",
        "normalized_duplicate_output_dir": "dups",
        "provider_files": provider_files,
        "provider_eligibility": eligibility,
        "expected_provider_rows": 16,
    }
    raw = stable_json(carrier)
    ref = _artifact(tmp_path / "hplt-carrier.json", raw)
    assert source_provider_projection.load_carrier(ref["path"], ref["sha256"], None) == carrier
    unfiltered = {field: carrier[field] for field in ("source", "kind", "provider_files")}
    assert source_provider_projection.provider_identity(unfiltered) == sha256(stable_json(unfiltered))
    assert source_provider_projection.provider_identity(carrier) != source_provider_projection.provider_identity(
        unfiltered
    )
    provider = {
        "binding": {"provider_eligibility": eligibility},
        "file_rows": [9, 7],
        "provider_rows": 16,
        "projected_rows": 10,
    }
    reports = [
        {
            "files": [
                {"index": 0, "raw_rows": 9, "projected_rows": 7, "read_bytes": 104, "original_md5": "a" * 32},
                {"index": 1, "raw_rows": 7, "projected_rows": 3, "read_bytes": 198, "original_md5": "b" * 32},
            ],
            "parts": {"42": {"rows": 10}},
        }
    ]
    check = compact_source_replay._check_projection_files
    assert check(carrier, provider, reports) == 10
    with pytest.raises(ValueError, match="partition payload counts"):
        check(unfiltered, provider, reports)

    wrong_scope = {**provider, "binding": {"provider_eligibility": {**eligibility, "implementation_sha256": "b" * 64}}}
    with pytest.raises(ValueError, match="exact original eligibility"):
        check(carrier, wrong_scope, reports)

    truncated = deepcopy(reports)
    truncated[0]["files"][0]["read_bytes"] = 103
    with pytest.raises(ValueError, match="raw compressed bytes"):
        check(carrier, provider, truncated)

    wrong_rows = deepcopy(reports)
    wrong_rows[0]["files"][1]["raw_rows"] = 6
    with pytest.raises(ValueError, match="original physical rows"):
        check(carrier, provider, wrong_rows)

    dropped = deepcopy(reports)
    dropped[0]["files"][1]["projected_rows"] = 2
    dropped[0]["parts"]["42"]["rows"] = 9
    with pytest.raises(ValueError, match="eligible original rows"):
        check(carrier, {**provider, "projected_rows": 9}, dropped)


def test_shared_canonical_audit_reports_removed_occurrences_and_keeps_duplicate_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(source_provider_projection, "PARTITIONS", 1)
    present = bytes(16)
    missing = b"\x00" * 15 + b"\x01"
    keys = pa.Table.from_arrays(
        [[present, missing], [present, missing], [0, 0], [0, 1], [2, 3], [True, True], [6, 22]],
        schema=compact_selection_keys.KEY_SCHEMA,
    )
    provider = pa.Table.from_arrays([[present, present], [0, 0], [0, 1]], schema=original_rows.PROVIDER_SCHEMA)
    joined_root = str(tmp_path / "replay")
    inp = _artifact(
        tmp_path / "input.json",
        stable_json(
            {
                "partition": 0,
                "keys": [original_rows.write_table(keys, tmp_path, "keys.parquet", joined_root, 1024**2)],
                "provider": [original_rows.write_table(provider, tmp_path, "original.parquet", joined_root, 1024**2)],
            }
        ),
    )
    plan = {
        "root": joined_root,
        "binding": {"kind": "canonical-content"},
        "file_rows": [2],
        "provider_files": 1,
        "provider_rows": 2,
        "selected_occurrences": 2,
        "quality_counts_by_cluster": {"6": {"2": 1}, "22": {"3": 1}},
        "parts": [{"uri": inp["path"], "sha256": inp["sha256"]}],
    }
    digest = sha256(stable_json(plan))
    joined = compact_source_replay.partition_locations(plan, digest, 0, tmp_path, verify=False)
    compact_source_replay.partition_locations(plan, digest, 0, tmp_path, verify=True)
    sealed = compact_source_replay.seal_source(plan, digest)
    assert sealed["complete_audit"] and not sealed["complete_source_locators"]
    assert sealed["matched_occurrences"] == 1 and sealed["unmatched_occurrences"] == 1
    assert sealed["matched_quality_counts_by_cluster"] == {"6": {"2": 1}}
    assert sealed["unmatched_quality_counts_by_cluster"] == {"22": {"3": 1}}
    assert sealed["counts"]["main_occurrences_with_multiple_physical_witnesses"] == 1
    unknown = original_rows.read_table(joined["unmatched"], compact_selection_keys.KEY_SCHEMA, 1024**2)
    assert unknown["id"].to_pylist() == [missing]


def test_compact_source_binding_keeps_own_clusters_and_alternate_uuids(tmp_path, monkeypatch):
    monkeypatch.setattr(original_rows, "provider_snapshot", lambda fs, key: {"size": fs.size(key)})
    carrier, (a, b), _ = _inputs(tmp_path, "native-int64")
    source = carrier["source"]
    basename = "part-00000-of-00001.parquet"
    normalized = carrier["normalized_main_output_dir"] + "/" + basename
    cluster_file = str(tmp_path / "clusters" / basename)
    compact_path = tmp_path / "compact.parquet"
    pq.write_table(
        pa.Table.from_arrays([[0, 1], [bytes.fromhex(a), bytes.fromhex(b)], [6, 22], [0, 2]], schema=LEDGER_SCHEMA),
        compact_path,
    )
    output = _artifact(compact_path, compact_path.read_bytes())
    quality = {"6": {"0": 1}, "22": {"2": 1}}
    marker = _artifact(
        tmp_path / "compact-marker.json",
        stable_json(
            {
                "schema": SHARD_SCHEMA,
                "manifest": {"marin_source": source, "normalized": normalized, "cluster": cluster_file},
                "output": output,
                "selected_quality_counts": quality,
            }
        ),
    )
    frozen = {"inventory_sha256": "A", "census_sha256": "B"}
    shard = {
        "index": 0,
        "source": source,
        "normalized_path": normalized,
        "cluster_path": cluster_file,
        "marker": marker["path"],
        "marker_sha256": marker["sha256"],
        "output": output,
        "selected_quality_counts": quality,
    }
    source_index_pin = _artifact(
        tmp_path / "source-index.json.gz",
        gzip.compress(stable_json({"schema": INDEX_SCHEMA, "source": source, **frozen, "shards": [shard]})),
    )
    summary = _artifact(
        tmp_path / "selection-summary.json",
        stable_json(
            {
                "schema": SUMMARY_SCHEMA,
                **frozen,
                "selected_occurrences": 2,
                "verified_shards": 1,
                "sources": {
                    source: {
                        "selected_occurrences": 2,
                        "quality_counts_by_cluster": quality,
                        "index": source_index_pin,
                    }
                },
            }
        ),
    )
    seal = _artifact(
        tmp_path / "seal.json",
        stable_json(
            {
                "schema": SEAL_SCHEMA,
                "complete": True,
                "selection_summary": summary,
                "selected_occurrences": 2,
                "verified_shards": 1,
            }
        ),
    )
    read_native = compact_selection_keys.read_normalized_provider_uuids
    reads = []

    def track_native(*args, **kwargs):
        reads.append(args[1])
        return read_native(*args, **kwargs)

    monkeypatch.setattr(compact_selection_keys, "read_normalized_provider_uuids", track_native)
    index_pin, index = compact_selection_keys.load_source_index(seal["path"], seal["sha256"], source)
    carrier_sha = sha256(stable_json(carrier))
    selection_pin = {"uri": seal["path"], "sha256": seal["sha256"]}
    evidence = {"source_index_sha256": index_pin["sha256"], "selection_seal_sha256": seal["sha256"]}
    key_binding = {"provider_plan_sha256": carrier_sha, "task_count": 1, **evidence}
    key_root = str(tmp_path / "key-root")
    receipt = compact_selection_keys.extract_task(carrier, index, index_pin, key_binding, key_root, 0, tmp_path)
    records = [row for ref in receipt["parts"].values() for row in pq.ParquetFile(ref["path"]).read().to_pylist()]
    assert reads == [normalized]
    assert sorted((row["cluster_id"], row["normalized_row"], row["is_main"]) for row in records) == [
        (6, 0, False),
        (6, 0, True),
        (22, 1, True),
    ]
    sidecar_binding = {"source": source, "task_count": 1, **evidence}
    sidecar_root = str(tmp_path / "sidecar-root")
    compact_sidecar_audit.audit_task(carrier, index, sidecar_binding, 0, sidecar_root)
    sidecar_proof = compact_sidecar_audit.seal_audit(index, sidecar_binding, 1, sidecar_root)
    sidecar_pin = {"uri": f"{sidecar_root}/_complete.json", "sha256": sha256(stable_json(sidecar_proof))}
    provider_binding = {
        "source": source,
        "provider_inventory_sha256": source_provider_projection.provider_identity(carrier),
        "scan_tasks": 1,
    }
    provider_root = str(tmp_path / "provider-root")
    source_provider_projection.project_task(carrier, provider_binding, 0, provider_root, tmp_path)
    provider_proof = source_provider_projection.seal_projection(carrier, provider_binding, provider_root)
    provider_pin = {"uri": f"{provider_root}/_complete.json", "sha256": sha256(stable_json(provider_proof))}
    plan_pin = compact_source_replay.prepare_join(
        carrier, carrier_sha, selection_pin, provider_pin, key_root, sidecar_pin, str(tmp_path / "replay-root")
    )
    plan = json.loads(Path(plan_pin["uri"]).read_bytes())
    witnesses = []
    for rank in range(source_provider_projection.PARTITIONS):
        joined = compact_source_replay.partition_locations(plan, plan_pin["sha256"], rank, tmp_path, verify=False)
        compact_source_replay.partition_locations(plan, plan_pin["sha256"], rank, tmp_path, verify=True)
        witnesses.extend(pq.ParquetFile(joined["locators"]["path"]).read().to_pylist())
    sealed = compact_source_replay.seal_source(plan, plan_pin["sha256"])
    assert sealed["matched_quality_counts_by_cluster"] == quality
    assert sealed["matched_occurrences"] == 2 and sealed["unmatched_occurrences"] == 0
    assert sorted((row["cluster_id"], row["file_row"], row["is_main"]) for row in witnesses) == [
        (6, 0, True),
        (6, 1, False),
        (22, 2, True),
    ]
    Path(output["path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact changed"):
        compact_selection_keys.read_ledger(shard)
