# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from experiments.datakit.scripts.hero_row_locations import (
    compact_selection_keys,
    compact_source_replay,
    hplt_compact_ingress,
    hplt_excluded_uuid_audit,
    original_rows,
)


def test_repeated_archived_uuid_does_not_multiply_affected_main_or_drop_alternate():
    archived = pa.Table.from_arrays([[b"a" * 16, b"a" * 16], [0, 3]], schema=hplt_excluded_uuid_audit.ARCHIVED_SCHEMA)
    bindings = pa.Table.from_pylist(
        [
            {
                "provider_uuid": b"a" * 16,
                "id": b"x" * 16,
                "ledger_index": 6,
                "normalized_row": 19,
                "quality_bucket": 3,
                "is_main": True,
                "cluster_id": 26,
            },
            {
                "provider_uuid": b"a" * 16,
                "id": b"x" * 16,
                "ledger_index": 7,
                "normalized_row": 28,
                "quality_bucket": 4,
                "is_main": False,
                "cluster_id": 18,
            },
            {
                "provider_uuid": b"b" * 16,
                "id": b"y" * 16,
                "ledger_index": 9,
                "normalized_row": 54,
                "quality_bucket": 1,
                "is_main": True,
                "cluster_id": 3,
            },
        ],
        schema=compact_selection_keys.KEY_SCHEMA,
    )
    affected = hplt_excluded_uuid_audit.selected_on_excluded_keys(bindings, archived)
    assert affected["normalized_row"].to_pylist() == [28, 19]
    assert hplt_excluded_uuid_audit.quality_counts(affected.filter(affected["is_main"])) == {"26": {"3": 1}}
    assert hplt_excluded_uuid_audit.quality_counts(affected.filter(pc.invert(affected["is_main"]))) == {"18": {"4": 1}}


def test_partial_hplt_never_credits_excluded_uuid_or_reuses_a_single_original_for_multiple_mains():
    safe, excluded, repeated = (bytes([i]) * 16 for i in range(3))
    archived = pa.Table.from_arrays([[excluded], [36]], schema=hplt_excluded_uuid_audit.ARCHIVED_SCHEMA)
    frozen = pa.Table.from_arrays(
        [
            [safe, excluded, excluded, repeated, repeated],
            [safe, excluded, excluded, repeated, repeated],
            [0] * 5,
            [30, 31, 30, 33, 34],
            [1, 2, 1, 4, 5],
            [True, True, False, True, True],
            [26] * 5,
        ],
        schema=compact_selection_keys.KEY_SCHEMA,
    )
    provider = pa.Table.from_arrays(
        [[safe, excluded, repeated], [0, 1, 0], [9, 12, 17]], schema=original_rows.PROVIDER_SCHEMA
    )

    retained, missing, evidence = compact_source_replay._unique_native_identity_bindings(
        frozen, provider, excluded_hplt=archived
    )

    assert retained["normalized_row"].to_pylist() == [30]
    assert missing["normalized_row"].to_pylist() == [31, 33, 34]
    assert evidence["deferred_bindings"]["is_main"].to_pylist() == [False, True, True, True]
    assert evidence["deferred_candidates"]["file_row"].to_pylist() == [12, 17]


def test_partial_parity_repair_rejects_absent_original_marker_before_scan():
    file_root = "s3://marin-us-east-02a/marin/user/test-hplt/binding=" + "a" * 64 + "/files"
    binding = {"schedule_sha256": "b" * 64}
    assignment = {"rank": 12, "indices": [21, 224]}
    archived = {21: {"archived_id_column_compressed_bytes": 12, "footer_body_bytes": 16}}
    retained = {"index": 21, "path": file_root + "/file=000021/_complete.json", "sha256": "d" * 64}
    plan = {
        "schema": hplt_compact_ingress.PARITY_REPAIR_SCHEMA,
        "original_binding": binding,
        "excluded_indices": [224],
        "maximum_new_original_body_bytes": 0,
        "task": {
            "rank": 12,
            "indices": [21],
            "maximum_historical_uuid_body_bytes": 24,
            "reused_original_markers": [retained],
        },
    }

    _, task, _ = hplt_compact_ingress.cached_repair(plan, "c" * 64, binding, file_root, assignment, archived, {224})
    assert task["reused_original_markers"] == [retained]
    plan["task"]["reused_original_markers"].clear()
    with pytest.raises(ValueError, match="retained original checkpoints"):
        hplt_compact_ingress.cached_repair(plan, "c" * 64, binding, file_root, assignment, archived, {224})


def test_union_reads_frozen_key_parts_once_and_preserves_both_archive_inputs(monkeypatch):
    store = {}
    monkeypatch.setattr(hplt_excluded_uuid_audit, "PARTITIONS", 1)
    monkeypatch.setattr(hplt_excluded_uuid_audit, "pinned_json", lambda uri, _digest, _cap: store[uri])
    monkeypatch.setattr(hplt_excluded_uuid_audit, "publish_marker", store.__setitem__)
    shared = [{"path": "frozen-keys", "size": 401}]
    refs = []
    for i in (224, 687):
        uri = f"archive-plan-{i}"
        store[uri] = {
            "schema": hplt_excluded_uuid_audit.PLAN_SCHEMA,
            "binding": {
                "source": "hplt_v3",
                "unverified_original_file_index": i,
                "frozen_keys_binding": "the same frozen projection",
                "cached_keys_readback_sha256": "frozen readback",
            },
            "expected_frozen_main_rows": 3,
            "expected_frozen_key_rows": 4,
            "historical_archive_rows": 2,
            "original_provider_body_bytes": 0,
            "parts": [{"uri": f"archive-input-{i}", "sha256": "part-pin", "cached_key_bytes": 401}],
        }
        store[f"archive-input-{i}"] = {
            "partition": 0,
            "frozen_keys": shared,
            "historical_uuid_rows": [{"path": f"archive-{i}", "size": 91}],
        }
        refs.append({"uri": uri, "sha256": f"pin-{i}"})

    proof = hplt_excluded_uuid_audit.prepare_union(refs, "private-output")
    plan = store[proof["uri"]]
    inputs = store[plan["parts"][0]["uri"]]
    assert proof["cached_key_bytes"] == 401
    assert inputs["frozen_keys"] == shared
    assert [ref["path"] for ref in inputs["historical_uuid_rows"]] == ["archive-224", "archive-687"]

    store["archive-input-687"]["frozen_keys"] = [{"path": "other-frozen-keys", "size": 401}]
    with pytest.raises(ValueError, match="changed frozen key parts"):
        hplt_excluded_uuid_audit.prepare_union(refs, "private-output")
