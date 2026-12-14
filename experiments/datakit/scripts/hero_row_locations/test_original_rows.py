# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise complete locator sealing for native and canonical row lookup."""

import gzip
import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zstandard

from experiments.datakit.scripts.hero_row_locations import original_rows as workflow
from experiments.datakit.scripts.hero_row_locations import original_rows_sidecars
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import sha256, stable_json
from experiments.datakit.store.provider_reconstruction import (
    ProviderTransform,
    ReconstructionRecipe,
    provider_normalizer,
    reconstruction_code_digests,
)


def _inputs(root: Path, kind: str) -> tuple[dict, list[str], int]:
    source = "fixture"
    fields: dict = {}
    raw = root / "original.parquet"
    use_integers = kind == "native-int64"
    if use_integers:
        kind = "native-uuid"
    if kind == "native-uuid":
        fields.update(provider_field="uuid", normalized_field="retained")
        uuids = [-1, 3, 1, 2**63 - 1] if use_integers else [str(UUID(int=value)) for value in range(1, 5)]
        a, b = "ab" * 16, "cd" * 16
        pq.write_table(pa.table({"uuid": [uuids[0], uuids[2], uuids[1], uuids[3]]}), raw)
        native_alternates = 1
    else:
        digest, transform_digest = reconstruction_code_digests(ProviderTransform.SWE_ZERO)
        recipe = ReconstructionRecipe(ProviderTransform.SWE_ZERO, "text", "id", 128, digest, transform_digest)
        fields["recipe"] = asdict(recipe)
        replay = provider_normalizer(recipe)
        records = [[{"role": "user", "content": text}] for text in ("alpha", "beta", "unselected")]
        a, b = (next(replay([{"messages": messages}]))["id"] for messages in records[:2])
        pq.write_table(pa.table({"messages": [records[0], records[0], records[1], records[2]]}), raw)
        native_alternates = 0
    main = root / "main"
    dups = root / "dups"
    main.mkdir()
    dups.mkdir()
    normalized = main / "part-00000-of-00001.parquet"
    if kind == "native-uuid":
        pq.write_table(pa.table({"id": [a, b], "retained": uuids[:2]}), normalized)
        pq.write_table(pa.table({"id": [a], "retained": [uuids[2]]}), dups / normalized.name)
    ledger = root / "metadata.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [a, b],
                "marin_source": [source, source],
                "cluster_id": [13, 13],
                "quality_bucket": [0, 2],
                "normalized_shard": [str(normalized)] * 2,
                "normalized_row": [0, 1],
            }
        ),
        ledger,
    )
    selected = {"ledgers": [str(ledger)], "selected_occurrences": 2, "quality_counts": {"0": 1, "2": 1}}
    marker = {
        "manifest": {"marin_source": source, "normalized": str(normalized), "cluster": normalized.name},
        "target_cluster": 13,
        "output": str(ledger),
        "selected_occurrences": selected["selected_occurrences"],
        "quality_counts": selected["quality_counts"],
        "ordered_occurrences_sha256": sha256(stable_json([a, 0]) + stable_json([b, 1])),
    }
    (root / "_complete.json").write_bytes(stable_json(marker))
    summary = root / "selection-summary.json"
    summary.write_bytes(stable_json({"sources": {source: selected}}))
    summary_ref = {"uri": str(summary), "sha256": sha256(summary.read_bytes())}
    seal = root / "selection-seal.json"
    seal.write_bytes(
        stable_json(
            {"complete_frozen_selection": True, "cluster_id": 13, "objects": {"selection-summary.json": summary_ref}}
        )
    )
    plan = {
        "source": source,
        "target_cluster": 13,
        "kind": kind,
        "key_tasks": 1,
        "scan_tasks": 1,
        "normalized_main_output_dir": str(main),
        "normalized_duplicate_output_dir": str(dups),
        "provider_files": [
            {
                "index": 0,
                "uri": str(raw),
                "rows": 4,
                "pin": {"size": raw.stat().st_size},
                "max_bytes": 1024 * 1024,
            }
        ],
        "selection_summary": summary_ref,
        "selection_seal": {"uri": str(seal), "sha256": sha256(seal.read_bytes())},
        **fields,
        **selected,
    }
    return plan, [a, b], native_alternates


@pytest.mark.parametrize(
    ("kind", "native_filter"),
    [("native-uuid", None), ("native-uuid", "bloom"), ("native-int64", None), ("canonical-content", None)],
)
def test_original_location_seal_retains_original_duplicate_matches(tmp_path, monkeypatch, kind, native_filter):
    monkeypatch.setattr(workflow, "provider_snapshot", lambda fs, key: {"size": fs.size(key)})
    plan, ids, native_alternates = _inputs(tmp_path, kind)
    if native_filter is not None:
        plan["native_uuid_filter"] = native_filter
    digest = sha256(stable_json(plan))
    work = tmp_path / "work"
    work.mkdir()
    root = str(tmp_path / "checkpoints")
    workflow.selection_keys(plan, digest, root, 0, work)
    workflow.prepare_keys(plan, digest, root, work)
    workflow.scan_provider(plan, digest, root, 0, work)
    workflow.partition_provider(plan, digest, root, work)
    coordinates = {}
    for rank in range(workflow.PARTITIONS):
        proof = workflow.join_locations(plan, digest, root, rank, work, verify=False)
        workflow.join_locations(plan, digest, root, rank, work, verify=True)
        for row in pq.read_table(proof["locators"]["path"]).to_pylist():
            coordinates.setdefault(row["id"].hex(), []).append(row["file_row"])
    sealed = workflow.seal_source(plan, digest, root)
    assert {key: sorted(offsets) for key, offsets in coordinates.items()} == {ids[0]: [0, 1], ids[1]: [2]}
    assert sealed["provider_rows"] == 4
    assert sealed["selected_occurrences"] == 2
    assert sealed["quality_counts"] == {"0": 1, "2": 1}
    assert sealed["counts"]["alternate_physical_witnesses"] == native_alternates
    assert sealed["counts"]["main_occurrences_with_multiple_physical_witnesses"] == 1 - native_alternates


def test_empty_selection_ledger_retains_sidecar_audit(tmp_path):
    plan, _, _ = _inputs(tmp_path, "native-uuid")
    ledger = Path(plan["ledgers"][0])
    empty = pq.read_table(ledger).slice(0, 0)
    pq.write_table(empty, ledger)
    marker_path = tmp_path / "_complete.json"
    marker = json.loads(marker_path.read_bytes())
    marker.update(selected_occurrences=0, quality_counts={}, ordered_occurrences_sha256=sha256(b""))
    marker_path.write_bytes(stable_json(marker))

    bindings, report = workflow.ledger_bindings(plan, 0)
    placement = original_rows_sidecars.audit_ledger(plan, 0)

    assert not len(bindings)
    assert report["selected_occurrences"] == placement["selected_rows"] == 0
    assert report["ledger_sha256"] == placement["ledger_sha256"] == sha256(ledger.read_bytes())
    assert placement["duplicate_rows"] == 1


@pytest.mark.parametrize("compression", ["gzip", "zstd"])
def test_compressed_records_keep_original_record_offsets(tmp_path, monkeypatch, compression):
    monkeypatch.setattr(workflow, "provider_snapshot", lambda fs, key: {"size": fs.size(key)})
    digest, transform_digest = reconstruction_code_digests(ProviderTransform.DIRECT)
    recipe = ReconstructionRecipe(ProviderTransform.DIRECT, "text", "id", 128, digest, transform_digest)
    raw = b'{"id":"a","text":"alpha"}\n\n{"id":"b","text":""}\n{"id":"c","text":"gamma"}\n'
    suffix, data = ("json.gz", gzip.compress(raw)) if compression == "gzip" else ("jsonl.zst", zstandard.compress(raw))
    path = tmp_path / f"original.{suffix}"
    path.write_bytes(data)
    size = path.stat().st_size
    plan = {"kind": "canonical-content", "recipe": asdict(recipe)}
    spec = {
        "uri": str(path),
        "pin": {"size": size},
        "original_pin": {"sha256": sha256(data)},
        "max_bytes": size,
        "rows": None,
        "index": 4,
    }
    matches, bytes_read, raw_rows = workflow.provider_matches(plan, spec, None)
    assert [(row["file_index"], row["file_row"]) for row in matches.to_pylist()] == [(4, 0), (4, 2)]
    assert bytes_read == size
    assert raw_rows == 3


def test_materialized_parquet_requires_original_file_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "provider_snapshot", lambda fs, key: {"size": fs.size(key)})
    plan, ids, _ = _inputs(tmp_path, "canonical-content")
    spec = plan["provider_files"][0]
    raw = Path(spec["uri"]).read_bytes()
    spec.update(read_mode="verified-local-parquet", original_pin={"sha256": sha256(raw)})
    matches, bytes_read, rows = workflow.provider_matches(plan, spec, None)
    assert [(row["provider_uuid"].hex(), row["file_row"]) for row in matches.to_pylist()[:3]] == [
        (ids[0], 0),
        (ids[0], 1),
        (ids[1], 2),
    ]
    assert bytes_read == len(raw)
    assert rows == 4
    spec["original_pin"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="digest"):
        workflow.provider_matches(plan, spec, None)


def test_signed_hub_projection_preserves_row_order_and_accounts_for_wire_bytes(tmp_path, monkeypatch):
    plan, _, _ = _inputs(tmp_path, "native-uuid")
    plan["hub_provider"] = {"transport": "signed-cdn"}
    spec = plan["provider_files"][0]
    location = "https://cas-bridge.xethub.hf.co/file?signature=fixture"
    monkeypatch.setattr(workflow, "verified_cdn_location", lambda scope, file: location)

    @contextmanager
    def signed_ranges(scope, file, *, signed_location, request_interval):
        assert (scope, file) == (plan["hub_provider"], spec)
        assert signed_location == location and request_interval > 0
        yield {"provider_range_response_body_bytes": spec["pin"]["size"]}

    monkeypatch.setattr(workflow, "bound_provider_ranges", signed_ranges)
    table, wire_bytes, rows = workflow.provider_matches(plan, spec, lambda values: pa.array(range(len(values))))
    assert table["provider_uuid"].to_pylist() == [UUID(int=value).bytes for value in (1, 3, 2, 4)]
    assert table["file_row"].to_pylist() == [0, 1, 2, 3]
    assert rows == 4
    assert wire_bytes == spec["pin"]["size"]
