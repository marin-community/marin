# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check that a shared original scan preserves separate cluster receipts."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.datakit.scripts.hero_row_locations import multi_cluster_provider, original_rows
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import GIB, sha256, stable_json
from experiments.datakit.scripts.hero_row_locations.test_original_rows import _inputs


def _child_plan(plan: dict, directory: Path, target: int, selected: pa.Table) -> multi_cluster_provider.ClusterPlan:
    directory.mkdir()
    ledger = directory / "metadata.parquet"
    selected = selected.set_column(selected.schema.get_field_index("cluster_id"), "cluster_id", pa.array([target]))
    pq.write_table(selected, ledger)
    marker = json.loads((Path(plan["ledgers"][0]).parent / "_complete.json").read_bytes())
    occurrence = selected.select(["id", "normalized_row"]).to_pylist()[0]
    quality = {str(selected["quality_bucket"][0].as_py()): 1}
    marker.update(
        target_cluster=target,
        selected_occurrences=1,
        quality_counts=quality,
        output=str(ledger),
        ordered_occurrences_sha256=sha256(stable_json([occurrence["id"], occurrence["normalized_row"]])),
    )
    (directory / "_complete.json").write_bytes(stable_json(marker))
    source_selection = {"ledgers": [str(ledger)], "selected_occurrences": 1, "quality_counts": quality}
    summary = directory / "selection-summary.json"
    summary.write_bytes(stable_json({"sources": {plan["source"]: source_selection}}))
    summary_ref = {"uri": str(summary), "sha256": sha256(summary.read_bytes())}
    seal = directory / "selection-seal.json"
    seal.write_bytes(
        stable_json(
            {"complete_frozen_selection": True, "cluster_id": target, "objects": {"selection-summary.json": summary_ref}}
        )
    )
    child = {
        **plan,
        **source_selection,
        "target_cluster": target,
        "output_root": str(directory / "replay"),
        "selection_summary": summary_ref,
        "selection_seal": {"uri": str(seal), "sha256": sha256(seal.read_bytes())},
    }
    if target == 22 and plan["kind"] == "native-uuid":
        child["native_uuid_filter"] = "bloom"
    return multi_cluster_provider.ClusterPlan(child, sha256(stable_json(child)))


@pytest.mark.parametrize("kind", ["native-uuid", "canonical-content"])
def test_shared_provider_scan_retains_each_clusters_original_witnesses(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(original_rows, "provider_snapshot", lambda fs, key: {"size": fs.size(key)})
    plan, ids, native_alternates = _inputs(tmp_path, kind)
    selected = pq.read_table(plan["ledgers"][0])
    plans = tuple(
        _child_plan(plan, tmp_path / str(target), target, selected.slice(index, 1))
        for index, target in enumerate((6, 22))
    )
    work = tmp_path / "work"
    work.mkdir()
    for entry in plans:
        original_rows.selection_keys(entry.plan, entry.digest, entry.root, 0, work)
        original_rows.prepare_keys(entry.plan, entry.digest, entry.root, work)

    original_matches = original_rows.provider_matches
    reads = []

    def count_matches(plan, spec, candidate_offsets):
        reads.append(spec["uri"])
        return original_matches(plan, spec, candidate_offsets)

    monkeypatch.setattr(original_rows, "provider_matches", count_matches)
    batch_digest = "0" * 64
    batch_root = str(tmp_path / "batch")
    multi_cluster_provider.scan_batch(plans, batch_root, batch_digest, 1, 0, work, GIB)
    multi_cluster_provider.scan_batch(plans, batch_root, batch_digest, 1, 0, work, GIB)
    assert reads == [plan["provider_files"][0]["uri"]]

    for entry, canonical, expected_offsets in zip(plans, ids, ([0, 1], [2]), strict=True):
        file_marker = original_rows.control(entry.root + "/provider-file=000000", entry.digest)
        assert file_marker["shared_scan_plan_sha256"] == batch_digest
        original_rows.partition_provider(entry.plan, entry.digest, entry.root, work)
        actual = []
        for rank in range(original_rows.PARTITIONS):
            proof = original_rows.join_locations(entry.plan, entry.digest, entry.root, rank, work, verify=False)
            original_rows.join_locations(entry.plan, entry.digest, entry.root, rank, work, verify=True)
            actual.extend(pq.read_table(proof["locators"]["path"]).to_pylist())
        assert {row["id"].hex() for row in actual} == {canonical}
        assert sorted(row["file_row"] for row in actual) == expected_offsets
        sealed = original_rows.seal_source(entry.plan, entry.digest, entry.root)
        assert sealed["selected_occurrences"] == 1
        assert sealed["cluster"] == entry.plan["target_cluster"]
        expected_alternates = native_alternates if entry.plan["target_cluster"] == 6 else 0
        assert sealed["counts"]["alternate_physical_witnesses"] == expected_alternates


def test_shared_provider_scan_rejects_two_physical_inventories(tmp_path):
    plan, _, _ = _inputs(tmp_path, "native-uuid")
    files = [{**plan["provider_files"][0], "pin": {"size": 1}}]
    first = multi_cluster_provider.ClusterPlan({**plan, "output_root": str(tmp_path / "first")}, "1" * 64)
    second = multi_cluster_provider.ClusterPlan(
        {**plan, "provider_files": files, "target_cluster": 22, "output_root": str(tmp_path / "second")}, "2" * 64
    )
    with pytest.raises(ValueError, match="differ in provider projection"):
        multi_cluster_provider.validate_batch((first, second), 1)
