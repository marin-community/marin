# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise a frozen selection joined to a previous cluster's original projection."""

import json
from argparse import Namespace
from pathlib import Path

import pytest

from experiments.datakit.scripts.hero_row_locations.nemotron_code import join, project
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import sha256, stable_json


def write_json(path: Path, data: dict | list) -> str:
    raw = stable_json(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return sha256(raw)


@pytest.mark.parametrize("changed_etag", [False, True])
def test_prepare_reuses_only_identical_physical_provider_files(tmp_path, monkeypatch, changed_etag):
    monkeypatch.setattr(join, "PRIVATE", str(tmp_path) + "/")
    source = "nemotron_sft/sft_code"
    layout = project.PROVIDER_LAYOUTS[source]
    provider = {
        "file_index": 0,
        "path": layout.path(0),
        "raw_rows": 1,
        "provider_snapshot": {"size": 128, "ETag": '"etag"'},
        "historical_marker_sha256": "a" * 64,
    }
    inventory_path = tmp_path / "inventory.json"
    inventory = {
        "source": source,
        "target_cluster": 22,
        "status": "historical_pins_verified",
        "provider_uuid_field": "id",
        "provider_total_rows": 1,
        "files": [provider],
    }
    inventory_sha = write_json(inventory_path, inventory)
    current_pin = provider
    if changed_etag:
        current_pin = provider | {"provider_snapshot": {"size": 128, "ETag": '"replacement"'}}
    physical_identity = project.provider_inventory_identity(inventory | {"target_cluster": 13, "files": [current_pin]})
    identity_path = tmp_path / "identity.json"
    quality = {"3": 1}
    config_sha, canary_receipt_sha, marker_sha = "b" * 64, "c" * 64, "d" * 64
    identity_root = tmp_path / "current-identities"
    identity_sha = write_json(
        identity_path,
        {
            "schema": join.IDENTITY_SCHEMA,
            "source": source,
            "target_cluster": 13,
            "uuid_field": "source_id",
            "provider_uuid_field": "id",
            "provider_inventory_identity": physical_identity,
            "output_root": str(identity_root),
            "tasks": 1,
            "partitions": 64,
            "ledgers": ["frozen-ledger"],
            "selected_occurrences": 1,
            "quality_counts": quality,
            "duplicate_rows": 0,
            "selection_seal": {"uri": "selection-seal", "sha256": "e" * 64},
            "canary_config_sha256": config_sha,
        },
    )
    canary_path = tmp_path / "current-canary.json"
    canary_sha = write_json(
        canary_path,
        {
            "schema": join.CANARY_SCHEMA,
            "source": source,
            "cluster": 13,
            "completed_one_file": True,
            "read_back_outputs": 3,
            "config_sha256": config_sha,
            "receipt_sha256": canary_receipt_sha,
            "selected_occurrences_with_primary_in_file": 1,
        },
    )
    binding = sha256(
        stable_json(
            {
                "plan_sha256": identity_sha,
                "canary_readback_sha256": canary_sha,
                "canary_receipt_sha256": canary_receipt_sha,
            }
        )
    )
    bound = identity_root / f"binding={binding}"
    frozen_ledger = {
        "index": 0,
        "selection_marker_sha256": marker_sha,
        "selected_occurrences": 1,
        "quality_counts": quality,
    }
    ledger_pin = bound / "pins.json"
    ledger_sha = write_json(ledger_pin, [frozen_ledger])
    duplicate_sha = write_json(
        bound / "duplicates/_complete.json",
        {
            "binding_sha256": binding,
            "duplicate_rows": 0,
            "ledgers": 1,
            "input_pins": {"uri": str(ledger_pin), "sha256": ledger_sha},
        },
    )
    identity_part = bound / "tasks/00000"
    provider_root = tmp_path / "prior-projection"
    provider_part = provider_root / "providers/file=000000"
    locations = {"partition": 5, "rows": 1, "size": 128, "sha256": "f" * 64}
    write_json(
        identity_part / "_complete.json",
        {
            "task_index": 0,
            "binding_sha256": binding,
            "duplicate_marker_sha256": duplicate_sha,
            "ledger_indices": [0],
            "selected_main_rows": 1,
            "alternate_rows": 0,
            "quality_counts": quality,
            "ledgers": [
                {
                    "ledger_index": 0,
                    "selected_main_rows": 1,
                    "alternate_rows": 0,
                    "selection_marker_sha256": marker_sha,
                    "quality_counts": quality,
                }
            ],
            "parts": [locations | {"uri": str(identity_part / "rows.parquet")}],
        },
    )
    write_json(
        provider_part / "_complete.json",
        project.marker_binding(
            provider | {"source": source, "target_cluster": 22, "provider_uuid_field": "id"}, inventory_sha, "9" * 64
        )
        | {"parts": [locations | {"uri": str(provider_part / "rows.parquet")}]},
    )
    out = tmp_path / "join-plan.json"
    args = Namespace(
        identity_plan=str(identity_path),
        identity_plan_sha256=identity_sha,
        inventory=str(inventory_path),
        inventory_sha256=inventory_sha,
        canary=str(canary_path),
        canary_sha256=canary_sha,
        duplicate_marker_sha256=duplicate_sha,
        provider_root=str(provider_root),
        output_root=str(tmp_path / "current-joins"),
        out=out,
    )
    if changed_etag:
        with pytest.raises(ValueError, match="does not match the frozen physical input inventory"):
            join.prepare(args)
        assert not out.exists()
        return
    join.prepare(args)
    result = json.loads(out.read_bytes())
    assert result["cluster"] == 13 and result["provider_projection_cluster"] == 22
    assert result["quality_counts"] == quality and result["selected_occurrences"] == 1
    assert result["parts"][5] == {
        "bindings": [locations | {"uri": str(identity_part / "rows.parquet")}],
        "provider": [locations | {"uri": str(provider_part / "rows.parquet")}],
    }
