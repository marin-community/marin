# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the private worker receipts and resume path with local data."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.datakit.scripts.hero_row_locations.cc_code.audit import audit
from experiments.datakit.scripts.hero_row_locations.cc_code.index import build_index
from experiments.datakit.scripts.hero_row_locations.cc_code.io import load_config
from experiments.datakit.scripts.hero_row_locations.cc_code.projection import project
from experiments.datakit.store.normalized_provider_uuids import (
    NATIVE_UUID_BINDING_SCHEMA,
    append_provider_uuid_bindings,
    initialize_provider_uuid_index,
    native_uuid_binding_digest,
    summarize_provider_uuid_index,
)
from experiments.datakit.store.provider_reconstruction import (
    ProviderTransform,
    ReconstructionRecipe,
    provider_normalizer,
    reconstruction_code_digests,
)
from experiments.datakit.store.upstream_locators import SourceFile, SourceManifest, SourceRef

BYTE_CAP = 1 << 20


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(root: Path) -> dict:
    transform = ProviderTransform.DIRECT
    normalizer, adapter = reconstruction_code_digests(transform)
    recipe = ReconstructionRecipe(transform, "text", "id", 128, normalizer, adapter)
    replay = provider_normalizer(recipe)
    provider_files = []
    archived = []
    bindings = []
    binding = "1" * 64
    source_sha = "2" * 64
    selection_sha = "3" * 64
    for i, records in enumerate([["first selection"], ["first selection", "second selection"]]):
        provider = root / f"input-{i}.parquet"
        candidates = root / f"candidates-{i}.parquet"
        rows = [{"uuid": str(UUID(int=(i + 1) * 100 + j)), "text": text} for j, text in enumerate(records)]
        ids = [next(replay([row]))["id"] for row in rows]
        pq.write_table(pa.Table.from_pylist(rows), provider)
        pq.write_table(pa.table({"id": ids, "text": ["not read"] * len(ids)}), candidates)
        provider_files.append(SourceFile(str(provider), len(rows)))
        archived.append(
            {
                "binding": {"file_index": i, "source_sha256": source_sha, "index_sha256": selection_sha},
                "complete": True,
                "raw_rows": len(rows),
                "matching_provider_outputs": len(rows),
                "candidate_rows": len(rows),
                "candidates": str(candidates),
            }
        )
        for j, (row, identity) in enumerate(zip(rows, ids, strict=True)):
            bindings.append(
                {
                    "provider_uuid": UUID(row["uuid"]).bytes,
                    "id": bytes.fromhex(identity),
                    "normalized_row": j,
                    "normalized_branch": "dups" if (i, j) == (1, 0) else "main",
                }
            )
    table = pa.Table.from_pylist(bindings, schema=NATIVE_UUID_BINDING_SCHEMA)
    uuid_index = root / "uuid-index.sqlite"
    initialize_provider_uuid_index(str(uuid_index), binding)
    append_provider_uuid_bindings(
        str(uuid_index), binding, "shard", table, expected_digest=native_uuid_binding_digest(table), expected_main_rows=2
    )
    uuid_marker = root / "uuid-complete.json"
    uuid_marker.write_text(
        json.dumps(
            {
                "complete_uuid_index": True,
                "binding_sha256": binding,
                "index": str(uuid_index),
                "index_sha256": _sha(uuid_index),
                "summary": summarize_provider_uuid_index(str(uuid_index), binding),
            }
        )
    )
    source = SourceRef("fixture/cc-code", "default", "train", "a" * 40)
    manifest = SourceManifest(source, tuple(provider_files), "Fixture Parquet order")
    return {
        "binding_sha256": binding,
        "source_sha256": source_sha,
        "selected_index_sha256": selection_sha,
        "source_manifest_sha256": manifest.sha256,
        "source_manifest": asdict(manifest),
        "source_ref": asdict(source),
        "recipe": asdict(recipe),
        "file_markers": archived,
        "uuid_index_completion": str(uuid_marker),
        "output_root": str(root / "projection"),
        "selected_main_rows": 2,
        "selected_shards": 1,
        "provider_rows": 3,
        "provider_uuid_field": "uuid",
        "max_provider_sort_rows": 20,
        "work_seconds": 60,
        **{
            name: BYTE_CAP
            for name in (
                "max_index_bytes",
                "max_locator_file_bytes",
                "max_provider_file_bytes",
                "max_provider_bytes",
                "max_candidate_bytes",
                "max_candidate_file_bytes",
                "max_reference_text_bytes",
            )
        },
    }


def test_checkpoint_resume_and_independent_audit(tmp_path):
    configuration = tmp_path / "projection-config.json"
    configuration.write_text(json.dumps(_fixture(tmp_path)))
    with pytest.raises(ValueError, match="Configuration checksum changed"):
        load_config(str(configuration), "0" * 64)
    config = load_config(str(configuration), _sha(configuration))
    projected = project(config)
    markers = [Path(path) for path in projected["file_completions"]]
    assert projected["matching_provider_rows"] == 3
    projection_root = Path(config["output_root"])
    projection_marker = projection_root / "_complete.json"
    progress_marker = projection_root / "_progress.json"
    original_first_receipt = markers[0].read_bytes()
    assert json.loads(original_first_receipt)["original_text_verification"]["complete_file_text_check"]
    projection_marker.unlink()
    markers[1].unlink()
    projected = project(config)
    saved = [path.read_bytes() for path in markers]
    assert saved[0] == original_first_receipt
    assert projected["new_provider_uuid_bytes"] == json.loads(saved[1])["projected_column_bytes"]
    projection_seal = projection_marker.read_bytes()
    projection_progress = progress_marker.read_bytes()
    assert project(config) == projected
    assert projection_marker.read_bytes() == projection_seal
    assert progress_marker.read_bytes() == projection_progress
    assert saved == [path.read_bytes() for path in markers]
    projection_marker.write_text(json.dumps({**projected, "file_completions": projected["file_completions"][::-1]}))
    with pytest.raises(ValueError, match="Projection completion disagrees"):
        project(config)
    projection_marker.write_bytes(projection_seal)
    markers[1].unlink()
    with pytest.raises(ValueError, match="Completed projection is missing its file receipt"):
        project(config)
    assert not markers[1].exists()
    markers[1].write_bytes(saved[1])

    index_root = tmp_path / "index"
    index_config = {
        **config,
        "projection_root": str(projection_root),
        "output_root": str(index_root),
        "provider_files": 2,
        "expected_witnesses": 3,
        "plan_sha256": "4" * 64,
        "binding": {key: config[key] for key in ("source_manifest_sha256", "source_sha256", "selected_index_sha256")},
        "transaction_rows": 1,
        "max_locator_bytes": json.loads(saved[0])["matches_bytes"],
    }
    partial = build_index(index_config)
    assert partial["stop_reason"] == "locator_read_limit" and partial["completed_provider_files"] == 1
    assert not (index_root / "_complete.json").exists()
    index_config["max_locator_bytes"] = BYTE_CAP
    final = build_index(index_config)
    assert final["complete_source_locators"] and final["new_locator_bytes"] == json.loads(saved[1])["matches_bytes"]
    assert build_index(index_config)["already_complete"]

    index_marker = index_root / "_complete.json"
    audit_config = {
        "projection_completion": str(projection_marker),
        "projection_completion_sha256": _sha(projection_marker),
        "projection_catalog": str(projection_root / "sources.json"),
        "index_completion": str(index_marker),
        "index_completion_sha256": _sha(index_marker),
        "uuid_binding_sha256": config["binding_sha256"],
        "plan_sha256": index_config["plan_sha256"],
        "provider_files": 2,
        "expected_documents": 2,
        "expected_witnesses": 3,
        "max_index_bytes": BYTE_CAP,
        "max_locator_file_bytes": BYTE_CAP,
        "max_total_locator_bytes": BYTE_CAP,
    }
    result = audit(audit_config)
    assert result["every_source_coordinate_and_main_flag_independently_checked"]
    assert (result["distinct_documents"], result["physical_locations"], result["alternate_locations"]) == (2, 3, 1)
    payload = Path(json.loads(saved[1])["matches"])
    original = payload.read_bytes()
    payload.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="Existing projection checksum differs"):
        project(config)
    assert projection_marker.read_bytes() == projection_seal
    assert progress_marker.read_bytes() == projection_progress
    with pytest.raises(ValueError, match="Object checksum changed"):
        audit(audit_config)
