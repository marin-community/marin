# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Frozen compact-file migration, rollback and SQL-only historical seal round trips."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from sqlalchemy import func, select

from experiments.post_training.atlas_v2.db import TABLES
from experiments.post_training.atlas_v2.models import sha256_bytes
from experiments.post_training.difficulty_v2.cli import main
from experiments.post_training.difficulty_v2.db import IMPORTS, PANELS, SEAL_LOADS, TRIALS
from experiments.post_training.difficulty_v2.import_seal import import_seal, read_frozen_seal
from experiments.post_training.difficulty_v2.seal import seal


def frozen_files(root: Path, scored: int = 4) -> tuple[str, str]:
    root.mkdir()
    rows = [
        {
            "outcome": "scored",
            "attempt_id": f"attempt-{idx}",
            "source_id": "source/a" if idx % 2 else "source/b",
            "task_id": f"task::{idx % 10}",
            "task_sha256": sha256_bytes(str(idx % 10).encode()),
            "solver": "small",
            "solver_protocol_id": "atlas-difficulty-v3",
            "registry_revision": "r1",
            "queue_sha256": None,
            "reward": 1.0 if idx % 3 else 0.0,
            "recorded_at": "2026-12-01T00:00:00Z",
        }
        for idx in range(scored)
    ]
    rows.append({"outcome": "unscored", "reason": "an old free-text reason that must not enter the new taxonomy"})
    payload = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    (root / "attempts.jsonl").write_bytes(payload)
    manifest = {
        "schema_version": 1,
        "snapshot_id": "e" * 64,
        "sealed_at": "2026-12-05T00:00:00Z",
        "files": {"attempts.jsonl": {"bytes": len(payload), "sha256": sha256_bytes(payload)}},
        "summary": {"outcomes": {"scored": scored}},
        "ledger": "gs://never-read/645k-partitions",
        "partition_inventory_sha256": "not-read",
    }
    raw = json.dumps(manifest).encode()
    path = root / "manifest.json"
    path.write_bytes(raw)
    return str(path), sha256_bytes(raw)


def test_import_cli_is_idempotent_and_historical_seal_preserves_outcomes(db, store, tmp_path, capsys):
    uri, digest = frozen_files(tmp_path / "frozen")
    argv = ["import-seal", "--dsn", str(db.engine.url), "--manifest-uri", uri, "--manifest-sha256", digest]
    main(argv)
    first = json.loads(capsys.readouterr().out)
    main(argv)
    second = json.loads(capsys.readouterr().out)
    assert first["inserted_outcomes"] == 4 and second["inserted_outcomes"] == 0
    with db.engine.connect() as conn:
        rows = conn.execute(select(TRIALS)).mappings().all()
        assert len(rows) == 4
        assert {row["origin_attempt_id"] for row in rows} == {f"attempt-{idx}" for idx in range(4)}
        assert {row["task_key"] for row in rows} == {
            "source/b::task::0",
            "source/a::task::1",
            "source/b::task::2",
            "source/a::task::3",
        }
        assert all(row["gap_reason"] is None for row in rows)
        assert conn.execute(select(TABLES["current"].c.load_id)).scalar_one() == "load-1"
    frozen = read_frozen_seal(uri, expected_sha256=digest)
    result = seal(db, store, import_snapshot_id=frozen.manifest.snapshot_id, manifest_root="s3://regional/history")
    assert (
        seal(db, store, import_snapshot_id=frozen.manifest.snapshot_id, manifest_root="s3://regional/history") == result
    )
    saved = store.read_json_verified(result["manifest_uri"], result["manifest_sha256"])
    assert [cell["source_id"] for cell in saved["cells"]] == ["source/a", "source/b"]
    assert sum(cell["scored_attempts"] for cell in saved["cells"]) == 4
    assert all(
        cell["measurement_status"] == "not_measured" and cell["origin"] == "frozen_archive" for cell in saved["cells"]
    )
    assert saved["imported_from"]["manifest_sha256"] == digest
    with db.engine.connect() as conn:
        assert conn.execute(select(SEAL_LOADS.c.load_id)).scalar_one().startswith("frozen:")
    with pytest.raises(ValueError, match="conflicts"):
        import_seal(db, replace(frozen, manifest_sha256="f" * 64))


def test_import_rejects_changed_file_without_writing_rows(db, tmp_path):
    uri, digest = frozen_files(tmp_path / "frozen")
    attempts = Path(uri).with_name("attempts.jsonl")
    attempts.write_bytes(attempts.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="verification"):
        read_frozen_seal(uri, expected_sha256=digest)
    with db.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(IMPORTS)).scalar_one() == 0
        assert conn.execute(select(func.count()).select_from(TRIALS)).scalar_one() == 0


def test_import_rolls_back_conflicting_task_versions(db, tmp_path):
    uri, digest = frozen_files(tmp_path / "frozen")
    frozen = read_frozen_seal(uri, expected_sha256=digest)
    duplicate = frozen.outcomes[0].model_copy(update={"attempt_id": "another-attempt", "task_sha256": "a" * 64})
    changed = replace(frozen, outcomes=(duplicate, *frozen.outcomes[1:]))
    # Two outcomes for one source/task under one frozen registry cannot disagree about its version.
    conflicting = replace(changed, outcomes=(duplicate, frozen.outcomes[0], *frozen.outcomes[2:]))
    with pytest.raises(ValueError, match="conflicting task hashes"):
        import_seal(db, conflicting)
    with db.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(IMPORTS)).scalar_one() == 0
        assert conn.execute(select(func.count()).select_from(PANELS)).scalar_one() == 0


def test_import_preserves_all_67388_outcomes_in_batches(db, store, tmp_path):
    uri, digest = frozen_files(tmp_path / "frozen", scored=67388)
    frozen = read_frozen_seal(uri, expected_sha256=digest)
    assert import_seal(db, frozen)["scored_outcomes"] == 67388
    assert import_seal(db, frozen)["inserted_outcomes"] == 0
    result = seal(db, store, import_snapshot_id=frozen.manifest.snapshot_id, manifest_root="s3://regional/history")
    saved = store.read_json_verified(result["manifest_uri"], result["manifest_sha256"])
    assert sum(cell["scored_attempts"] for cell in saved["cells"]) == 67388


def test_frozen_panels_refuse_new_solver_trials(db, solver, tmp_path):
    uri, digest = frozen_files(tmp_path / "frozen")
    import_seal(db, read_frozen_seal(uri, expected_sha256=digest))
    with db.engine.connect() as conn:
        panel_id = conn.execute(select(PANELS.c.panel_id)).scalars().first()
    with pytest.raises(ValueError, match="immutable"):
        with db.cell_lease(panel_id, replace(solver, solver_id="new-solver"), "worker", "iris-job", 60):
            pass
    with db.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(TRIALS)).scalar_one() == 4
