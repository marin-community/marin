# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Frozen compact-file migration, rollback and SQL-only historical seal round trips."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from sqlalchemy import func, select

from experiments.post_training.atlas_v2.db import SEAL_LOADS, SEALS, TABLES
from experiments.post_training.atlas_v2.models import sha256_bytes
from experiments.post_training.difficulty_v2.cli import main
from experiments.post_training.difficulty_v2.db import FROZEN_OUTCOMES, IMPORTS, PANELS, TRIALS
from experiments.post_training.difficulty_v2.import_seal import IMPORT_BATCH_SIZE, import_seal, read_frozen_seal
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
            "queue_sha256": "d" * 64 if idx == 2 else None,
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


@pytest.mark.parametrize("scored", [4, IMPORT_BATCH_SIZE + 1])
def test_import_cli_is_idempotent_and_historical_seal_preserves_outcomes(db, store, tmp_path, capsys, scored):
    uri, digest = frozen_files(tmp_path / "frozen", scored=scored)
    argv = ["import-seal", "--dsn", str(db.engine.url), "--manifest-uri", uri, "--manifest-sha256", digest]
    main(argv)
    first = json.loads(capsys.readouterr().out)
    main(argv)
    second = json.loads(capsys.readouterr().out)
    assert first["inserted_outcomes"] == scored and second["inserted_outcomes"] == 0
    with db.engine.connect() as conn:
        rows = conn.execute(select(FROZEN_OUTCOMES)).mappings().all()
        assert len(rows) == scored
        assert {row["attempt_id"] for row in rows} == {f"attempt-{idx}" for idx in range(scored)}
        if scored == 4:
            assert {(row["source_id"], row["task_id"], row["reward"]) for row in rows} == {
                ("source/b", "task::0", 0.0),
                ("source/a", "task::1", 1.0),
                ("source/b", "task::2", 1.0),
                ("source/a", "task::3", 0.0),
            }
        assert conn.execute(select(func.count()).select_from(PANELS)).scalar_one() == 0
        assert conn.execute(select(func.count()).select_from(TRIALS)).scalar_one() == 0
        assert conn.execute(select(TABLES["current"].c.load_id)).scalar_one() == "load-1"
    frozen = read_frozen_seal(uri, expected_sha256=digest)
    result = seal(db, store, import_snapshot_id=frozen.manifest.snapshot_id, manifest_root="s3://regional/history")
    assert (
        seal(db, store, import_snapshot_id=frozen.manifest.snapshot_id, manifest_root="s3://regional/history") == result
    )
    saved = store.read_json_verified(result["manifest_uri"], result["manifest_sha256"])
    groups = saved["groups"]
    assert [(group["source_id"], group["queue_sha256"]) for group in groups] == [
        ("source/a", None),
        ("source/b", None),
        ("source/b", "d" * 64),
    ]
    assert sum(group["scored_attempts"] for group in groups) == scored
    assert groups[-1] == {
        "source_id": "source/b",
        "solver": "small",
        "solver_protocol_id": "atlas-difficulty-v3",
        "registry_revision": "r1",
        "queue_sha256": "d" * 64,
        "scored_tasks": 1,
        "scored_attempts": 1,
        "solved_attempts": 1,
        "mean_reward": 1.0,
        "observed_pass_rate": 1.0,
    }
    assert saved["imported_from"]["manifest_sha256"] == digest
    with db.engine.connect() as conn:
        assert conn.execute(select(SEAL_LOADS.c.load_id)).scalar_one_or_none() is None
        assert conn.execute(select(SEALS.c.snapshot_id)).scalar_one_or_none() is None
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
        assert conn.execute(select(func.count()).select_from(FROZEN_OUTCOMES)).scalar_one() == 0


def test_import_rolls_back_conflicting_task_versions(db, tmp_path):
    uri, digest = frozen_files(tmp_path / "frozen")
    frozen = read_frozen_seal(uri, expected_sha256=digest)
    duplicate = frozen.outcomes[0].model_copy(update={"attempt_id": "another-attempt", "task_sha256": "a" * 64})
    # Two outcomes for one source/task under one frozen registry cannot disagree about its version.
    conflicting = replace(frozen, outcomes=(duplicate, frozen.outcomes[0], *frozen.outcomes[2:]))
    with pytest.raises(ValueError, match="conflicting task hashes"):
        import_seal(db, conflicting)
    with db.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(IMPORTS)).scalar_one() == 0
        assert conn.execute(select(func.count()).select_from(FROZEN_OUTCOMES)).scalar_one() == 0
