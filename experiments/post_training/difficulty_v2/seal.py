# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""D3: SQL aggregation and atomic publication into the live Atlas seal schema."""

from collections.abc import Sequence
from typing import Any

from rigging.filesystem.storage_path import StoragePath
from sqlalchemy import select
from taskcompendium.identity import canonical_sha256

from experiments.post_training.atlas_v2.storage import ObjectStore
from experiments.post_training.difficulty_v2.db import SEAL_CELLS, SEAL_LOADS, SEALS, DifficultyDb
from experiments.post_training.difficulty_v2.models import SolverConfig
from experiments.post_training.difficulty_v2.status import aggregate_cells, snapshot_connection


def seal(
    db: DifficultyDb,
    store: ObjectStore,
    *,
    solvers: Sequence[SolverConfig],
    manifest_root: str,
    sample_size: int = 100,
    seed: int = 0,
) -> dict[str, Any]:
    """Publish an immutable manifest and atomically bind its complete cells to the active load.

    Readers see either the previous seal or all cells of the replacement. Snapshots remain immutable;
    subsequent trial progress produces a new snapshot for the same load. No task or trace objects are read.
    """
    with snapshot_connection(db) as conn:
        load_id = db.active_load(conn)
        sources = db.sources(conn, load_id)
        cells = aggregate_cells(conn, load_id=load_id, solvers=solvers, sample_size=sample_size, seed=seed)
        manifest = {
            "load_id": load_id,
            "sample_size": sample_size,
            "seed": seed,
            "sources": [{"source_id": source.source_id, "tasks_sha256": source.tasks_sha256} for source in sources],
            "solvers": {solver.solver_id: solver.fingerprint for solver in solvers},
            "cells": [cell.to_json(load_id) for cell in cells],
        }
        snapshot_id = canonical_sha256(manifest)
        uri, digest = store.write_json_immutable(
            str(StoragePath.parse(manifest_root) / snapshot_id / "manifest.json"), manifest
        )
        conn.execute(
            db.conflict_insert(conn, SEALS)
            .values(snapshot_id=snapshot_id, manifest_uri=uri, manifest_sha256=digest, created_at=db.now())
            .on_conflict_do_nothing()
        )
        existing = conn.execute(select(SEALS).where(SEALS.c.snapshot_id == snapshot_id)).mappings().one()
        if (existing["manifest_uri"], existing["manifest_sha256"]) != (uri, digest):
            raise ValueError("Immutable seal manifest conflict")
        if manifest["cells"]:
            conn.execute(
                db.conflict_insert(conn, SEAL_CELLS).on_conflict_do_nothing(),
                [
                    {"snapshot_id": snapshot_id, "source_id": cell["source_id"], "solver": cell["solver"], "cell": cell}
                    for cell in manifest["cells"]
                ],
            )
        binding = db.conflict_insert(conn, SEAL_LOADS).values(load_id=load_id, snapshot_id=snapshot_id)
        conn.execute(
            binding.on_conflict_do_update(index_elements=[SEAL_LOADS.c.load_id], set_={"snapshot_id": snapshot_id})
        )
    return {"snapshot_id": snapshot_id, "load_id": load_id, "manifest_uri": uri, "manifest_sha256": digest}
