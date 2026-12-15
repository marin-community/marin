# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""D3: SQL aggregation and atomic publication into the live Atlas seal schema."""

from collections.abc import Sequence
from typing import Any

from rigging.filesystem.storage_path import StoragePath
from sqlalchemy import or_, select
from taskcompendium.identity import canonical_sha256

from experiments.post_training.atlas_v2.storage import ObjectStore
from experiments.post_training.difficulty_v2.db import IMPORTS, SEAL_CELLS, SEAL_LOADS, SEALS, DifficultyDb
from experiments.post_training.difficulty_v2.import_seal import imported_cells
from experiments.post_training.difficulty_v2.models import DEFAULT_PANEL_SAMPLE_SIZE, DEFAULT_PANEL_SEED, SolverConfig
from experiments.post_training.difficulty_v2.status import aggregate_cells, snapshot_connection


def seal(
    db: DifficultyDb,
    store: ObjectStore,
    *,
    solvers: Sequence[SolverConfig] = (),
    manifest_root: str,
    sample_size: int = DEFAULT_PANEL_SAMPLE_SIZE,
    seed: int = DEFAULT_PANEL_SEED,
    import_snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Publish an immutable manifest and bind its complete cells to an active or frozen scope.

    Readers see either the previous seal or all cells of the replacement. Snapshots remain immutable;
    subsequent trial progress produces a new snapshot for the same load. No task or trace objects are read.
    """
    with snapshot_connection(db) as conn:
        load_id = "frozen:" + import_snapshot_id if import_snapshot_id is not None else db.active_load(conn)
        previous_snapshot_id = conn.execute(
            select(SEAL_LOADS.c.snapshot_id).where(SEAL_LOADS.c.load_id == load_id)
        ).scalar_one_or_none()
        manifest: dict[str, Any]
        if import_snapshot_id is not None:
            if solvers:
                raise ValueError("Historical sealing takes its solver identities from the imported archive")
            receipt = conn.execute(select(IMPORTS).where(IMPORTS.c.snapshot_id == import_snapshot_id)).mappings().one()
            cells = imported_cells(conn, import_snapshot_id)
            if sum(cell.scored_attempts for cell in cells) != receipt["scored_count"]:
                raise ValueError("Historical SQL archive no longer matches its immutable import receipt")
            manifest = {
                "load_id": load_id,
                "imported_from": dict(receipt),
                "cells": [cell.to_json(import_snapshot_id) for cell in cells],
            }
            manifest["imported_from"]["created_at"] = receipt["created_at"].isoformat()
        else:
            sources = db.sources(conn, load_id)
            cells = aggregate_cells(conn, load_id=load_id, solvers=solvers, sample_size=sample_size, seed=seed)
            previous_solvers = set(
                conn.execute(
                    select(SEAL_CELLS.c.solver).where(SEAL_CELLS.c.snapshot_id == previous_snapshot_id)
                ).scalars()
            )
            if not previous_solvers <= {solver.solver_id for solver in solvers}:
                raise ValueError("Sealing requires the full solver set; refusing to unbind existing solver cells")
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
        result = conn.execute(
            binding.on_conflict_do_update(
                index_elements=[SEAL_LOADS.c.load_id],
                set_={"snapshot_id": snapshot_id},
                where=or_(
                    SEAL_LOADS.c.snapshot_id == previous_snapshot_id,
                    SEAL_LOADS.c.snapshot_id == snapshot_id,
                ),
            )
        )
        if result.rowcount != 1:
            raise ValueError("Seal binding changed during publication; rerun sealing")
    return {"snapshot_id": snapshot_id, "load_id": load_id, "manifest_uri": uri, "manifest_sha256": digest}
