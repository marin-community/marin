# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""D4: SQL-only coverage, recent scored-attempt deltas and gap counts."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any

from finestore.rl.difficulty import DifficultyGap
from sqlalchemy import and_, case, distinct, func, select
from sqlalchemy.engine import Connection

from experiments.post_training.atlas_v2.db import TABLES as ATLAS_TABLES
from experiments.post_training.difficulty_v2.db import PANELS, TRIALS, DifficultyDb
from experiments.post_training.difficulty_v2.models import Cell, GapCount, SolverConfig


@contextmanager
def snapshot_connection(db: DifficultyDb) -> Iterator[Connection]:
    """Read sources, counts and gaps from one database snapshot."""
    with db.engine.connect() as conn:
        if conn.dialect.name == "postgresql":
            conn = conn.execution_options(isolation_level="REPEATABLE READ")
        if conn.dialect.name == "sqlite":
            conn.exec_driver_sql("BEGIN")
        else:
            conn.begin()
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


def parse_since(value: str) -> timedelta:
    matched = re.fullmatch(r"([1-9][0-9]*)([mhd])", value)
    if matched is None:
        raise ValueError("--since requires a positive duration such as 24h, 30m, or 7d")
    return timedelta(seconds=int(matched[1]) * {"m": 60, "h": 3600, "d": 86400}[matched[2]])


def aggregate_cells(
    conn: Connection,
    *,
    load_id: str,
    solvers: Sequence[SolverConfig],
    sample_size: int,
    seed: int,
    since: datetime | None = None,
) -> list[Cell]:
    """Aggregate each pinned panel/solver in SQL, including cells with no trials or panel."""
    if sample_size < 1 or not solvers or len({solver.solver_id for solver in solvers}) != len(solvers):
        raise ValueError("Positive sample size and distinct solver configurations are required")
    sources = ATLAS_TABLES["load_sources"]
    population = sources.outerjoin(
        PANELS,
        and_(
            PANELS.c.origin_snapshot_id.is_(None),
            PANELS.c.source_id == sources.c.source_id,
            PANELS.c.tasks_sha256 == sources.c.final_tasks_sha256,
            PANELS.c.sample_size == sample_size,
            PANELS.c.seed == seed,
        ),
    )
    cells = []
    for solver in solvers:
        joined = population.outerjoin(
            TRIALS,
            and_(
                TRIALS.c.panel_id == PANELS.c.panel_id,
                TRIALS.c.solver_id == solver.solver_id,
                TRIALS.c.attempt_idx < solver.attempts,
            ),
        )
        eligible = (sources.c.load_id == load_id, sources.c.status == "Available")
        scored = TRIALS.c.status == "scored"
        grouped = (
            conn.execute(
                select(
                    sources.c.source_id,
                    sources.c.final_task_count,
                    func.count(distinct(case((scored, TRIALS.c.task_key)))).label("scored_tasks"),
                    func.count(case((scored, 1))).label("scored_attempts"),
                    func.count(case((and_(scored, TRIALS.c.reward == 1.0), 1))).label("solved_attempts"),
                    func.count(case((TRIALS.c.status == "invalid_task", 1))).label("invalid_attempts"),
                    func.count(case((TRIALS.c.solver_fingerprint != solver.fingerprint, 1))).label("config_mismatches"),
                    func.avg(case((scored, TRIALS.c.reward))).label("mean_reward"),
                    func.max(TRIALS.c.created_at).label("updated_at"),
                    (
                        func.count(case((and_(scored, TRIALS.c.created_at >= since), 1))).label("recent")
                        if since is not None
                        else func.count(case((scored, 1))).label("recent")
                    ),
                )
                .select_from(joined)
                .where(*eligible)
                .group_by(sources.c.source_id, sources.c.final_task_count)
            )
            .mappings()
            .all()
        )
        gap_rows = conn.execute(
            select(sources.c.source_id, TRIALS.c.gap_reason, func.count().label("n"))
            .select_from(joined)
            .where(*eligible, TRIALS.c.gap_reason.is_not(None))
            .group_by(sources.c.source_id, TRIALS.c.gap_reason)
        ).mappings()
        gaps: dict[str, list[GapCount]] = defaultdict(list)
        for row in gap_rows:
            gaps[row["source_id"]].append(GapCount(DifficultyGap[row["gap_reason"]], row["n"]))
        for row in grouped:
            if row["config_mismatches"]:
                raise ValueError(f"Solver configuration differs from stored receipts: {solver.solver_id}")
            selected = min(sample_size, row["final_task_count"])
            missing = selected * solver.attempts - row["scored_attempts"]
            recorded_gaps = gaps[row["source_id"]]
            unattempted = missing - sum(gap.count for gap in recorded_gaps)
            if unattempted:
                recorded_gaps.append(GapCount(DifficultyGap.AWAITING_SCORED_COVERAGE, unattempted))
            updated = row["updated_at"]
            updated_iso = updated if isinstance(updated, str) else updated.isoformat() if updated else None
            cells.append(
                Cell(
                    solver.protocol_id,
                    row["source_id"],
                    solver.solver_id,
                    selected,
                    row["scored_tasks"],
                    row["scored_attempts"],
                    row["solved_attempts"],
                    row["invalid_attempts"],
                    missing,
                    row["mean_reward"],
                    tuple(sorted(recorded_gaps, key=lambda gap: gap.reason.name)),
                    updated_iso,
                    row["recent"],
                )
            )
    return sorted(cells, key=lambda cell: (cell.source_id, cell.solver))


def status(
    db: DifficultyDb, *, solvers: Sequence[SolverConfig], sample_size: int = 100, seed: int = 0, since: str = "24h"
) -> dict[str, Any]:
    """Return active-load cell states and counts scored during the requested window."""
    cutoff = db.now() - parse_since(since)
    with snapshot_connection(db) as conn:
        load_id = db.active_load(conn)
        db.sources(conn, load_id)
        cells = aggregate_cells(conn, load_id=load_id, solvers=solvers, sample_size=sample_size, seed=seed, since=cutoff)
    summaries: dict[str, Any] = {}
    for solver in solvers:
        selected = [cell for cell in cells if cell.solver == solver.solver_id]
        gaps: Counter[str] = Counter()
        for cell in selected:
            gaps.update({gap.reason.name: gap.count for gap in cell.gaps})
        summaries[solver.solver_id] = {
            "states": dict(Counter(cell.to_json(load_id)["state"] for cell in selected)),
            "scored_attempts": sum(cell.scored_attempts for cell in selected),
            "scored_attempts_since": sum(cell.recent_scored_attempts for cell in selected),
            "top_gaps": [{"reason": gap, "count": count} for gap, count in gaps.most_common()],
        }
    return {"load_id": load_id, "since": since, "solvers": summaries, "cells": [cell.to_json(load_id) for cell in cells]}
