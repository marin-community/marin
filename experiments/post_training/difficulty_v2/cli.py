# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Database-first Difficulty CLI. Object reads run only on regional Iris workers."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from marin.inference.openai_chat import OpenAIChatClient
from shellbox.deployment import ShellboxConfig

from experiments.post_training.atlas_v2.adapters.s3_store import S3ObjectStore
from experiments.post_training.difficulty_v2.db import DifficultyDb
from experiments.post_training.difficulty_v2.models import SolverConfig
from experiments.post_training.difficulty_v2.run_trials import run_with_runtime
from experiments.post_training.difficulty_v2.sample_panel import read_tasks, sample_panel
from experiments.post_training.difficulty_v2.seal import seal
from experiments.post_training.difficulty_v2.status import status


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsn", required=True, help="Atlas SQLAlchemy DSN; PostgreSQL in production")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Create Difficulty tables without changing Atlas tables")
    sample = commands.add_parser("sample_panel")
    sample.add_argument("--iris-job-id", required=True)
    trial = commands.add_parser("run_trials")
    trial.add_argument("--panel-id", required=True)
    trial.add_argument("--iris-job-id", required=True)
    trial.add_argument("--base-url", required=True)
    trial.add_argument("--token-env", required=True)
    trial.add_argument("--timeout", type=float, required=True)
    trial.add_argument("--trace-root", required=True)
    trial.add_argument("--shellbox-config", type=Path, required=True)
    sealing = commands.add_parser("seal")
    sealing.add_argument("--manifest-root", required=True)
    reporting = commands.add_parser("status")
    reporting.add_argument("--since", default="24h")
    for command in (sample, sealing, reporting):
        command.add_argument("--sample-size", type=int, default=100)
        command.add_argument("--seed", type=int, default=0)
    for command in (trial, sealing, reporting):
        command.add_argument("--solvers", type=Path, required=True, help="JSON list of SolverConfig objects")
    args = parser.parse_args(argv)
    if args.command in {"sample_panel", "run_trials"} and sys.platform == "darwin":
        parser.error("Task parquet reads and trial execution require an in-region Iris worker")
    solvers = (
        [SolverConfig(**value) for value in json.loads(args.solvers.read_text())]
        if args.command in {"run_trials", "seal", "status"}
        else []
    )
    if len({solver.solver_id for solver in solvers}) != len(solvers):
        parser.error("Solver IDs must be unique")
    db = DifficultyDb.open(args.dsn)
    output: Any
    try:
        if args.command == "init":
            db.ensure_schema()
            output = {"initialized": True}
        elif args.command == "status":
            output = status(db, solvers=solvers, sample_size=args.sample_size, seed=args.seed, since=args.since)
        elif args.command == "seal":
            output = seal(
                db,
                S3ObjectStore.for_coreweave(),
                solvers=solvers,
                manifest_root=args.manifest_root,
                sample_size=args.sample_size,
                seed=args.seed,
            )
        elif args.command == "sample_panel":
            output = {
                "panels": [
                    panel.panel_id
                    for panel in sample_panel(
                        db, S3ObjectStore.for_coreweave(), sample_size=args.sample_size, seed=args.seed
                    )
                ]
            }
        else:
            if len(solvers) != 1:
                parser.error("run_trials executes exactly one solver cell")
            panel = db.panel(args.panel_id)
            with db.engine.connect() as conn:
                source = next(
                    (
                        source
                        for source in db.sources(conn, db.active_load(conn))
                        if (source.source_id, source.tasks_sha256) == (panel.source_id, panel.tasks_sha256)
                    ),
                    None,
                )
            if source is None:
                raise ValueError("Panel is not part of the active pinned population")
            store = S3ObjectStore.for_coreweave()
            output = {
                "written": run_with_runtime(
                    db,
                    store,
                    panel_id=panel.panel_id,
                    config=solvers[0],
                    tasks=read_tasks(store, source),
                    client=OpenAIChatClient(args.base_url, os.environ[args.token_env], args.timeout),
                    deployment=ShellboxConfig.model_validate_json(args.shellbox_config.read_text()),
                    trace_root=args.trace_root,
                    iris_job_id=args.iris_job_id,
                )
            }
    finally:
        db.close()
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
