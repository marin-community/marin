# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Database-first Difficulty commands for regional Iris workers and SQL-only reporting."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import openai
from iris.cluster.client.job_info import JobInfo, get_job_info
from shellbox.deployment import ShellboxConfig
from taskcompendium.task_key import format_task_key
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.atlas_v2.adapters.s3_store import S3ObjectStore
from experiments.post_training.difficulty_v2.db import DifficultyDb
from experiments.post_training.difficulty_v2.import_seal import import_seal, read_frozen_seal
from experiments.post_training.difficulty_v2.models import (
    DEFAULT_PANEL_SAMPLE_SIZE,
    DEFAULT_PANEL_SEED,
    CellSelection,
    SolverConfig,
)
from experiments.post_training.difficulty_v2.run_trials import run_with_runtime
from experiments.post_training.difficulty_v2.sample_panel import read_tasks, sample_panel
from experiments.post_training.difficulty_v2.seal import seal
from experiments.post_training.difficulty_v2.status import DEFAULT_STATUS_WINDOW, status


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsn", help="Atlas SQLAlchemy DSN; PostgreSQL in production")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Create Difficulty tables without changing Atlas tables")
    sample = commands.add_parser("sample_panel")
    sample.add_argument("--region", required=True, help="Region containing the task bucket")
    sample.add_argument(
        "--source-id",
        action="append",
        dest="source_ids",
        help="Restrict panel sampling to one or more Available source IDs",
    )
    sample.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip Available sources whose pinned tasks parquet is not yet materialized in object storage",
    )
    trial = commands.add_parser("run_trials")
    trial.add_argument("--panel-id", required=True)
    trial.add_argument("--region", required=True, help="Region containing the task and trace buckets")
    trial.add_argument("--base-url", required=True)
    trial.add_argument("--token-env", required=True)
    trial.add_argument("--judge-token-env")
    trial.add_argument("--timeout", type=float, required=True)
    trial.add_argument("--trace-root", required=True)
    trial.add_argument("--concurrency", type=int, default=1, help="Maximum concurrent trial attempts per cell")
    shellbox = trial.add_mutually_exclusive_group(required=True)
    shellbox.add_argument("--shellbox-config", type=Path, help="JSON ShellboxConfig file")
    shellbox.add_argument(
        "--shellbox-backend",
        action="append",
        dest="shellbox_backends",
        help="Repeatable Shellbox backend name in dispatch order (e.g. shellsim, daytona, docker, local)",
    )
    sealing = commands.add_parser("seal")
    sealing.add_argument("--manifest-root", required=True)
    sealing.add_argument("--import-snapshot-id")
    importing = commands.add_parser("import-seal")
    importing.add_argument("--manifest-uri", required=True)
    importing.add_argument("--manifest-sha256")
    reporting = commands.add_parser("status")
    reporting.add_argument("--since", default=DEFAULT_STATUS_WINDOW)
    for command in (sample, sealing, reporting):
        command.add_argument("--sample-size", type=int, default=DEFAULT_PANEL_SAMPLE_SIZE)
        command.add_argument("--seed", type=int, default=DEFAULT_PANEL_SEED)
    for command in (trial, reporting):
        command.add_argument("--solvers", type=Path, required=True, help="JSON list of SolverConfig objects")
    sealing.add_argument("--solvers", type=Path, help="Full solver list for an active-load seal")
    for command in commands.choices.values():
        command.add_argument("--dsn", default=argparse.SUPPRESS)
    return parser


def regional_worker(region: str) -> JobInfo:
    """Require a Linux Iris worker in the operator-declared bucket region."""
    info = get_job_info()
    if info is None:
        raise ValueError("Task reads require canonical Iris job metadata")
    if sys.platform != "linux" or info.worker_region != region:
        raise ValueError("Task reads require a Linux Iris worker in the declared bucket region")
    return info


def trial_command(db: DifficultyDb, args: argparse.Namespace, config: SolverConfig, job_id: str) -> dict[str, int]:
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
    judge = None
    if config.runtime.judge_base_url is not None:
        if args.judge_token_env is None:
            raise ValueError("A configured judge route requires --judge-token-env")
        judge = JudgeConnection(
            config.runtime.judge_base_url,
            os.environ[args.judge_token_env],
            default_model=config.runtime.judge_model or "",
        )
    deployment = (
        ShellboxConfig.model_validate_json(args.shellbox_config.read_text())
        if args.shellbox_config is not None
        else ShellboxConfig.model_validate({"order": args.shellbox_backends})
    )
    written = run_with_runtime(
        db,
        store,
        panel_id=panel.panel_id,
        config=config,
        tasks=read_tasks(
            store,
            source,
            only_task_keys={format_task_key(ref.source_id, ref.task_id) for ref in panel.task_keys},
        ),
        client=openai.AsyncOpenAI(
            base_url=args.base_url,
            api_key=os.environ[args.token_env],
            timeout=args.timeout,
            default_headers={"x-priority": "bulk"},
            max_retries=0,
        ),
        deployment=deployment,
        trace_root=args.trace_root,
        iris_job_id=job_id,
        judge_connection=judge,
        concurrency=args.concurrency,
    )
    return {"written": written}


def dispatch(db: DifficultyDb, args: argparse.Namespace, solvers: list[SolverConfig]) -> dict[str, Any]:
    if args.command == "init":
        db.ensure_schema()
        return {"initialized": True}
    if args.command == "import-seal":
        frozen = read_frozen_seal(args.manifest_uri, expected_sha256=args.manifest_sha256)
        db.ensure_schema()
        return import_seal(db, frozen)
    if args.command in {"status", "seal"}:
        selection = CellSelection(tuple(solvers), sample_size=args.sample_size, seed=args.seed)
        if args.command == "status":
            return status(db, selection=selection, since=args.since)
        return seal(
            db,
            S3ObjectStore.for_coreweave(),
            selection=selection,
            manifest_root=args.manifest_root,
            import_snapshot_id=args.import_snapshot_id,
        )
    worker = regional_worker(args.region)
    if args.command == "sample_panel":
        skipped: list[str] = []
        panels = sample_panel(
            db,
            S3ObjectStore.for_coreweave(),
            sample_size=args.sample_size,
            seed=args.seed,
            source_ids=args.source_ids,
            on_missing=(lambda source: skipped.append(source.source_id)) if args.skip_missing else None,
        )
        result: dict[str, Any] = {
            "iris_job_id": str(worker.job_id),
            "region": worker.worker_region,
            "panels": [panel.panel_id for panel in panels],
        }
        if skipped:
            result["skipped_missing"] = skipped
        return result
    if len(solvers) != 1:
        raise ValueError("run_trials executes exactly one solver cell")
    return trial_command(db, args, solvers[0], str(worker.job_id))


def main(argv: list[str] | None = None) -> None:
    parser = argument_parser()
    args = parser.parse_args(argv)
    if args.dsn is None:
        parser.error("--dsn is required")
    solvers = (
        [SolverConfig.from_json(value) for value in json.loads(args.solvers.read_text())]
        if args.command in {"run_trials", "seal", "status"} and args.solvers is not None
        else []
    )
    if len({solver.solver_id for solver in solvers}) != len(solvers):
        parser.error("Solver IDs must be unique")
    db = DifficultyDb.open(args.dsn)
    try:
        output = dispatch(db, args, solvers)
    finally:
        db.close()
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
