# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Subprocess entrypoint for scratch-Postgres crash tests; never a live dispatcher."""

import argparse
import os
from pathlib import Path
from uuid import UUID

from sqlalchemy import create_engine

from finestore.atlas.commands import FinishStage, RegisterOutput, StartWork
from finestore.atlas.execution_reconciliation import ProviderReconciliation
from finestore.atlas.execution_service import ExecutionService
from finestore.atlas.submission import submit_once
from finestore.testing.atlas_execution import LocalPayloadVerifier, ScratchIntake
from finestore.testing.atlas_scheduler import FileScheduler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=(
            "start",
            "start-and-die",
            "register",
            "register-and-die",
            "finish",
            "finish-and-die",
            "submit",
            "accept-and-die",
            "reconcile",
        ),
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    engine = create_engine(os.environ["ATLAS_SCRATCH_DATABASE_URL"])
    scheduler = FileScheduler(args.root / "scheduler", exit_after_acceptance=args.mode == "accept-and-die")
    service = ExecutionService(
        engine,
        ProviderReconciliation(engine, scheduler, "service:execution"),
        LocalPayloadVerifier(args.root),
        ScratchIntake(engine),
        "service:execution",
    )
    try:
        if args.mode in ("submit", "accept-and-die"):
            submit_once(engine, scheduler, scheduler, UUID(args.input.read_text().strip()), actor="service:execution")
        elif args.mode == "reconcile":
            service.reconcile()
        elif args.mode.startswith("start"):
            service.start_work(StartWork.model_validate_json(args.input.read_text()))
        elif args.mode.startswith("register"):
            service.register_output(RegisterOutput.model_validate_json(args.input.read_text()))
        else:
            service.finish_stage(FinishStage.model_validate_json(args.input.read_text()))
        if args.mode.endswith("and-die"):
            os._exit(73)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
