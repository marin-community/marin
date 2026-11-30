# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline process boundary: real ledger, explicitly substituted scheduler only."""

import argparse
import os
from pathlib import Path

from finestore.atlas.execution_reconciliation import ProviderReconciliation
from finestore.atlas.execution_service import ExecutionService
from finestore.testing.atlas_execution import LocalPayloadVerifier
from finestore.testing.atlas_scheduler import FileScheduler
from sqlalchemy import create_engine

from experiments.post_training.task_curation.atlas_recovery.dispatch import DispatchMode, dispatch_caller
from experiments.post_training.task_curation.atlas_recovery.manifest import Case, GateManifest
from experiments.post_training.task_curation.atlas_recovery.subjects import ACTOR, GateIntake


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scheduler", type=Path, required=True)
    parser.add_argument("--case", type=Case, required=True)
    parser.add_argument("--mode", type=DispatchMode, required=True)
    args = parser.parse_args()
    manifest = GateManifest.model_validate_json(args.manifest.read_bytes())
    engine = create_engine(os.environ["SCRATCH_TEST_URL"], hide_parameters=True)
    scheduler = FileScheduler(args.scheduler)
    try:
        execution = ExecutionService(
            engine,
            ProviderReconciliation(engine, scheduler, ACTOR),
            LocalPayloadVerifier(args.scheduler),
            GateIntake(engine, manifest),
            ACTOR,
        )
        dispatch_caller(
            execution,
            scheduler,
            manifest,
            args.case,
            args.mode,
            manifest_uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/manifest",
        )
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
