# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl"]
# ///
"""TP053: frozen response estimator on the existing optimum-neighborhood fold."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from experiments.domain_phase_mix.exploratory.two_phase_many import run_tpp40_response_profile_20261015 as prior

BASE = Path(__file__).resolve().parent
TEMPLATE = BASE / "run_tpp40_whole_response_fold3_noise_20261015.py"
TEMPLATE_SHA = "46e6846c7c392c8683ff9b80bab7ef80dd7233d9f87a18562f56aac9781fb552"
PARENT = BASE / "reference_outputs/tpp40_acquisition_retention_20261028"
OUTPUT = PARENT / "whole_response_fold4_noise"
DEADLINE = datetime(2026, 10, 28, 17, 59, 30, tzinfo=UTC)
SCOPE = "tp053_existing_outer4_three_paired_noises_unchanged_response_estimator"


def private_procedure() -> Any:
    """Load the exact archived estimator without changing its source or numerics."""
    if prior.digest(TEMPLATE) != TEMPLATE_SHA:
        raise ValueError("The frozen TP046 source changed")
    spec = importlib.util.spec_from_file_location("_tp053_private_response_procedure", TEMPLATE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load the frozen response procedure")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


procedure = private_procedure()
_source_paths = procedure.source_paths
_disk_guard = procedure.backend.require_disk_space
CONTRACT = dict(procedure.CONTRACT) | {
    "candidate_id": "TP40-053",
    "scope": SCOPE,
    "outer_fold": 4,
    "training_access": "sealed TP036 outer4/noise training-only arrays, exact frozen row order and receipts",
    "comparison": "TP046/TP052 existing outer3 as descriptive context; same law, grid, solver and paired noise",
    "hypothesis": "policy selection and calibration when existing fold4 removes both supplied optimum neighborhoods",
    "new_partition_or_threshold": False,
    "clean_or_all_fold_qualification": False,
    "deadline_utc": DEADLINE.isoformat(),
    "resource_stop": "existing four-GiB floor plus deadline before each fresh conditional solve; retain partial outputs",
    "source_continuity": "six exact frozen source versions restored after AST-identical formatting changes",
    "raw_optimization": "separately registered after all30 fitted heads and unchanged held metrics are durable",
}


def source_paths() -> set[Path]:
    return _source_paths() | {
        Path(__file__),
        BASE / "test_tpp40_whole_response_fold4_noise_20261028.py",
        PARENT / "source_recovery/restoration_receipt_v1.json",
    }


def require_resources(path: Path, now: datetime | None = None) -> None:
    """Stop before a fresh solve while preserving completed checkpoints."""
    current = datetime.now(UTC) if now is None else now
    if current >= DEADLINE:
        procedure.backend.save_json(
            path.parent / f"deadline_stop_{time.time_ns()}.json",
            {
                "deadline_utc": DEADLINE.isoformat(),
                "observed_utc": current.isoformat(),
                "next_profile": str(path),
                "scientific_failure": False,
                "action": "Keep all completed outputs; no new conditional solve started",
            },
        )
        raise RuntimeError("Authorized offline work window ended before this solve")
    _disk_guard(path)


procedure.OUTER = 4
procedure.OUTPUT = OUTPUT
procedure.SCOPE = SCOPE
procedure.CONTRACT = CONTRACT
procedure.source_paths = source_paths
procedure.backend.require_disk_space = require_resources


def fit_context(context: tuple[str, str]) -> None:
    """Run one unchanged estimator context with spawn-safe module initialization."""
    require_resources(OUTPUT / "resource_guard")
    procedure.fit_context(context)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "fit", "score"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "freeze":
        procedure.backend.save_json(OUTPUT / "execution_identity.json", procedure.identity())
    elif args.command == "fit":
        procedure.execution_identity()
        require_resources(OUTPUT / "resource_guard")
        if not 1 <= args.workers <= 4:
            raise ValueError("Use one to four local workers")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(fit_context, procedure.contexts()))
    else:
        require_resources(OUTPUT / "resource_guard")
        procedure.score_all()


if __name__ == "__main__":
    main()
