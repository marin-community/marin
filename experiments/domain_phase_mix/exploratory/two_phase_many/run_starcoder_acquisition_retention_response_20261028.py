# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl"]
# ///
"""TP055: measured StarCoder falsifier with the unchanged response estimator."""

from __future__ import annotations

import argparse
import importlib.util
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from experiments.domain_phase_mix.exploratory.two_phase_many import run_tpp40_response_profile_20261015 as prior
from experiments.domain_phase_mix.exploratory.two_phase_many import two_phase_benchmark_scoring_20260921 as scoring

BASE = Path(__file__).resolve().parent
PARENT = BASE / "reference_outputs/tpp40_acquisition_retention_20261028"
OUTPUT = PARENT / "measured_starcoder_response"
BENCHMARK = BASE / "reference_outputs/two_phase_benchmark_20260921/v3"
DATA = BENCHMARK / "prepared/starcoder_wsd80_dense"
TEMPLATE = BASE / "run_tpp40_whole_response_fold3_noise_20261015.py"
TEMPLATE_SHA = "46e6846c7c392c8683ff9b80bab7ef80dd7233d9f87a18562f56aac9781fb552"
DEADLINE = datetime(2026, 10, 28, 17, 59, 30, tzinfo=UTC)
SCOPE = "tp055_all5_frozen_starcoder_folds_5_atomic_tasks_response_diagnostic"
TASKS = {
    "programming_languages": "eval/paloma/dolma_100_programing_languages-llama3/bpb",
    "github_cpp": "eval/uncheatable_eval/github_cpp-llama3/bpb",
    "github_python": "eval/uncheatable_eval/github_python-llama3/bpb",
    "c4_en": "eval/paloma/c4_en-llama3/bpb",
    "falcon_refinedweb": "eval/paloma/falcon-refinedweb-llama3/bpb",
}
FAMILIES = ("aggregate_mariner", "equal_group", "global_pool")
MODEL_NAMES = {
    "aggregate_mariner": "response_static",
    "equal_group": "acquisition_retention_equal_response",
    "global_pool": "acquisition_retention_pool_response",
}


def private_procedure() -> Any:
    if prior.digest(TEMPLATE) != TEMPLATE_SHA:
        raise ValueError("The frozen TP046 estimator changed")
    spec = importlib.util.spec_from_file_location("_tp055_private_response_procedure", TEMPLATE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load the frozen response procedure")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


procedure = private_procedure()
backend, template, solver, oracle = (
    procedure.backend,
    procedure.template,
    procedure.solver,
    procedure.stage.oracle,
)
_original_sources = procedure.source_paths
_disk_guard = backend.require_disk_space
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-055",
    "scope": SCOPE,
    "panel": "starcoder_wsd80_dense",
    "repeat": 0,
    "outer_folds": list(range(5)),
    "tasks": TASKS,
    "families": list(FAMILIES),
    "heads": 75,
    "contexts": 25,
    "estimator": "exact TP046 zero-ridge BPB variable projection and full inner shape/strength selection",
    "shapes": list(backend.SHAPES),
    "strengths": list(backend.STRENGTHS),
    "inner_folds": 3,
    "starts": 5,
    "maximum_conditional_fits": 163875,
    "maximum_nonlinear_starts": 819375,
    "floor": "nonnegative absolute floor jointly profiled; not the validated standalone MARINER procedure",
    "fit_information": "only final measured endpoints of the exact asymmetric outer-training rows",
    "held_information": (
        "excluded from fitting; score actual asymmetric/tied rows only after all75 full fits are durable"
    ),
    "matched_tied_truth": "unavailable for general asymmetric rows; do not fabricate or score synthetic counterparts",
    "clocks": "two separately frozen hypotheses; no outcome-based clock selection or union head",
    "cache": "sealed all-fold metadata-only features, immutable read-only, missing features fail",
    "scientific_promotion": False,
    "synthetic_failures": "all prior noisy calibration and identification failures remain binding",
    "gate_changes": False,
    "raw_optimization": False,
    "deadline_utc": DEADLINE.isoformat(),
    "minimum_free_bytes": 4 * 1024**3,
}


def contexts() -> list[tuple[str, str]]:
    return [(str(outer), task) for outer in range(5) for task in TASKS]


def cell(outer: str, task: str, candidate: str) -> Path:
    return OUTPUT / "cells" / f"outer{outer}" / task / candidate


def training_folder(outer: str, task: str) -> Path:
    return OUTPUT / "prepared" / f"outer{outer}" / task


def verify_panel() -> None:
    manifest = prior.read(BENCHMARK / "prepared/manifest.json")
    names = ("metadata.json", "rows.csv", "policies.npz", "folds.csv", "outcomes.csv")
    prior.verify_hashes({str(DATA / name): manifest["outputs"][f"starcoder_wsd80_dense/{name}"] for name in names})
    if prior.digest(procedure.ALL_FOLDS / "result_manifest_v1.json") != procedure.ALL_FOLDS_SEAL_SHA:
        raise ValueError("The sealed metadata-only feature source changed")
    seal = prior.read(procedure.ALL_FOLDS / "result_manifest_v1.json")
    cache_entry = seal["files"]["features.sqlite"]
    prior.verify_hashes({str(procedure.CACHE): cache_entry["sha256"]})
    if any(Path(str(procedure.CACHE) + suffix).exists() for suffix in ("-wal", "-shm")):
        raise ValueError("The immutable cache must remain closed")


def prepare_training() -> None:
    """Materialize deterministic training-only slices without fits or held summaries."""
    verify_panel()
    data, folds = oracle.inputs()
    observed = pd.read_csv(DATA / "outcomes.csv", usecols=list(TASKS.values()), float_precision="round_trip")
    identity = {
        "source_sha256": prior.digest(Path(__file__)),
        "outcomes_sha256": prior.digest(DATA / "outcomes.csv"),
        "folds_sha256": prior.digest(DATA / "folds.csv"),
        "rows_sha256": prior.digest(DATA / "rows.csv"),
        "tasks": TASKS,
    }
    for outer, task in contexts():
        split = oracle.split_indices(data.rows, folds, int(outer))
        indices = split["train"]
        values = observed[TASKS[task]].to_numpy(float)[indices]
        if not np.isfinite(values).all() or data.rows.iloc[indices].tied.any():
            raise ValueError("Require complete asymmetric training observations")
        payload = {
            "identity": identity,
            "outer_fold": int(outer),
            "task": task,
            "target": TASKS[task],
            "train_indices": indices.tolist(),
            "inner_labels": split["inner"].tolist(),
            "observed": values.tolist(),
        }
        folder = training_folder(outer, task)
        path = folder / "training.json"
        if path.exists() and prior.read(path) != payload:
            raise ValueError("Preserve changed training preparation")
        backend.save_json(path, payload)
        backend.save_json(folder / "complete.json", {"training_sha256": prior.digest(path), "identity": identity})


def training_only(world: dict[str, Any], outer: str, train: np.ndarray) -> np.ndarray:
    folder = training_folder(outer, world["name"])
    record, receipt = prior.read(folder / "training.json"), prior.read(folder / "complete.json")
    if receipt["training_sha256"] != prior.digest(folder / "training.json") or receipt["identity"] != record["identity"]:
        raise ValueError("Training slice receipt changed")
    if record["outer_fold"] != int(outer) or record["target"] != TASKS[world["name"]]:
        raise ValueError("Wrong task or outer fold")
    values = np.asarray(record["observed"], float)
    if record["train_indices"] != train.tolist() or values.shape != train.shape or not np.isfinite(values).all():
        raise ValueError("Training row order or values changed")
    return values


def source_paths() -> set[Path]:
    return _original_sources() | {
        Path(__file__),
        Path(scoring.__file__),
        BASE / "test_starcoder_acquisition_retention_response_20261028.py",
    }


def input_paths() -> set[Path]:
    paths = {DATA / name for name in ("metadata.json", "rows.csv", "policies.npz", "folds.csv", "outcomes.csv")}
    paths |= {
        BENCHMARK / "prepared/manifest.json",
        BENCHMARK / "screen_calibration/run.json",
        BENCHMARK / "screen_calibration/predictions.csv",
        BENCHMARK / "screen_calibration/metrics.csv",
        BENCHMARK / "screen_policies/effective_exposure_dsp.json",
        BENCHMARK / "screen_policies/aggregate_mariner_train_median.json",
        procedure.CACHE,
        procedure.ALL_FOLDS / "result_manifest_v1.json",
    }
    for outer, task in contexts():
        paths |= {training_folder(outer, task) / name for name in ("training.json", "complete.json")}
    return paths


def identity() -> dict[str, Any]:
    registered = prior.read(OUTPUT / "registration.json")
    if registered["status"] != "registered" or registered["contract"] != CONTRACT:
        raise ValueError("Register the exact measured diagnostic")
    if registered["environment"] != prior.runtime():
        raise ValueError("Runtime changed")
    for key, paths in (("source_hashes", source_paths()), ("input_hashes", input_paths())):
        if set(registered[key]) != {str(path.resolve()) for path in paths}:
            raise ValueError("Exact source/input whitelist changed")
        prior.verify_hashes(registered[key])
    verify_panel()
    return {key: registered[key] for key in ("source_hashes", "input_hashes", "environment")} | {
        "registration_sha256": prior.digest(OUTPUT / "registration.json")
    }


def execution_identity() -> dict[str, Any]:
    value = identity()
    if prior.read(OUTPUT / "execution_identity.json") != value:
        raise ValueError("Frozen measured-diagnostic identity changed")
    expected = {
        "scope": SCOPE,
        "registration_sha256": value["registration_sha256"],
        "execution_identity_sha256": prior.digest(OUTPUT / "execution_identity.json"),
    }
    if any(prior.read(OUTPUT / "execution_approval.json").get(key) != item for key, item in expected.items()):
        raise ValueError("Exact registered execution approval required")
    return value


def require_resources(path: Path) -> None:
    if datetime.now(UTC) >= DEADLINE:
        backend.save_json(path.parent / f"deadline_stop_{time.time_ns()}.json", {"scientific_failure": False})
        raise RuntimeError("Authorized offline window ended")
    _disk_guard(path)


procedure.OUTPUT = OUTPUT
procedure.CONTRACT = CONTRACT
procedure.contexts = contexts
procedure.cell = cell
procedure.training_only = training_only
procedure.execution_identity = execution_identity
backend.WORLDS = tuple({"name": task, "kind": "empirical", "clock": None} for task in TASKS)
backend.require_disk_space = require_resources


def fit_context(context: tuple[str, str]) -> None:
    """Set this process's fold, then run the exact frozen fitting implementation."""
    require_resources(OUTPUT / "resource_guard")
    procedure.OUTER = int(context[0])
    procedure.fit_context(context)


def held_frame(data: Any, folds: pd.DataFrame, outer: int) -> tuple[np.ndarray, pd.DataFrame]:
    split = oracle.split_indices(data.rows, folds, outer)
    indices = np.r_[split["test"], split["tied_test"]]
    rows = pd.read_csv(DATA / "rows.csv", keep_default_na=False, dtype=str)
    frame = rows.iloc[indices][["row_id", "policy_id", "group_id", "source", "region"]].copy()
    frame["role"] = ["test"] * len(split["test"]) + ["tied_test"] * len(split["tied_test"])
    return indices, frame


def score_all() -> None:
    frozen = execution_identity()
    identity_sha = prior.digest(OUTPUT / "execution_identity.json")
    expected = [(outer, task, candidate) for outer, task in contexts() for candidate in FAMILIES]
    if any(not backend.completed_fit(cell(*item), identity_sha) for item in expected):
        raise ValueError("All75 full fits must be durable before held scoring")
    require_resources(OUTPUT / "resource_guard")
    data, folds = oracle.inputs()
    outcomes = pd.read_csv(DATA / "outcomes.csv", usecols=list(TASKS.values()), float_precision="round_trip")
    import_records, failures, diagnostics = [], [], []
    # The cache is already sealed; this class opens only immutable read connections.
    with closing(sqlite3.connect(f"file:{procedure.CACHE}?mode=ro&immutable=1", uri=True)) as connection:
        cache = backend.helper.Cache(
            connection, backend.helper.Checks(), frozen, {"scales": data.total_scales, "alpha": data.alpha}
        )
        for outer, task, candidate in expected:
            folder = cell(outer, task, candidate)
            fitted = prior.read(folder / "fit.json")
            selected, head = fitted["selected_candidate"], fitted["selected"]
            indices, frame = held_frame(data, folds, int(outer))
            frame["model"], frame["panel"], frame["target"] = MODEL_NAMES[candidate], CONTRACT["panel"], TASKS[task]
            frame["repeat"], frame["outer_fold"] = 0, int(outer)
            frame["observed"] = outcomes[TASKS[task]].to_numpy(float)[indices]
            spec = {"outer_fold": int(outer), "task": task, "candidate": candidate}
            matrix = cache.matrix(
                data.early[indices],
                data.late[indices],
                backend.feature_spec(selected["shape"], selected["mu"], selected["clock"], data.alpha),
            )
            try:
                if head is None:
                    raise ArithmeticError("No finite full-training head")
                frame["predicted"] = solver.prior.predict(matrix, head)
            except ArithmeticError as error:
                failure = spec | {"error": str(error), "prediction_failure": True}
                backend.save_json(folder / "query_failure.json", failure)
                failures.append(failure)
                continue
            backend.atomic_bytes(folder / "predictions.csv", frame.to_csv(index=False).encode())
            metrics = scoring.score_predictions(frame)
            backend.atomic_bytes(folder / "metrics.csv", metrics.to_csv(index=False).encode())
            query_logit = (
                None
                if head["scale"] == 0
                else (np.log(head["scale"]) + matrix @ np.asarray(head["amplitudes"]) - head["normalization"])
            )
            underflow = 0 if query_logit is None else int(np.sum(np.exp(query_logit) == 0))
            inner_unresolved = any(item["unresolved"] for item in fitted["selected_inner_records"])
            status = spec | {
                "selected_mu": selected["mu"],
                "shape": selected["shape"],
                "floor": head["floor"],
                "inner_rmse": float(np.sqrt(fitted["inner_mse"])),
                "full_unresolved": fitted["full_unresolved"],
                "selected_inner_unresolved": inner_unresolved,
                "query_exponential_underflow_count": underflow,
                "zero_scale_closure": head["scale"] == 0,
                "unresolved": bool(fitted["full_unresolved"] or inner_unresolved or underflow or head["scale"] == 0),
                "all_candidate_numerical_counts": backend.profile_diagnostics(
                    prior.read(folder / "profiles.json")["profiles"]
                ),
                "nonfinite_metric_count": int((~np.isfinite(metrics[scoring.METRICS].to_numpy(float))).sum()),
            }
            backend.save_json(folder / "diagnostics.json", status)
            backend.save_json(
                folder / "score_complete.json",
                {
                    "identity_sha256": identity_sha,
                    "files": {
                        name: prior.digest(folder / name)
                        for name in ("fit_complete.json", "predictions.csv", "metrics.csv", "diagnostics.json")
                    },
                },
            )
            diagnostics.append(status)
            import_records.append(frame)
    combined = pd.concat(import_records, ignore_index=True) if import_records else pd.DataFrame()
    backend.atomic_bytes(OUTPUT / "predictions.csv", combined.to_csv(index=False).encode())
    if not combined.empty:
        backend.atomic_bytes(OUTPUT / "metrics.csv", scoring.score_predictions(combined).to_csv(index=False).encode())
        backend.atomic_bytes(
            OUTPUT / "summary.csv", scoring.summarize_predictions(combined).to_csv(index=False).encode()
        )
    backend.save_json(
        OUTPUT / "diagnostics.json",
        {
            "heads": 75,
            "finite_heads": len(diagnostics),
            "query_failures": failures,
            "records": diagnostics,
            "scientific_promotion": False,
            "partial_population_rule": (
                "Missing or failed required cells cannot pass a gate; partial summaries are descriptive"
            ),
        },
    )
    files = [OUTPUT / "predictions.csv", OUTPUT / "diagnostics.json"]
    files.extend(path for path in (OUTPUT / "metrics.csv", OUTPUT / "summary.csv") if path.exists())
    files.extend(path for path in (OUTPUT / "cells").rglob("score_complete.json"))
    files.extend(path for path in (OUTPUT / "cells").rglob("query_failure.json"))
    backend.save_json(
        OUTPUT / "complete.json",
        {
            "identity_sha256": identity_sha,
            "completed_heads": len(diagnostics) + len(failures),
            "files": {str(path.relative_to(OUTPUT)): prior.digest(path) for path in files},
            "scientific_promotion": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "freeze", "fit", "score"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_training()
    elif args.command == "freeze":
        backend.save_json(OUTPUT / "execution_identity.json", identity())
    elif args.command == "fit":
        execution_identity()
        if not 1 <= args.workers <= 4:
            raise ValueError("Use one to four local workers")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(fit_context, contexts()))
    else:
        score_all()


if __name__ == "__main__":
    main()
