# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP067: joint absolute-floor and feature selection on frozen synthetic worlds."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import diagnose_parallel_retention_floor_20261028 as fixed

source, model, prior = fixed.source, fixed.model, fixed.prior
ROOT = source.ROOT.parent / "parallel_retention_joint_floor"
SCOPE = "tp067_full_joint_common_floor_outer4_six_worlds_clean_seed17"
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-067",
    "scope": SCOPE,
    "worlds": "All six unchanged TP065 teachers, clean and seed20261017; twelve contexts",
    "data": "Same 229 asymmetric outer4 training rows and three grouped inner splits",
    "selection": "For every shape, strength set and ridge, run the complete NG2-016/017 common-floor CV search",
    "floor": "Unchanged fixed[-8,8],66coarse values,20transition bisections,4subintervals,1e-8 tolerance,64iterations",
    "grid": "All168 shapes,7single strengths plus21pairs,5ridges,both fixed mass schemes",
    "families": list(source.FAMILIES),
    "coefficients": "Native log-deficit NNLS, nonnegative; ridge on summed benefit amplitudes and harm",
    "numerics": "Cache the identical centered QR factorization within each fixed geometry/ridge/inner fit",
    "failures": "Preserve any scalar-search or unclipped validation failure as a failed candidate; no replacement score",
    "selection_tie_break": "Inner RMSE, candidate index, ridge index; no outcome-dependent family choice",
    "traces": "Compact record and full search hash for every candidate; full replayed trace for each selected head",
    "source_controls": "TP065 native and known-floor arms, TP066 fixed-geometry arms; no control refit",
    "nearest_routes": ["NG2-016", "NG2-017", "TP40-065", "TP40-066"],
    "identification_argument": (
        "TP066 learns useful floors at oracle-selected geometry but cannot repair the provisional-gamma geometry. "
        "Joint selection removes this specific selection-order restriction on the new donor/additive feature class."
    ),
    "limitations": (
        "Prior common-floor failures remain; sampled scalar basins can miss narrow minima, including a known TP066 "
        "clean witness. This bounded search does not span every MARINER floor and is not the qualified headline method."
    ),
    "primary_diagnostics": "Matched gain errors, static-null false gain, held response, menu regret and optimism",
    "held_access": "Score only after all12 contexts and108 selected heads are durably complete",
    "qualification": "Targeted synthetic development diagnostic; no empirical, all-fold or raw-optimizer qualification",
    "scientific_promotion": False,
    "deadline": "17:59:30 UTC28October2026;4GiB free;at most4local workers",
}


@dataclass(frozen=True)
class FixedSystem:
    """A fixed centered design, with its QR reduction shared across floors."""

    matrix: np.ndarray
    response: np.ndarray
    design_mean: np.ndarray
    reduced: np.ndarray
    projection: np.ndarray


def fixed_system(matrix: np.ndarray, response: np.ndarray, ridge: float, penalty: np.ndarray) -> FixedSystem:
    mean = matrix.mean(0)
    rows = matrix - mean
    if ridge:
        rows = np.vstack((rows, math.sqrt(ridge) * penalty))
    if len(rows) <= 2 * matrix.shape[1]:
        raise ValueError("This diagnostic requires enough rows for the existing QR reduction")
    q, reduced = np.linalg.qr(rows, mode="reduced")
    return FixedSystem(matrix, response, mean, reduced, q[: len(response)].T)


def fit_fixed_system(system: FixedSystem, floor: float) -> model.mariner.Head:
    if not math.isfinite(floor) or np.any(system.response < floor):
        raise ValueError("The absolute floor exceeds a training observation or is nonfinite")
    target = np.log(np.maximum(system.response - floor, model.mariner.DEFICIT_FLOOR))
    mean = float(target.mean())
    coefficients, _ = nnls(
        system.reduced,
        system.projection @ (target - mean),
        maxiter=model.mariner.NNLS_MAXITER_FACTOR * system.matrix.shape[1],
    )
    intercept = mean - float(system.design_mean @ coefficients)
    return model.mariner.Head(intercept, coefficients, floor)


def floor_search(matrix: np.ndarray, response: np.ndarray, ridge: float, penalty: np.ndarray, splits: tuple) -> Any:
    """Run the prior scalar search, changing only repeated matrix factorization."""
    systems = tuple(fixed_system(matrix[train], response[train], ridge, penalty) for train, _ in splits)

    def conditional(x: np.ndarray, y: np.ndarray, requested_ridge: float, floor: float) -> fixed.ConditionalHead:
        if requested_ridge != ridge:
            raise ValueError("The fixed-system callback received a different ridge")
        matches = [
            system
            for system in systems
            if system.matrix.shape == x.shape and np.array_equal(system.matrix, x) and np.array_equal(system.response, y)
        ]
        if len(matches) != 1:
            raise ValueError("Conditional input does not identify one frozen training block")
        return fixed.ConditionalHead(fit_fixed_system(matches[0], floor))

    module = fixed.private_floor_search()
    module.fixed_floor_head = conditional
    return module.search_floor_cv(matrix, response, ridge, splits)


def search_digest(search: dict) -> str:
    return hashlib.sha256(json.dumps(search, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sources() -> set[Path]:
    return fixed.sources() | {
        Path(__file__),
        Path(__file__).with_name("test_parallel_retention_joint_floor_20261028.py"),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    return fixed.inputs() | {
        fixed.ROOT / "registration.json",
        fixed.ROOT / "audit_report_v1.json",
        fixed.ROOT / "score_complete.json",
    }


def registered() -> str:
    record = prior.prior.read(ROOT / "registration.json")
    assert record["status"] == "registered" and record["contract"] == CONTRACT
    assert record["environment"] == source.oracle.benchmark.environment_identity()
    for field, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(record[field]) == {str(p.resolve()) for p in paths}
        for name, expected in record[field].items():
            assert prior.digest(Path(name)) == expected
    identity = prior.digest(ROOT / "registration.json")
    assert prior.prior.read(ROOT / "execution_approval.json") == {"scope": SCOPE, "registration_sha256": identity}
    return identity


def contexts() -> list[tuple[str, str]]:
    return [(world["name"], noise) for world in source.WORLDS for noise in source.CONTRACT["noise"]]


def fit_context(context: tuple[str, str]) -> None:
    identity = registered()
    world, noise = context
    output = ROOT / "cells" / world / noise
    if (output / "complete.json").exists():
        receipt = prior.prior.read(output / "complete.json")
        assert receipt["identity"] == identity
        for name, expected in receipt["files"].items():
            assert prior.digest(output / name) == expected
        return
    prior.resource_guard()
    training = prior.prior.read(source.ROOT / "prepared" / world / f"training_{noise}.json")
    train, response = np.asarray(training["train_indices"], int), np.asarray(training["observed"], float)
    splits = tuple(model.temporal.inner_splits(np.asarray(training["inner_labels"], int)))
    native_profile = None
    files = []
    with threadpool_limits(limits=1):
        for clock in source.CLOCKS:
            candidates, profile = [], []
            for mode_index, modes in enumerate(source.MODES):
                prior.resource_guard()
                block = output / "profile" / clock / f"modes{mode_index:02d}.json"
                begin = len(candidates)
                for shape_index, shape in enumerate(model.mariner.SHAPES):
                    candidates.append(
                        model.Candidate(
                            f"m{mode_index:02d}_s{shape_index:03d}",
                            modes,
                            dict(shape),
                            source.matrix(clock, shape, modes)[train],
                        )
                    )
                if block.exists():
                    saved = prior.prior.read(block)
                    assert saved["identity"] == identity and saved["begin"] == begin and saved["modes"] == list(modes)
                    records = saved["profile"]
                elif mode_index == 0 and native_profile is not None:
                    records = native_profile
                    prior.save(
                        block,
                        {
                            "identity": identity,
                            "begin": begin,
                            "modes": list(modes),
                            "profile": records,
                            "adopted": True,
                        },
                    )
                else:
                    records = []
                    penalty = model.amplitude_penalty(2, len(modes))
                    for index in range(begin, len(candidates)):
                        prior.resource_guard()
                        for ridge_index, ridge in enumerate(model.mariner.RIDGE_GRID):
                            record = {"candidate_index": index, "ridge_index": ridge_index, "ridge": ridge, "rmse": None}
                            try:
                                result = floor_search(candidates[index].matrix, response, ridge, penalty, splits)
                                search = result.to_json()
                                record |= {
                                    "rmse": result.inner_rmse,
                                    "floor": result.floor,
                                    "search_sha256": search_digest(search),
                                    "evaluations": search["unique_evaluations"],
                                    "conditional_solves": search["conditional_solves"],
                                    "bound_hits": search["bound_hits"],
                                    "failed_refinements": sum(not item["success"] for item in search["refinements"]),
                                    "failure": None,
                                }
                            except (ValueError, RuntimeError, FloatingPointError) as error:
                                record |= {"failure": type(error).__name__, "message": str(error)}
                            records.append(record)
                    prior.save(
                        block,
                        {
                            "identity": identity,
                            "begin": begin,
                            "modes": list(modes),
                            "profile": records,
                            "adopted": False,
                        },
                    )
                profile.extend(records)
                if mode_index == 0:
                    native_profile = records
            candidate_tuple = tuple(candidates)
            families = [(f"{clock}_{kind}", kind) for kind in source.KINETIC_FAMILIES]
            if clock == source.CLOCKS[0]:
                families.insert(0, ("static", "static"))
            for family, kind in families:
                path = output / f"{family}.json"
                files.append(path)
                allowed = source.family_profile(candidate_tuple, profile, kind)
                finite = [record for record in allowed if record["rmse"] is not None]
                if not finite:
                    prior.save(
                        path,
                        {
                            "identity": identity,
                            "family": family,
                            "status": "failed",
                            "reason": "No finite candidate",
                            "failed_candidates": len(allowed),
                        },
                    )
                    continue
                best = min(finite, key=lambda item: (item["rmse"], item["candidate_index"], item["ridge_index"]))
                candidate = candidates[best["candidate_index"]]
                penalty = model.amplitude_penalty(2, len(candidate.modes))
                replay = floor_search(candidate.matrix, response, best["ridge"], penalty, splits).to_json()
                assert search_digest(replay) == best["search_sha256"]
                head = model.fit_head(candidate.matrix, response, best["ridge"], penalty, 2.5, best["floor"])
                prior.save(
                    path,
                    {
                        "identity": identity,
                        "family": family,
                        "status": "complete",
                        "clock": clock,
                        "shape": candidate.shape,
                        "modes": list(candidate.modes),
                        "ridge": best["ridge"],
                        "floor": best["floor"],
                        "inner_rmse": best["rmse"],
                        "search": replay,
                        "head": fixed.head_payload(head),
                        "failed_candidates": len(allowed) - len(finite),
                        "profile_winner": best,
                    },
                )
    prior.save(output / "complete.json", {"identity": identity, "files": {p.name: prior.digest(p) for p in files}})


def fit(workers: int) -> None:
    identity = registered()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(fit_context, contexts(), chunksize=1):
            pass
    prior.save(ROOT / "fits_complete.json", {"identity": identity, "contexts": 12, "heads": 108})


def score() -> None:
    identity = registered()
    assert prior.prior.read(ROOT / "fits_complete.json") == {"identity": identity, "contexts": 12, "heads": 108}
    prepared = prior.prior.read(source.ROOT / "prepared/complete.json")
    for name, expected in prepared["files"].items():
        assert prior.digest(source.ROOT / "prepared" / name) == expected
    data, folds, _ = source.features()
    split = source.oracle.split_indices(data.rows, folds, 4)
    held = np.concatenate((split["test"], split["tied_test"]))
    records, predictions = [], []
    for world, noise in contexts():
        output = ROOT / "cells" / world / noise
        receipt = prior.prior.read(output / "complete.json")
        assert receipt["identity"] == identity and len(receipt["files"]) == 9
        with np.load(source.ROOT / "prepared" / world / "truth.npz", allow_pickle=False) as archive:
            truth, tied_truth = archive["truth"], archive["tied_truth"]
        for name, expected in receipt["files"].items():
            assert prior.digest(output / name) == expected
            saved = prior.prior.read(output / name)
            base = {"world": world, "noise": noise, "family": saved["family"], "status": saved["status"]}
            if saved["status"] != "complete":
                records.append(base | {"reason": saved["reason"]})
                continue
            h = saved["head"]
            head = model.mariner.Head(h["intercept"], np.asarray(h["coefficients"]), h["floor"])
            actual = model.predict_unclipped(head, source.matrix(saved["clock"], saved["shape"], tuple(saved["modes"])))
            tied = model.predict_unclipped(
                head, source.matrix(saved["clock"], saved["shape"], tuple(saved["modes"]), True)
            )
            gain, true_gain = tied - actual, tied_truth - truth
            selected = min(held, key=lambda i: (actual[i], data.rows.iloc[i].policy_id))
            records.append(
                base
                | {
                    "finite": bool(np.isfinite(actual).all() and np.isfinite(tied).all()),
                    "response_rmse": model.response_rmse(actual[held], truth[held]),
                    "gain_rmse": model.response_rmse(gain[held], true_gain[held]),
                    "max_predicted_gain": float(np.max(gain[held])),
                    "floor": head.floor,
                    "inner_rmse": saved["inner_rmse"],
                    "regret": float(truth[selected] - np.min(truth[held])),
                    "optimism": float(truth[selected] - actual[selected]),
                    "failed_candidates": saved["failed_candidates"],
                }
            )
            for index in held:
                predictions.append(
                    base
                    | {
                        "row_id": data.rows.iloc[index].row_id,
                        "predicted": actual[index],
                        "truth": truth[index],
                        "gain": gain[index],
                        "true_gain": true_gain[index],
                    }
                )
    pd.DataFrame(records).to_csv(ROOT / "metrics_v1.csv", index=False)
    pd.DataFrame(predictions).to_csv(ROOT / "predictions_v1.csv", index=False)
    prior.save(
        ROOT / "score_complete.json",
        {
            "identity": identity,
            "heads": len(records),
            "held_predictions": len(predictions),
            "scientific_promotion": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.workers not in range(1, 5):
        raise ValueError("Use one to four local workers")
    if arguments.stage == "fit":
        fit(arguments.workers)
    else:
        score()
