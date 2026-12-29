# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP058: floor-free ordinal capacity of frozen physical two-phase features.

For y=phi+exp(c+Xw), ordering depends only on Xw. A linear program
maximizes the smallest signed feature margin, w>=0 and sum(w)=1.
This is an outcome-informed expressivity diagnostic, not a fitted proposer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_tpp40_feasible_response_witness_20261028 as prior,
)

ROOT = prior.PARENT / "feature_ordering_capacity"
MEASURED = prior.PARENT / "measured_starcoder_response"
DEADLINE = datetime(2026, 10, 28, 17, 59, 30, tzinfo=UTC).timestamp()
GAPS = (0.01, 0.03, 0.1)
MINIMUM_GROUP = 30
LP_TOLERANCE = 1e-9
SCOPE = "tp058_dense_asymmetric_fibers_frozen_feature_ordinal_capacity"
CONTRACT = {
    "candidate_id": "TP40-058",
    "scope": SCOPE,
    "information": (
        "Five already inspected StarCoder atomic outcomes; asymmetric rows in nominal groups with at least30 rows"
    ),
    "physical_exposures": "Use actual phase epochs in every feature; do not assume nominal fibers are physically tied",
    "pair_rule": "Every within-group pair with observed BPB separation at least each fixed gap",
    "observed_gap_levels_bpb": list(GAPS),
    "gaps_are_significance_thresholds": False,
    "families": ["native", "equal_group", "global_pool", "equal_rate_cone", "pool_rate_cone", "polynomial_degree4"],
    "native_and_single_rate": "Exact TP055168shapes; native mu0 once; positive mu .1,.3,1,3,10,30 per clock",
    "rate_cone": "Independent nonnegative coefficients for each of seven cached benefit rates; shared physical harm",
    "polynomial_control": (
        "All nonconstant monomials through total degree4 in physical early/late code weights; signed coefficients"
    ),
    "linear_program": "max gamma subject to D*w>=gamma, w>=0, sum(w)=1; D=X_bad-X_good divided by max(1,rowL2)",
    "normalization": (
        "Canonical feature columns without rescaling. Polynomial signed coefficients use positive/negative columns."
    ),
    "margin_interpretation": (
        "Feature-unit margin, not BPB or statistical confidence; only stored finite shape/rate grids"
    ),
    "certificates": "Feasible primal w and dual lambda simplex; lower=min(Dw), upper=max(D.T lambda)",
    "lp_feasibility_tolerance": LP_TOLERANCE,
    "arithmetic_certificate_allowance": 1e-7,
    "retained_failure_rule": "Keep every solver failure, nonfinite value and loose primal-dual certificate",
    "synthetic_controls": (
        "Three exact generating feature matrices at rate.25,power.7,threshold3; amplitudes[1,3,.1,.1], each gap"
    ),
    "nonlinear_fits": False,
    "new_integrations": False,
    "heldout_validation_claim": False,
    "scientific_promotion": False,
    "hard_stop_utc": "2026-10-28T17:59:30Z",
    "minimum_free_gib": 4,
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: Any) -> None:
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise ValueError("Preserve existing version: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(text)
    temporary.replace(path)


def resource_guard() -> None:
    if time.time() >= DEADLINE:
        raise RuntimeError("Registered local research deadline reached")
    if shutil.disk_usage(ROOT).free < 4 * 1024**3:
        raise RuntimeError("Registered4GiB free-space floor reached")


def sources() -> set[Path]:
    return {
        Path(__file__),
        Path(__file__).with_name("test_starcoder_feature_ordering_20261028.py"),
        Path(prior.__file__),
        prior.HELPER,
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    return {prior.h.DATA / name for name in ("metadata.json", "rows.csv", "policies.npz", "outcomes.csv")} | {
        MEASURED / "registration.json",
        prior.LEGACY / "known_floor_all_folds/features.sqlite",
    }


def registered() -> dict:
    registration = prior.read(ROOT / "registration.json")
    assert registration["status"] == "registered" and registration["contract"] == CONTRACT
    for field, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(registration[field]) == {str(p.resolve()) for p in paths}
        for filename, expected in registration[field].items():
            assert digest(Path(filename)) == expected, filename
    approval = prior.read(ROOT / "execution_approval.json")
    assert approval["registration_sha256"] == digest(ROOT / "registration.json") and approval["scope"] == SCOPE
    return registration


def ordered_pairs(groups: np.ndarray, observed: np.ndarray, gap: float) -> np.ndarray:
    """Return all good/bad within-group pairs at the declared observed gap."""
    pairs = []
    for group in sorted(set(groups)):
        indices = np.flatnonzero(groups == group)
        for offset, first in enumerate(indices):
            for last in indices[offset + 1 :]:
                delta = observed[last] - observed[first]
                if abs(delta) >= gap:
                    pairs.append((first, last) if delta > 0 else (last, first))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def feature_differences(matrix: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    differences = matrix[pairs[:, 1]] - matrix[pairs[:, 0]]
    return differences / np.maximum(1, np.linalg.norm(differences, axis=1))[:, None]


def margin_certificate(differences: np.ndarray) -> dict:
    """Return primal and dual witnesses for the maximum minimum feature margin."""
    if not len(differences):
        return {"status": "no_pairs", "pairs": 0, "scientific_promotion": False}
    columns = differences.shape[1]
    objective = np.r_[np.zeros(columns), -1.0]
    result = linprog(
        objective,
        A_ub=np.column_stack((-differences, np.ones(len(differences)))),
        b_ub=np.zeros(len(differences)),
        A_eq=np.array([np.r_[np.ones(columns), 0.0]]),
        b_eq=np.ones(1),
        bounds=[(0, None)] * columns + [(None, None)],
        method="highs",
        options={"primal_feasibility_tolerance": LP_TOLERANCE, "dual_feasibility_tolerance": LP_TOLERANCE},
    )
    record = {"solver_status": int(result.status), "solver_message": result.message, "pairs": len(differences)}
    if not result.success:
        return record | {"status": "solver_failure", "scientific_promotion": False}
    raw_primal, raw_dual = result.x[:-1], -np.asarray(result.ineqlin.marginals)
    # Explicit projection constructs feasible arithmetic witnesses from solver
    # output; it does not alter a policy or the fitted feature family.
    primal, dual = np.maximum(raw_primal, 0), np.maximum(raw_dual, 0)
    if not np.isfinite(primal).all() or not np.isfinite(dual).all() or primal.sum() <= 0 or dual.sum() <= 0:
        return record | {"status": "invalid_certificate", "scientific_promotion": False}
    primal, dual = primal / primal.sum(), dual / dual.sum()
    lower = float(np.min(differences @ primal))
    upper = float(np.max(differences.T @ dual))
    gap = upper - lower
    active = np.flatnonzero(dual)
    return record | {
        "status": "certified_arithmetic" if -1e-7 <= gap <= 1e-7 else "loose_certificate",
        "lower_margin": lower,
        "upper_margin": upper,
        "certificate_gap": gap,
        "solver_margin": float(result.x[-1]),
        "coefficients": primal.tolist(),
        "dual_pair_indices": active.tolist(),
        "dual_weights": dual[active].tolist(),
        "primal_projection_l1": float(np.sum(abs(primal - raw_primal))),
        "dual_projection_l1": float(np.sum(abs(dual - raw_dual))),
        "zero_difference_pairs": int(np.sum(np.all(differences == 0, axis=1))),
        "scientific_promotion": False,
    }


def prepare() -> None:
    registered()
    resource_guard()
    if (ROOT / "prepared/complete.json").exists():
        receipt = prior.read(ROOT / "prepared/complete.json")
        for name, expected in receipt["files"].items():
            assert digest(ROOT / "prepared" / name) == expected
        return
    rows = pd.read_csv(prior.h.DATA / "rows.csv", keep_default_na=False)
    eligible = ~rows.tied
    sizes = rows.loc[eligible].groupby("group_id").size()
    selected = np.flatnonzero(eligible & rows.group_id.isin(sizes[sizes >= MINIMUM_GROUP].index))
    assert len(selected) == 241 and rows.iloc[selected].group_id.nunique() == 8
    metadata = prior.read(prior.h.DATA / "metadata.json")
    contract = prior.read(MEASURED / "registration.json")["contract"]
    tasks, shapes, strengths = contract["tasks"], contract["shapes"], contract["strengths"]
    assert len(shapes) == 168 and strengths == [0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    with np.load(prior.h.DATA / "policies.npz", allow_pickle=False) as archive:
        first, last = archive["phase0_epochs"][selected], archive["phase1_epochs"][selected]
        coordinates = np.column_stack((archive["phase0"][selected, 1], archive["phase1"][selected, 1]))
    outcomes = pd.read_csv(prior.h.DATA / "outcomes.csv", usecols=list(tasks.values()), float_precision="round_trip")
    assert np.isfinite(outcomes.iloc[selected].to_numpy(float)).all()
    matrices, specifications, benefit_cache = {}, {}, {}
    cache = prior.LEGACY / "known_floor_all_folds/features.sqlite"
    with closing(sqlite3.connect(f"file:{cache}?mode=ro&immutable=1", uri=True)) as connection:
        cache_contexts = {}
        for key, encoded in connection.execute("SELECT key,identity FROM contexts"):
            value = json.loads(encoded)
            assert prior.h.key(value) == key
            cache_contexts[value["config"]["clock"], value["rate"], value["power"], value["mu"]] = key
        for shape_index, shape in enumerate(shapes):
            resource_guard()
            for clock in ("equal_group", "global_pool"):
                rate_features = []
                for strength_index, mu in enumerate(strengths):
                    feature_key = (clock if mu else "native", shape["rate"], shape["power"], mu)
                    if feature_key not in benefit_cache:
                        spec = {"shape": shape, "mu": mu, "clock": clock}
                        benefit_cache[feature_key] = prior.h.design(
                            connection, cache_contexts, first, last, spec, metadata["alpha"]
                        )[:, :2]
                    benefit = benefit_cache[feature_key]
                    harm = np.logaddexp(0, np.log1p(first + last) - shape["threshold"]) ** 2
                    key = f"{'native' if mu == 0 else clock}_m{strength_index}_s{shape_index:03d}"
                    matrix = np.column_stack((benefit, harm))
                    if key in matrices:
                        assert np.array_equal(matrix, matrices[key])
                    else:
                        matrices[key] = matrix
                        specifications[key] = {"family": "native" if mu == 0 else clock, "shape": shape, "mu": mu}
                    rate_features.append(benefit)
                family = "equal_rate_cone" if clock == "equal_group" else "pool_rate_cone"
                key = f"{family}_s{shape_index:03d}"
                matrices[key] = np.column_stack((*rate_features, harm))
                specifications[key] = {"family": family, "shape": shape, "mu": None}
    early, late = coordinates.T
    polynomial = np.column_stack([early**i * late**j for i in range(5) for j in range(5 - i) if i + j > 0])
    matrices["polynomial_degree4"] = np.column_stack((polynomial, -polynomial))
    specifications["polynomial_degree4"] = {"family": "polynomial_degree4", "shape": None, "mu": None}
    assert len(matrices) == 2521
    pairs = {
        f"{task}_g{gap:g}": ordered_pairs(
            rows.iloc[selected].group_id.to_numpy(), outcomes[target].to_numpy()[selected], gap
        )
        for task, target in tasks.items()
        for gap in GAPS
    }
    shape_index = shapes.index({"rate": 0.25, "power": 0.7, "threshold": 3.0})
    synthetic = []
    amplitude = np.array([1.0, 3.0, 0.1, 0.1])
    for name in (
        f"native_m0_s{shape_index:03d}",
        f"equal_group_m4_s{shape_index:03d}",
        f"global_pool_m4_s{shape_index:03d}",
    ):
        matrix = matrices[name]
        observed = 0.6 + np.exp(1 + matrix @ amplitude)
        for gap in GAPS:
            control_pairs = ordered_pairs(rows.iloc[selected].group_id.to_numpy(), observed, gap)
            differences = feature_differences(matrix, control_pairs)
            result = margin_certificate(differences)
            if len(control_pairs):
                witness = float(np.min(differences @ (amplitude / amplitude.sum())))
                assert result["status"] == "certified_arithmetic" and witness > 0
                assert result["lower_margin"] >= witness - 1e-7
                result["known_feasible_margin"] = witness
            synthetic.append({"feature": name, "gap": gap} | result)
    prepared = ROOT / "prepared"
    prepared.mkdir(exist_ok=True)
    np.savez_compressed(prepared / "features.npz", **matrices)
    np.savez_compressed(prepared / "pairs.npz", **pairs)
    save(prepared / "specifications.json", specifications)
    save(prepared / "rows.json", {"indices": selected.tolist(), "row_ids": rows.iloc[selected].row_id.tolist()})
    save(prepared / "synthetic_controls.json", {"records": synthetic, "scope": "LP/feature arithmetic only"})
    save(
        prepared / "complete.json",
        {
            "registration_sha256": digest(ROOT / "registration.json"),
            "rows": len(selected),
            "groups": 8,
            "feature_matrices": len(matrices),
            "pair_sets": {key: len(value) for key, value in pairs.items()},
            "lp_cells": len(matrices) * len(pairs),
            "files": {
                name: digest(prepared / name)
                for name in ("features.npz", "pairs.npz", "specifications.json", "rows.json", "synthetic_controls.json")
            },
        },
    )


@lru_cache(maxsize=1)
def prepared_arrays() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    with np.load(ROOT / "prepared/features.npz", allow_pickle=False) as archive:
        features = {key: archive[key] for key in archive.files}
    with np.load(ROOT / "prepared/pairs.npz", allow_pickle=False) as archive:
        pairs = {key: archive[key] for key in archive.files}
    return features, pairs


def solve_cell(job: tuple[str, str, str]) -> None:
    matrix_key, pair_key, identity = job
    output = ROOT / "cells" / pair_key / f"{matrix_key}.json"
    if output.exists():
        existing = prior.read(output)
        assert existing["identity_sha256"] == identity
        assert (existing["matrix"], existing["pair_set"]) == (matrix_key, pair_key)
        return
    resource_guard()
    matrices, pairs = prepared_arrays()
    with threadpool_limits(limits=1):
        result = margin_certificate(feature_differences(matrices[matrix_key], pairs[pair_key]))
    save(output, {"identity_sha256": identity, "matrix": matrix_key, "pair_set": pair_key} | result)


def run(workers: int) -> None:
    registered()
    receipt = prior.read(ROOT / "prepared/complete.json")
    for name, expected in receipt["files"].items():
        assert digest(ROOT / "prepared" / name) == expected
    identity = digest(ROOT / "prepared/complete.json")
    specifications = prior.read(ROOT / "prepared/specifications.json")
    jobs = [(matrix, pairs, identity) for pairs in receipt["pair_sets"] for matrix in specifications]
    assert len(jobs) == receipt["lp_cells"] == 37815
    if workers not in range(1, 5):
        raise ValueError("Use one to four local workers")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(solve_cell, jobs, chunksize=32):
            pass
    save(ROOT / "fit_complete.json", {"identity_sha256": identity, "cells": len(jobs), "scientific_promotion": False})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        prepare()
    else:
        run(arguments.workers)


if __name__ == "__main__":
    main()
