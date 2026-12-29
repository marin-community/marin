# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP059: column-equilibrated control for the frozen ordinal capacity LPs.

Positive affine column transforms and removal of exactly constant columns do
not change strict-order feasibility with an unconstrained intercept. Margin
units do change. This diagnoses LP conditioning, not a surrogate improvement.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import diagnose_starcoder_feature_ordering_20261028 as prior

ROOT = prior.ROOT.parent / "equilibrated_feature_ordering"
SCOPE = "tp059_positive_affine_feature_equilibration_same_ordinal_constraints"
CONTRACT = {
    "candidate_id": "TP40-059",
    "scope": SCOPE,
    "population": "Exact37815 TP058 cells, unchanged row identities, pairs, features and declared observed-gap levels",
    "transform": "Z_j=(X_j-min X_j)/(max X_j-min X_j); omit only exactly constant columns",
    "equivalence": "a_raw=a_scaled/span>=0 and intercept absorbs column offsets; strict-order feasibility unchanged",
    "margin_units": (
        "Changed by coefficient normalization after rescaling; do not compare margin magnitudes as predictive gains"
    ),
    "weak_column_report": "Flag spans <=256eps*max(1,maxabs(column)); retain rather than delete them",
    "bounds": "Same primal/dual simplex certificate after positive column rescaling",
    "new_states_or_integrations": False,
    "nonlinear_fits": False,
    "new_label_access": False,
    "scientific_promotion": False,
    "deadline": "Inherited17:59:30UTC28October2026 and4GiB free-space stop",
}


def equilibrate(matrix: np.ndarray) -> tuple[np.ndarray, dict]:
    minimum, maximum = np.min(matrix, axis=0), np.max(matrix, axis=0)
    span = maximum - minimum
    active = np.flatnonzero(span > 0)
    threshold = 256 * np.finfo(float).eps * np.maximum(1, np.max(abs(matrix), axis=0))
    weak = np.flatnonzero((span > 0) & (span <= threshold))
    transformed = (matrix[:, active] - minimum[active]) / span[active]
    return transformed, {
        "active_columns": active.tolist(),
        "constant_columns": np.flatnonzero(span == 0).tolist(),
        "floating_resolution_columns": weak.tolist(),
        "offsets": minimum[active].tolist(),
        "spans": span[active].tolist(),
        "raw_column_count": matrix.shape[1],
    }


def sources() -> set[Path]:
    return {
        Path(__file__),
        Path(__file__).with_name("test_starcoder_equilibrated_ordering_20261028.py"),
        Path(prior.__file__),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    receipt = prior.prior.read(prior.ROOT / "prepared/complete.json")
    return {prior.ROOT / "prepared" / name for name in receipt["files"]} | {
        prior.ROOT / "prepared/complete.json",
        prior.ROOT / "registration.json",
        prior.ROOT / "fit_complete.json",
        prior.ROOT / "certificate_replay_v1.json",
    }


def registered() -> None:
    registration = prior.prior.read(ROOT / "registration.json")
    assert registration["status"] == "registered" and registration["contract"] == CONTRACT
    for field, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(registration[field]) == {str(p.resolve()) for p in paths}
        for filename, expected in registration[field].items():
            assert prior.digest(Path(filename)) == expected
    approval = prior.prior.read(ROOT / "execution_approval.json")
    assert approval["scope"] == SCOPE
    assert approval["registration_sha256"] == prior.digest(ROOT / "registration.json")


@lru_cache(maxsize=1)
def arrays() -> tuple[dict, dict, dict]:
    raw, pairs = prior.prepared_arrays()
    matrices, transformations = {}, {}
    for name, matrix in raw.items():
        matrices[name], transformations[name] = equilibrate(matrix)
    return matrices, pairs, transformations


def solve_cell(job: tuple[str, str, str]) -> None:
    matrix_key, pair_key, identity = job
    output = ROOT / "cells" / pair_key / f"{matrix_key}.json"
    if output.exists():
        existing = prior.prior.read(output)
        assert (existing["identity_sha256"], existing["matrix"], existing["pair_set"]) == (
            identity,
            matrix_key,
            pair_key,
        )
        return
    prior.resource_guard()
    matrices, pairs, transformations = arrays()
    matrix, transformation = matrices[matrix_key], transformations[matrix_key]
    result: dict[str, Any]
    if matrix.shape[1] == 0:
        result = {"status": "all_features_constant", "pairs": len(pairs[pair_key])}
    else:
        with threadpool_limits(limits=1):
            result = prior.margin_certificate(prior.feature_differences(matrix, pairs[pair_key]))
    if "coefficients" in result:
        weights = np.asarray(result["coefficients"])
        weak = np.isin(transformation["active_columns"], transformation["floating_resolution_columns"])
        result["weight_on_floating_resolution_columns"] = float(weights[weak].sum())
        result["raw_amplitudes_on_active_columns"] = (weights / np.asarray(transformation["spans"])).tolist()
    prior.save(
        output,
        {"identity_sha256": identity, "matrix": matrix_key, "pair_set": pair_key, "transformation": transformation}
        | result,
    )


def run(workers: int) -> None:
    registered()
    receipt = prior.prior.read(prior.ROOT / "prepared/complete.json")
    specs = prior.prior.read(prior.ROOT / "prepared/specifications.json")
    identity = prior.digest(ROOT / "registration.json")
    jobs = [(matrix, pairs, identity) for pairs in receipt["pair_sets"] for matrix in specs]
    assert len(jobs) == 37815
    if workers not in range(1, 5):
        raise ValueError("Use one to four local workers")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(solve_cell, jobs, chunksize=32):
            pass
    prior.save(ROOT / "complete.json", {"identity_sha256": identity, "cells": len(jobs), "scientific_promotion": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    run(arguments.workers)
