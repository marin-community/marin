# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP061: remove aggregate-score drift from the saved ordinal feature diagnostic."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_starcoder_additive_readout_20261028 as states,
)

prior, eq = states.prior, states.eq
ROOT = states.ROOT.parent / "phase_only_ordering"
SCOPE = "tp061_saved_state_phase_only_ordering_11760_cells"
CONTRACT = {
    "candidate_id": "TP40-061",
    "scope": SCOPE,
    "question": "Can the saved temporal departure features alone satisfy the same observed order sets?",
    "features": "Minus stored state_contrast for additive; minus stored hazard_departure for current readout",
    "equivalence": (
        "Replace all native-benefit and physical-harm contributions by within-group constants, including native parts "
        "bundled inside retained-benefit columns; these cancel from every within-group pair"
    ),
    "physical_scope": (
        "Feature ablation only; observed groups have real aggregate drift and labels are not exact phase gains"
    ),
    "families": "Both fixed clocks and readouts; single strength and nonnegative six-positive-strength cone",
    "population": "Identical241 asymmetric rows and15 pair sets fromTP058",
    "matrices": 784,
    "lp_cells": 11760,
    "shape": "28 frozen rate/power pairs; harm threshold vanishes and is not duplicated",
    "conditioning": "Same positive affine column scaling and primal/dual numerical LP; retain weak-column flags",
    "zero_strength": "Zero temporal features cannot satisfy strict ordering; remove rather than duplicate",
    "numerical_failures": "Retain all failed LPs and weak-column weights; no hidden retries",
    "interpretation": "No exact matched-aggregate labels, causal identification, BPB calibration, or prediction claim",
    "new_integrations": False,
    "new_nonlinear_fits": False,
    "new_model": False,
    "scientific_promotion": False,
    "deadline": "17:59:30UTC28October2026;4GiB disk floor;4local workers maximum",
}


def sources() -> set[Path]:
    return {
        Path(__file__),
        Path(__file__).with_name("test_starcoder_phase_only_ordering_20261028.py"),
        Path(prior.__file__),
        Path(eq.__file__),
        Path(states.__file__),
        Path(prior.prior.__file__),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    paths = {
        states.ROOT / "registration.json",
        states.ROOT / "states_complete.json",
        states.ROOT / "audit_report_v1.json",
        prior.ROOT / "prepared/pairs.npz",
        prior.ROOT / "prepared/complete.json",
        eq.ROOT / "result_manifest_v1.json",
    }
    paths.update(states.ROOT.glob("states/*/*/complete.json"))
    paths.update(states.ROOT.glob("states/*/*/states.npz"))
    return paths


def registered() -> str:
    registration = prior.prior.read(ROOT / "registration.json")
    assert registration["status"] == "registered" and registration["contract"] == CONTRACT
    for field, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(registration[field]) == {str(p.resolve()) for p in paths}
        for filename, expected in registration[field].items():
            assert prior.digest(Path(filename)) == expected
    identity = prior.digest(ROOT / "registration.json")
    approval = prior.prior.read(ROOT / "execution_approval.json")
    assert approval["scope"] == SCOPE and approval["registration_sha256"] == identity
    return identity


def phase_features(saved: Any) -> dict[str, np.ndarray]:
    """Extract signed departures without any bundled native-benefit variation."""
    return {"additive": -saved["state_contrast"], "hazard": -saved["hazard_departure"]}


def prepare() -> None:
    identity = registered()
    assert prior.prior.read(states.ROOT / "audit_report_v1.json")["passed"]
    matrices, specs, grouped = {}, {}, {}
    for context in sorted((states.ROOT / "states").iterdir()):
        parts = {"additive": [], "hazard": []}
        for folder in sorted(context.iterdir()):
            receipt = prior.prior.read(folder / "complete.json")
            assert not receipt["failures"]
            spec = receipt["spec"]
            with np.load(folder / "states.npz", allow_pickle=False) as archive:
                for name, values in phase_features(archive).items():
                    parts[name].append(values)
        for readout, pieces in parts.items():
            matrix = np.concatenate(pieces)
            assert matrix.shape == (241, 2)
            key = f"{readout}_{context.name}"
            matrices[key] = matrix
            family = f"{readout}_{spec['clock']}"
            specs[key] = spec | {"family": family, "readout": readout}
            grouped.setdefault((readout, spec["clock"], spec["rate"], spec["power"]), {})[spec["mu"]] = matrix
    for index, (key, values) in enumerate(sorted(grouped.items())):
        readout, clock, rate, power = key
        assert sorted(values) == [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
        name = f"cone{index:03d}"
        matrices[name] = np.column_stack([values[mu] for mu in sorted(values)])
        specs[name] = {"family": f"{readout}_{clock}_cone", "readout": readout, "rate": rate, "power": power, "mu": None}
    assert len(matrices) == 784
    folder = ROOT / "prepared"
    folder.mkdir(exist_ok=True)
    path = folder / "features.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            assert set(archive.files) == set(matrices)
            for key, value in matrices.items():
                np.testing.assert_array_equal(archive[key], value)
    else:
        np.savez_compressed(path, **matrices)
    prior.save(folder / "specifications.json", specs)
    prior.save(
        folder / "complete.json",
        {
            "identity": identity,
            "files": {name: prior.digest(folder / name) for name in ("features.npz", "specifications.json")},
        },
    )


@lru_cache(maxsize=1)
def arrays() -> tuple[dict, dict, dict]:
    receipt = prior.prior.read(ROOT / "prepared/complete.json")
    for name, expected in receipt["files"].items():
        assert prior.digest(ROOT / "prepared" / name) == expected
    matrices, transforms = {}, {}
    with np.load(ROOT / "prepared/features.npz", allow_pickle=False) as archive:
        for key in archive.files:
            matrices[key], transforms[key] = eq.equilibrate(archive[key])
    with np.load(prior.ROOT / "prepared/pairs.npz", allow_pickle=False) as archive:
        pairs = {key: archive[key] for key in archive.files}
    return matrices, transforms, pairs


def solve_cell(job: tuple[str, str, str]) -> None:
    matrix_key, pair_key, identity = job
    output = ROOT / "cells" / pair_key / f"{matrix_key}.json"
    if output.exists():
        saved = prior.prior.read(output)
        assert (saved["identity"], saved["matrix"], saved["pair_set"]) == (identity, matrix_key, pair_key)
        return
    prior.resource_guard()
    matrices, transforms, pairs = arrays()
    matrix, transform = matrices[matrix_key], transforms[matrix_key]
    result: dict[str, Any]
    if matrix.shape[1] == 0:
        result = {"status": "all_features_constant", "pairs": len(pairs[pair_key])}
    else:
        with threadpool_limits(limits=1):
            result = prior.margin_certificate(prior.feature_differences(matrix, pairs[pair_key]))
    if "coefficients" in result:
        weights = np.asarray(result["coefficients"])
        weak = np.isin(transform["active_columns"], transform["floating_resolution_columns"])
        result["weak_column_weight"] = float(weights[weak].sum())
        result["raw_amplitudes_on_active_columns"] = (weights / np.asarray(transform["spans"])).tolist()
    prior.save(
        output, {"identity": identity, "matrix": matrix_key, "pair_set": pair_key, "transformation": transform} | result
    )


def solve(workers: int) -> None:
    identity = registered()
    specs = prior.prior.read(ROOT / "prepared/specifications.json")
    pairs = prior.prior.read(prior.ROOT / "prepared/complete.json")["pair_sets"]
    jobs = [(matrix, pair, identity) for pair in pairs for matrix in specs]
    assert len(jobs) == CONTRACT["lp_cells"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(solve_cell, jobs, chunksize=32):
            pass
    prior.save(ROOT / "complete.json", {"identity": identity, "cells": len(jobs), "scientific_promotion": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "solve"))
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.workers not in range(1, 5):
        raise ValueError("Use one to four local workers")
    if arguments.stage == "prepare":
        prepare()
    else:
        solve(arguments.workers)
