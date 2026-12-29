# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP063: minimum two/three-mode capacity within the saved donor-clock cone."""

from __future__ import annotations

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_starcoder_donor_clock_20261028 as states,
)

prior, eq = states.prior, states.eq
ROOT = states.ROOT.parent / "minimal_retention_modes"
SCOPE = "tp063_saved_donor_two_three_mode_capacity_29400_cells"
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-063",
    "scope": SCOPE,
    "question": (
        "How many globally shared retention strengths are needed by the positive donor/additive temporal witnesses?"
    ),
    "population": "Same241asymmetricrows and15pairsets, all development evidence",
    "features": "Subsets of audited donor/additive six-strength temporal cone; all28rate/power pairs and2mass schemes",
    "modes": [2, 3],
    "strengths": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
    "shared_mode_definition": (
        "Each selected strength is available for both buckets with separate nonnegative coefficients"
    ),
    "subsets": "All15pairs and20triples per rate/power/mass context;1960matrices,29400LPs",
    "matrices": 1960,
    "lp_cells": 29400,
    "readout_choice": (
        "Additive only; the full six-strength relative-survival cones already fail Cpp/Python large-gap sets"
    ),
    "controls": "Audited TP062 single and six-mode outputs; no refits or new state integrations",
    "parameter_scaling": (
        "For K chosen strengths and B buckets, K*B benefit coefficients plus B harm coefficients in a future full head"
    ),
    "tied_mapping": (
        "Sum each bucket's nonnegative mode coefficients to recover the native benefit amplitude; harm unchanged"
    ),
    "interpretation": "Finite-grid mode-count diagnostic; temporal features still depend on aggregate exposure",
    "new_model_fit": False,
    "new_integrations": False,
    "raw_optimization": False,
    "scientific_promotion": False,
    "deadline": "17:59:30UTC28October2026;4GiB free space;4local workers maximum",
}


def sources() -> set[Path]:
    return {
        Path(__file__),
        Path(__file__).with_name("test_starcoder_minimal_modes_20261028.py"),
        Path(prior.__file__),
        Path(eq.__file__),
        Path(states.__file__),
        Path(prior.prior.__file__),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    return {
        states.ROOT / "registration.json",
        states.ROOT / "audit_report_v1.json",
        states.ROOT / "prepared/features.npz",
        states.ROOT / "prepared/specifications.json",
        states.ROOT / "prepared/complete.json",
        prior.ROOT / "prepared/pairs.npz",
        prior.ROOT / "prepared/complete.json",
    }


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


def mode_columns(matrix: np.ndarray, selected: tuple[int, ...]) -> np.ndarray:
    """Keep both bucket columns for every selected retention mode, in order."""
    indices = [2 * mode + bucket for mode in selected for bucket in (0, 1)]
    return matrix[:, indices]


def prepare() -> None:
    identity = registered()
    audit = prior.prior.read(states.ROOT / "audit_report_v1.json")
    assert audit["passed"]
    old_specs = prior.prior.read(states.ROOT / "prepared/specifications.json")
    complete = prior.prior.read(states.ROOT / "prepared/complete.json")
    for name, expected in complete["files"].items():
        assert prior.digest(states.ROOT / "prepared" / name) == expected
    matrices, specs = {}, {}
    with np.load(states.ROOT / "prepared/features.npz", allow_pickle=False) as archive:
        for key, spec in old_specs.items():
            if spec["family"] not in ("phase_additive_equal_group_cone", "phase_additive_global_pool_cone"):
                continue
            clock = "equal_group" if "equal_group" in spec["family"] else "global_pool"
            for count in CONTRACT["modes"]:
                for selected in itertools.combinations(range(6), count):
                    new_key = key + "_m" + "".join(map(str, selected))
                    matrices[new_key] = mode_columns(archive[key], selected)
                    specs[new_key] = spec | {
                        "family": f"{count}_modes_{clock}",
                        "selected_indices": list(selected),
                        "strengths": [CONTRACT["strengths"][index] for index in selected],
                        "base_matrix": key,
                    }
    assert len(matrices) == 1960
    folder = ROOT / "prepared"
    folder.mkdir(exist_ok=True)
    path = folder / "features.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            assert set(archive.files) == set(matrices)
            for key, matrix in matrices.items():
                np.testing.assert_array_equal(archive[key], matrix)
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
