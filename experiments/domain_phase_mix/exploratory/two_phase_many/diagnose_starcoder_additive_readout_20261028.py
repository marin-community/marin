# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP060: measured ordinal-capacity isolation of the fixed-state additive readout."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_starcoder_equilibrated_ordering_20261028 as eq,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import run_tpp40_readout_isolation_20261015 as readout
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    tpp40_acquisition_retention_joint_models_20261015 as adapter,
)

prior = eq.prior
law = readout.state
ROOT = prior.ROOT.parent / "additive_readout_ordering"
BLOCK_SIZE = 32
SCOPE = "tp060_same_causal_states_additive_readout_241_dense_rows_336_contexts"
CONTRACT = {
    "candidate_id": "TP40-060",
    "scope": SCOPE,
    "nearest_routes": ["TP40-041", "TP40-055", "TP40-058", "TP40-059", "NG2-002", "WSD80-SUR-048"],
    "question": "Does removing exp(-R_tied) attenuation change measured ordinal expressivity at fixed causal dynamics?",
    "new_mechanism": False,
    "population": "Same241 asymmetric rows,8nominal fibers,5tasks and3gap levels as TP058/059",
    "state_contexts": "2clocks x28(rate,power) pairs x6positive strengths =336;80976policy-state pairs",
    "readout": "b_add=b_native+(m_path-m_tied); same nonnegative benefit coefficients and physical harm",
    "parameter_grid": "Unchanged TP055/058 shape and strength grids; no outcome-dependent extension",
    "readout_bound": "0<=b_add<=2*b_native; additive utility can exceed1",
    "exact_tied_and_null": "Use native benefit exactly at tied policy or zero strength; full MARINER algebra retained",
    "primary_families": ["additive_equal", "additive_pool"],
    "diagnostic_capacity_controls": ["additive_equal_rate_cone", "additive_pool_rate_cone"],
    "reuse": "Native, current-readout and polynomial controls are the unchanged TP059 saved cells",
    "new_lp_cells": 35280,
    "coordinate_conditioning": "Same positive column equilibration and numerical primal/dual LP as TP059",
    "state_precision": "Identical frozen law and quadrature settings to existing cache; retain every failed integration",
    "old_feature_replay": "Recomputed current readout must match frozen cached feature <=5e-11 absolute",
    "fitting": "Ordinal capacity only; no floor/coefficient response fit, CV, or raw policy optimizer",
    "interpretation": "Development finite-grid diagnostic; positive order witness is not prediction calibration",
    "prior_failures": "All synthetic and measured estimator/promotion failures remain binding",
    "scientific_promotion": False,
    "deadline": "17:59:30UTC28October2026 and4GiB free-space floor;4local workers maximum",
}


def sources() -> set[Path]:
    return {
        Path(__file__),
        Path(__file__).with_name("test_starcoder_additive_readout_20261028.py"),
        Path(law.__file__),
        Path(readout.__file__),
        Path(adapter.__file__),
        Path(prior.__file__),
        Path(eq.__file__),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    receipt = prior.prior.read(prior.ROOT / "prepared/complete.json")
    return {prior.ROOT / "prepared" / name for name in receipt["files"]} | {
        prior.ROOT / "prepared/complete.json",
        prior.prior.h.DATA / "policies.npz",
        prior.prior.h.DATA / "metadata.json",
        prior.prior.LEGACY / "known_floor_all_folds/features.sqlite",
        eq.ROOT / "registration.json",
        eq.ROOT / "certificate_replay_v1.json",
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


@lru_cache(maxsize=1)
def frozen_inputs() -> tuple[dict, dict, dict, np.ndarray, np.ndarray]:
    specs = prior.prior.read(prior.ROOT / "prepared/specifications.json")
    metadata = prior.prior.read(prior.prior.h.DATA / "metadata.json")
    indices = prior.prior.read(prior.ROOT / "prepared/rows.json")["indices"]
    with np.load(prior.prior.h.DATA / "policies.npz", allow_pickle=False) as archive:
        first, last = archive["phase0_epochs"][indices], archive["phase1_epochs"][indices]
    cache = prior.prior.LEGACY / "known_floor_all_folds/features.sqlite"
    configs = {}
    with closing(sqlite3.connect(f"file:{cache}?mode=ro&immutable=1", uri=True)) as connection:
        for _, encoded in connection.execute("SELECT key,identity FROM contexts"):
            config = json.loads(encoded)["config"]
            clock = config["clock"]
            if clock in configs:
                assert configs[clock] == config
            configs[clock] = config
    assert set(configs) == {"equal_group", "global_pool"}
    return specs, metadata, configs, first, last


def contexts() -> list[dict]:
    specs = prior.prior.read(prior.ROOT / "prepared/specifications.json")
    found = {}
    for spec in specs.values():
        if spec["family"] not in ("equal_group", "global_pool"):
            continue
        shape = spec["shape"]
        key = (spec["family"], shape["rate"], shape["power"], spec["mu"])
        found[key] = {
            "clock": spec["family"],
            "rate": shape["rate"],
            "power": shape["power"],
            "mu": spec["mu"],
        }
    result = [{"key": f"context{i:03d}"} | found[key] for i, key in enumerate(sorted(found))]
    assert len(result) == 336
    return result


def state_readout(first: np.ndarray, last: np.ndarray, alpha: float, spec: dict, config: dict) -> dict[str, np.ndarray]:
    """Evaluate both readouts from exactly the same causal path and tied states."""
    parameters = law.Law(spec["rate"], spec["power"], spec["mu"], ("first", "second"), np.asarray(config["masses"]))
    control = law.Quadrature(config["relative_tolerance"], config["max_panels"])
    total = first + last
    tied = law.integrate(total[None], parameters, control)
    exact_native = spec["mu"] == 0 or adapter.native_tied(first, last, alpha)
    if exact_native:
        path = tied
        hazard = law.native_hazard(total, parameters)
    else:
        path = law.integrate(np.stack((first, last)), parameters, control)
        hazard = path.survival_hazard(parameters) + tied.deficit(parameters)
    result = law.PolicyResult(-np.expm1(-hazard), hazard, path, tied, exact_native)
    features = readout.readouts(result, parameters)
    features |= {
        "path_log_mastery": path.log_mastery,
        "tied_log_mastery": tied.log_mastery,
        "path_log_excess_survival": path.log_excess_survival,
        "tied_log_excess_survival": tied.log_excess_survival,
        "numerical": np.array(
            [
                path.evaluations + tied.evaluations,
                path.panels + tied.panels,
                max(path.maximum_relative_error_estimate, tied.maximum_relative_error_estimate),
            ]
        ),
    }
    assert np.max(abs(features["hazard_benefit"] - features["hazard_benefit_reconstructed"])) < 5e-11
    assert np.min(features["additive_benefit"]) >= -5e-11
    assert np.max(features["additive_benefit"] - 2 * features["native_benefit"]) <= 5e-11
    return features


def state_block(job: tuple[dict, int, str]) -> None:
    spec, start, identity = job
    folder = ROOT / "states" / spec["key"] / f"block{start:03d}"
    receipt_path = folder / "complete.json"
    if receipt_path.exists():
        receipt = prior.prior.read(receipt_path)
        assert receipt["identity"] == identity and receipt["spec"] == spec
        assert prior.digest(folder / "states.npz") == receipt["states_sha256"]
        return
    prior.resource_guard()
    _, metadata, configs, first, last = frozen_inputs()
    collected, failures, indices = [], [], []
    for index in range(start, min(start + BLOCK_SIZE, len(first))):
        prior.resource_guard()
        try:
            collected.append(state_readout(first[index], last[index], metadata["alpha"], spec, configs[spec["clock"]]))
            indices.append(index)
        except (ArithmeticError, ValueError, AssertionError) as error:
            # A failed scientific cell is retained and blocks preparation; this
            # does not substitute a fallback state or retry at higher precision.
            failures.append({"index": index, "exception": type(error).__name__, "message": str(error)})
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.stack([record[key] for record in collected]) for key in collected[0]} if collected else {}
    arrays["indices"] = np.asarray(indices, int)
    temporary = folder / f"states.{os.getpid()}.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(folder / "states.npz")
    prior.save(
        receipt_path,
        {
            "identity": identity,
            "spec": spec,
            "start": start,
            "attempted": min(BLOCK_SIZE, len(first) - start),
            "successes": len(collected),
            "failures": failures,
            "states_sha256": prior.digest(folder / "states.npz"),
        },
    )


def integrate_states(workers: int) -> None:
    identity = registered()
    jobs = [(spec, start, identity) for spec, start in itertools.product(contexts(), range(0, 241, BLOCK_SIZE))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(state_block, jobs, chunksize=1):
            pass
    receipts = [
        prior.prior.read(ROOT / "states" / spec["key"] / f"block{start:03d}/complete.json") for spec, start, _ in jobs
    ]
    attempted = sum(item["attempted"] for item in receipts)
    assert attempted == 80976
    prior.save(
        ROOT / "states_complete.json",
        {
            "identity": identity,
            "attempted": attempted,
            "successes": sum(item["successes"] for item in receipts),
            "failures": sum(len(item["failures"]) for item in receipts),
            "blocks": len(receipts),
        },
    )


def prepare_features() -> None:
    identity = registered()
    complete = prior.prior.read(ROOT / "states_complete.json")
    assert complete["identity"] == identity and complete["failures"] == 0 and complete["successes"] == 80976
    specs, _, _, _, _ = frozen_inputs()
    old, _ = prior.prepared_arrays()
    additive, current = {}, {}
    for spec in contexts():
        blocks = []
        for start in range(0, 241, BLOCK_SIZE):
            folder = ROOT / "states" / spec["key"] / f"block{start:03d}"
            receipt = prior.prior.read(folder / "complete.json")
            assert receipt["identity"] == identity and receipt["spec"] == spec and not receipt["failures"]
            assert prior.digest(folder / "states.npz") == receipt["states_sha256"]
            with np.load(folder / "states.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["indices"], np.arange(start, min(start + BLOCK_SIZE, 241)))
                blocks.append((archive["additive_benefit"], archive["hazard_benefit"]))
        key = (spec["clock"], spec["rate"], spec["power"], spec["mu"])
        additive[key] = -np.concatenate([value[0] for value in blocks])
        current[key] = -np.concatenate([value[1] for value in blocks])
    matrices, descriptions, maximum_replay_error = {}, {}, 0.0
    for key, spec in specs.items():
        if spec["family"] not in ("equal_group", "global_pool"):
            continue
        shape = spec["shape"]
        context = (spec["family"], shape["rate"], shape["power"], spec["mu"])
        error = float(np.max(abs(current[context] - old[key][:, :2])))
        maximum_replay_error = max(maximum_replay_error, error)
        assert error <= 5e-11, (key, error)
        family = "additive_equal" if spec["family"] == "equal_group" else "additive_pool"
        output_key = key.replace(spec["family"], family, 1)
        matrices[output_key] = np.column_stack((additive[context], old[key][:, -2:]))
        descriptions[output_key] = spec | {"family": family}
    for key, spec in specs.items():
        if spec["family"] != "native":
            continue
        suffix = key.rsplit("_s", 1)[1]
        for clock in ("equal", "pool"):
            family = f"additive_{clock}_rate_cone"
            parts = [old[key][:, :2]]
            parts.extend(matrices[f"additive_{clock}_m{m}_s{suffix}"][:, :2] for m in range(1, 7))
            new_key = f"{family}_s{suffix}"
            matrices[new_key] = np.column_stack([*parts, old[key][:, -2:]])
            descriptions[new_key] = {"family": family, "shape": spec["shape"], "mu": None}
    assert len(matrices) == 2352
    folder = ROOT / "prepared"
    folder.mkdir(exist_ok=True)
    output = folder / "features.npz"
    if output.exists():
        with np.load(output, allow_pickle=False) as archive:
            assert set(archive.files) == set(matrices)
            for key, value in matrices.items():
                np.testing.assert_array_equal(archive[key], value)
    else:
        np.savez_compressed(output, **matrices)
    prior.save(folder / "specifications.json", descriptions)
    prior.save(
        folder / "complete.json",
        {
            "identity": identity,
            "feature_matrices": len(matrices),
            "lp_cells": len(matrices) * 15,
            "maximum_old_feature_replay_error": maximum_replay_error,
            "files": {name: prior.digest(folder / name) for name in ("features.npz", "specifications.json")},
        },
    )


@lru_cache(maxsize=1)
def lp_arrays() -> tuple[dict, dict, dict]:
    receipt = prior.prior.read(ROOT / "prepared/complete.json")
    for name, expected in receipt["files"].items():
        assert prior.digest(ROOT / "prepared" / name) == expected
    with np.load(ROOT / "prepared/features.npz", allow_pickle=False) as archive:
        matrices, transformations = {}, {}
        for key in archive.files:
            matrices[key], transformations[key] = eq.equilibrate(archive[key])
    _, pairs = prior.prepared_arrays()
    return matrices, transformations, pairs


def solve_cell(job: tuple[str, str, str]) -> None:
    matrix_key, pair_key, identity = job
    output = ROOT / "cells" / pair_key / f"{matrix_key}.json"
    if output.exists():
        saved = prior.prior.read(output)
        assert (saved["identity"], saved["matrix"], saved["pair_set"]) == (identity, matrix_key, pair_key)
        return
    prior.resource_guard()
    matrices, transforms, pairs = lp_arrays()
    with threadpool_limits(limits=1):
        result = prior.margin_certificate(prior.feature_differences(matrices[matrix_key], pairs[pair_key]))
    prior.save(
        output,
        {"identity": identity, "matrix": matrix_key, "pair_set": pair_key, "transformation": transforms[matrix_key]}
        | result,
    )


def solve(workers: int) -> None:
    identity = registered()
    specs = prior.prior.read(ROOT / "prepared/specifications.json")
    pairs = prior.prior.read(prior.ROOT / "prepared/complete.json")["pair_sets"]
    jobs = [(matrix, pair, identity) for pair in pairs for matrix in specs]
    assert len(jobs) == CONTRACT["new_lp_cells"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(solve_cell, jobs, chunksize=32):
            pass
    prior.save(ROOT / "complete.json", {"identity": identity, "cells": len(jobs), "scientific_promotion": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("states", "prepare", "solve"))
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.workers not in range(1, 5):
        raise ValueError("Use one to four local workers")
    if arguments.stage == "states":
        integrate_states(arguments.workers)
    elif arguments.stage == "prepare":
        prepare_features()
    else:
        solve(arguments.workers)
