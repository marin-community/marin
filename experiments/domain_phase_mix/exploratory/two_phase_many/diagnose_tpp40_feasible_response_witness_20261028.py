# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas"]
# ///
"""Compare frozen conditional objectives with feasible generating-amplitude witnesses.

This synthetic diagnostic performs algebraic nonnegative floor/scale profiling
at fixed known amplitudes. It runs no nonlinear solver, policy search, new ODE,
or held-outer query. Failure to beat a witness can falsify a conditional solve;
beating it cannot certify global convergence or predictive identification.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import math
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
PARENT = BASE / "reference_outputs/tpp40_acquisition_retention_20261028"
LEGACY = BASE / "reference_outputs/tpp40_acquisition_retention_20261015"
OUTPUT = PARENT / "conditional_feasible_witness"
HELPER = LEGACY / "whole_response_clean_v2/audit/independent_selected_replay_v1.py"
HELPER_SHA = "d6c97fef0abd328f01b79bd5be5b5b3c720a58f7cb16709f78998a6ffd4e1286"
SCOPE = "tp056_fixed_generating_amplitude_inner_objective_witness_all18_contexts"
SHAPE = {"rate": 0.25, "power": 0.7, "threshold": 3.0}
AMPLITUDES = np.array([1.0, 3.0, 0.1, 0.1])
SEEDS = ("20261015", "20261016", "20261017")
WORLDS = {
    "native_null": ("aggregate_mariner", 0.0),
    "equal_positive": ("equal_group", 3.0),
    "pool_positive": ("global_pool", 3.0),
}
UPSTREAM = {3: LEGACY / "whole_response_fold3_noise", 4: PARENT / "whole_response_fold4_noise"}
NUMERICAL_MSE_ALLOWANCE = 2e-10
CONTRACT = {
    "candidate_id": "TP40-056",
    "scope": SCOPE,
    "outer_folds": [3, 4],
    "noise_seeds": list(SEEDS),
    "worlds": {name: {"candidate": family, "mu": mu} for name, (family, mu) in WORLDS.items()},
    "generating_shape": SHAPE,
    "generating_amplitudes": AMPLITUDES.tolist(),
    "generating_floor": 0.6,
    "generating_intercept": 1.0,
    "conditional_records": 54,
    "contexts": 18,
    "witness": "known amplitudes; original floor/intercept and nonnegative algebraically profiled floor/scale",
    "information": (
        "existing outer-training observations and cached features only; generating amplitudes are oracle information"
    ),
    "numerical_mse_allowance": NUMERICAL_MSE_ALLOWANCE,
    "allowance_provenance": "existing independent conditional floor/scale replay tolerance; not a new scientific gate",
    "nonlinear_fits": False,
    "new_integrations": False,
    "held_outer_queries": False,
    "scientific_promotion": False,
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


if digest(HELPER) != HELPER_SHA:
    raise ValueError("Pinned independent arithmetic helper changed")
SPEC = importlib.util.spec_from_file_location("_tp056_independent_arithmetic", HELPER)
assert SPEC is not None and SPEC.loader is not None
h = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(h)


@dataclass(frozen=True)
class LinearWitness:
    floor: float
    scale: float
    mean_squared_bpb: float


def linear_witness(phi: np.ndarray, observed: np.ndarray) -> LinearWitness:
    """Minimize two-column squared error over the nonnegative quadrant."""
    x, y = np.asarray(phi, np.longdouble), np.asarray(observed, np.longdouble)
    faces = [
        (np.longdouble(0), max(np.longdouble(0), (x @ y) / (x @ x))),
        (max(np.longdouble(0), y.mean()), np.longdouble(0)),
    ]
    centered = x - x.mean()
    if centered @ centered > 0:
        scale = (centered @ (y - y.mean())) / (centered @ centered)
        floor = y.mean() - scale * x.mean()
        if floor >= 0 and scale >= 0:
            faces.append((floor, scale))
    floor, scale = min(faces, key=lambda pair: np.mean((pair[0] + pair[1] * x - y) ** 2))
    return LinearWitness(float(floor), float(scale), float(np.mean((floor + scale * x - y) ** 2)))


def contexts() -> list[tuple[int, str, str, str, float, Path]]:
    return [
        (outer, seed, world, family, mu, root / f"cells/outer{outer}" / seed / world / family)
        for outer, root in UPSTREAM.items()
        for seed in SEEDS
        for world, (family, mu) in WORLDS.items()
    ]


def generating_profile(folder: Path, mu: float) -> dict:
    matches = [
        p for p in read(folder / "profiles.json")["profiles"] if p["spec"]["shape"] == SHAPE and p["spec"]["mu"] == mu
    ]
    if len(matches) != 1:
        raise ValueError("Require exactly one generating-shape/kinetic profile")
    return matches[0]


def source_paths() -> set[Path]:
    return {Path(__file__), BASE / "test_tpp40_feasible_response_witness_20261028.py", HELPER, OUTPUT / "proposal_v1.md"}


def input_paths() -> set[Path]:
    paths = {h.DATA / name for name in ("metadata.json", "rows.csv", "folds.csv", "policies.npz")}
    paths |= {LEGACY / "known_floor_all_folds/features.sqlite", LEGACY / "stage1/registration.json"}
    for outer, seed, world, _family, mu, folder in contexts():
        paths |= {
            UPSTREAM[outer] / name
            for name in ("registration.json", "execution_identity.json", "complete.json", "result_manifest_v1.json")
        }
        paths |= {folder / name for name in ("fit.json", "fit_complete.json", "profiles.json")}
        training = LEGACY / f"response_profile/cells/outer{outer}" / seed / world / "initialization"
        paths |= {training / "starts.json", training / "complete.json"}
        paths.update(Path(record["path"]) for record in generating_profile(folder, mu)["conditional_records"])
    return paths


def run() -> None:
    registration = read(OUTPUT / "registration.json")
    if registration["contract"] != CONTRACT or registration["status"] != "registered":
        raise ValueError("Exact witness population must be registered")
    for key, paths in (("source_hashes", source_paths()), ("input_hashes", input_paths())):
        if set(registration[key]) != {str(path.resolve()) for path in paths}:
            raise ValueError("Witness source/input whitelist changed")
        for filename, expected in registration[key].items():
            if digest(Path(filename)) != expected:
                raise ValueError("Witness input changed: " + filename)
    approval = read(OUTPUT / "execution_approval.json")
    if approval["registration_sha256"] != digest(OUTPUT / "registration.json") or approval["scope"] != SCOPE:
        raise ValueError("Require exact registered execution scope")
    teacher = read(LEGACY / "stage1/registration.json")["contract"]
    if teacher["head"] != {
        "floor": 0.6,
        "intercept": 1.0,
        "coefficients": AMPLITUDES.tolist(),
    }:
        raise ValueError("Generating coefficients differ from the frozen teacher")
    if teacher["shape"] != SHAPE:
        raise ValueError("Generating shape differs from the frozen teacher")
    for world, (_family, mu) in WORLDS.items():
        if next(item for item in teacher["worlds"] if item["name"] == world)["mu"] != mu:
            raise ValueError("Generating kinetics differ from the frozen teacher")
    metadata = read(h.DATA / "metadata.json")
    with np.load(h.DATA / "policies.npz", allow_pickle=False) as archive:
        first, last = archive["phase0_epochs"].copy(), archive["phase1_epochs"].copy()
    rows = pd.read_csv(h.DATA / "rows.csv", usecols=["row_id", "tied"])
    folds = pd.read_csv(h.DATA / "folds.csv")
    lookup = {row: i for i, row in enumerate(rows.row_id)}
    records, summaries = [], []
    cache = LEGACY / "known_floor_all_folds/features.sqlite"
    with closing(sqlite3.connect(f"file:{cache}?mode=ro&immutable=1", uri=True)) as connection:
        cache_contexts = {}
        for key, encoded in connection.execute("SELECT key,identity FROM contexts"):
            value = json.loads(encoded)
            if h.key(value) != key:
                raise ValueError("Corrupt cache context")
            cache_contexts[value["config"]["clock"], value["rate"], value["power"], value["mu"]] = key
        for outer, seed, world, family, mu, folder in contexts():
            profile = generating_profile(folder, mu)
            part = folds[(folds["repeat"] == 0) & (folds.outer_fold == outer) & (folds.role == "train")]
            train = np.array([lookup[row] for row in part.row_id], int)
            labels = part.inner_fold.to_numpy(int)
            if rows.iloc[train].tied.any():
                raise ValueError("A tied outcome entered this witness")
            training = read(
                LEGACY / f"response_profile/cells/outer{outer}" / seed / world / "initialization/starts.json"
            )
            if training["train_indices"] != train.tolist():
                raise ValueError("Training identity changed")
            observed = np.asarray(training["observed"])
            matrix = h.design(connection, cache_contexts, first[train], last[train], profile["spec"], metadata["alpha"])
            identity_sha = digest(UPSTREAM[outer] / "execution_identity.json")
            for item in profile["conditional_records"]:
                path = Path(item["path"])
                if digest(path) != item["sha256"]:
                    raise ValueError("Conditional record changed")
                payload = json.loads(gzip.decompress(path.read_bytes()))
                local = np.flatnonzero(labels != item["label"])
                held = np.flatnonzero(labels == item["label"])
                if item["train_indices"] != local.tolist() or item["held_indices"] != held.tolist():
                    raise ValueError("Conditional split changed")
                x, y = matrix[local], observed[local]
                if payload["header"]["input_sha256"] != h.key({"matrix": x.tolist(), "observed": y.tolist()}):
                    raise ValueError("Conditional feature/label identity differs")
                if payload["header"]["identity_sha256"] != identity_sha or payload["fit_sha256"] != h.key(
                    payload["fit"]
                ):
                    raise ValueError("Conditional payload identity differs")
                logits = x @ AMPLITUDES
                witness = linear_witness(np.exp(logits - logits.max()), y)
                original_mse = h.rms(0.6 + np.exp(1 + logits) - y) ** 2
                selected = payload["fit"]["selected"]
                saved_mse = None if selected is None else float(selected["raw_mean_squared_bpb"])
                if saved_mse is not None:
                    replay = h.rms(h.prediction(x, selected) - y) ** 2
                    if not math.isclose(saved_mse, replay, rel_tol=2e-12, abs_tol=2e-12):
                        raise ValueError("Saved objective does not replay")
                gap = None if saved_mse is None else saved_mse - witness.mean_squared_bpb
                records.append(
                    {
                        "outer_fold": outer,
                        "noise": seed,
                        "world": world,
                        "family": family,
                        "inner_fold": item["label"],
                        "training_n": len(local),
                        "saved_mse": saved_mse,
                        "true_head_mse": original_mse,
                        "profiled_witness_mse": witness.mean_squared_bpb,
                        "witness_floor": witness.floor,
                        "witness_scale": witness.scale,
                        "saved_minus_witness_mse": gap,
                        "witness_dominates_beyond_arithmetic_allowance": (
                            gap is not None and gap > NUMERICAL_MSE_ALLOWANCE
                        ),
                        "conditional_failed": selected is None,
                        "original_unresolved": payload["fit"]["unresolved"],
                        "conditional_path": str(path),
                        "conditional_sha256": item["sha256"],
                    }
                )
            fitted = read(folder / "fit.json")
            summaries.append(
                {
                    "outer_fold": outer,
                    "noise": seed,
                    "world": world,
                    "family": family,
                    "generating_profile_cv_mse": profile["inner_mse"],
                    "selected_cv_mse": fitted["inner_mse"],
                    "selected_mu": fitted["selected_candidate"]["mu"],
                    "selected_shape": fitted["selected_candidate"]["shape"],
                    "selected_floor": None if fitted["selected"] is None else fitted["selected"]["floor"],
                }
            )
    if len(records) != 54 or len(summaries) != 18:
        raise ValueError("Incomplete fixed witness population")
    result = {
        "scope": SCOPE,
        "registration_sha256": digest(OUTPUT / "registration.json"),
        "conditional_records": records,
        "contexts": summaries,
        "dominated_records": sum(row["witness_dominates_beyond_arithmetic_allowance"] for row in records),
        "failed_conditionals": sum(row["conditional_failed"] for row in records),
        "maximum_saved_minus_witness_mse": max(
            row["saved_minus_witness_mse"] for row in records if row["saved_mse"] is not None
        ),
        "scientific_promotion": False,
    }
    for name, text in (
        ("result_v1.json", json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"),
        ("conditional_witnesses_v1.csv", pd.DataFrame(records).to_csv(index=False)),
        ("contexts_v1.csv", pd.DataFrame(summaries).to_csv(index=False)),
    ):
        path = OUTPUT / name
        if path.exists() and path.read_text() != text:
            raise ValueError("Preserve changed witness output")
        path.write_text(text)
    print(
        json.dumps(
            {key: result[key] for key in ("dominated_records", "failed_conditionals", "maximum_saved_minus_witness_mse")}
        )
    )


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("This fixed diagnostic takes no command-line options")
    run()
