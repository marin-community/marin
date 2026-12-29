# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy"]
# ///
"""Separate conditional coefficient and floor-scale error on frozen inner blocks.

Uses the TP056 fixed population and existing synthetic outer-training labels.
Oracle amplitudes are a diagnostic, not an admissible fitted procedure. No new
nonlinear fit, temporal integration, outer-held query, or empirical outcome.
"""

from __future__ import annotations

import gzip
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_tpp40_feasible_response_witness_20261028 as prior,
)

OUTPUT = prior.PARENT / "inner_response_transport"
SCOPE = "tp057_all54_inner_blocks_oracle_amplitude_transport"
ARMS = ("generating_teacher", "oracle_amplitudes_profiled", "generating_cell_fitted", "cv_selected_profile")
CONTRACT = {
    "candidate_id": "TP40-057",
    "scope": SCOPE,
    "population": "Exact TP056 18 contexts and54 inner blocks; no outcome-selected subset",
    "arms": list(ARMS),
    "oracle_amplitudes": prior.AMPLITUDES.tolist(),
    "oracle_arm_floor_scale": "Reuse TP056 training-only algebraic solution; audit with scipy two-column NNLS",
    "information": "Frozen synthetic outer-training labels and cached features only",
    "metrics": ["training_mse", "held_inner_mse", "held_inner_bias", "held_inner_sse_fraction"],
    "parameters": (
        "Report floor, canonical log intercept and four amplitudes without comparing parameter distance as a gate"
    ),
    "new_nonlinear_fits": False,
    "new_integrations": False,
    "outer_held_queries": False,
    "scientific_promotion": False,
}


def mse(residual: np.ndarray) -> float:
    return prior.h.rms(residual) ** 2


def oracle_prediction(matrix: np.ndarray, floor: float, scale: float, normalization: float) -> np.ndarray:
    """Evaluate a training-normalized fixed-amplitude head on a new block."""
    if scale == 0:
        return np.full(len(matrix), floor)
    return floor + np.exp(math.log(scale) + matrix @ prior.AMPLITUDES - normalization)


def source_paths() -> set[Path]:
    return {
        Path(__file__),
        Path(__file__).with_name("test_tpp40_inner_response_transport_20261028.py"),
        Path(prior.__file__),
        prior.HELPER,
        OUTPUT / "proposal_v1.md",
    }


def input_paths() -> set[Path]:
    return prior.input_paths() | {
        prior.OUTPUT / name
        for name in ("registration.json", "execution_approval.json", "result_v1.json", "conditional_witnesses_v1.csv")
    }


def main() -> None:
    registration = prior.read(OUTPUT / "registration.json")
    assert registration["contract"] == CONTRACT and registration["status"] == "registered"
    for field, paths in (("source_hashes", source_paths()), ("input_hashes", input_paths())):
        assert set(registration[field]) == {str(p.resolve()) for p in paths}
        for filename, digest in registration[field].items():
            assert prior.digest(Path(filename)) == digest, filename
    approval = prior.read(OUTPUT / "execution_approval.json")
    assert approval["registration_sha256"] == prior.digest(OUTPUT / "registration.json")
    assert approval["scope"] == SCOPE
    witnesses = prior.read(prior.OUTPUT / "result_v1.json")["conditional_records"]
    assert len(witnesses) == 54
    witness_index = {(r["outer_fold"], r["noise"], r["world"], r["inner_fold"]): r for r in witnesses}
    assert len(witness_index) == 54
    metadata = prior.read(prior.h.DATA / "metadata.json")
    rows = pd.read_csv(prior.h.DATA / "rows.csv", keep_default_na=False)
    folds = pd.read_csv(prior.h.DATA / "folds.csv")
    lookup = {r: i for i, r in enumerate(rows.row_id)}
    with np.load(prior.h.DATA / "policies.npz", allow_pickle=False) as archive:
        first, last = archive["phase0_epochs"].copy(), archive["phase1_epochs"].copy()
        total_scales = archive["c0"] + archive["c1"]
    records, predictions, parameters, audits = [], [], [], []
    cache = prior.LEGACY / "known_floor_all_folds/features.sqlite"
    with closing(sqlite3.connect(f"file:{cache}?mode=ro&immutable=1", uri=True)) as connection:
        contexts = {}
        for key, encoded in connection.execute("SELECT key,identity FROM contexts"):
            value = json.loads(encoded)
            assert prior.h.key(value) == key
            contexts[value["config"]["clock"], value["rate"], value["power"], value["mu"]] = key
        for outer, seed, world, family, mu, folder in prior.contexts():
            part = folds[(folds["repeat"] == 0) & (folds.outer_fold == outer) & (folds.role == "train")]
            train = np.array([lookup[r] for r in part.row_id], int)
            labels = part.inner_fold.to_numpy(int)
            assert not rows.iloc[train].tied.any()
            initialization = prior.read(
                prior.LEGACY / f"response_profile/cells/outer{outer}" / seed / world / "initialization/starts.json"
            )
            assert initialization["train_indices"] == train.tolist()
            observed = np.asarray(initialization["observed"])
            profile = prior.generating_profile(folder, mu)
            fitted = prior.read(folder / "fit.json")
            matrix = prior.h.design(connection, contexts, first[train], last[train], profile["spec"], metadata["alpha"])
            aggregate_code = (first[train, 1] + last[train, 1]) / total_scales[1]
            for item in profile["conditional_records"]:
                label = item["label"]
                local, held = np.flatnonzero(labels != label), np.flatnonzero(labels == label)
                assert item["train_indices"] == local.tolist() and item["held_indices"] == held.tolist()
                payload = json.loads(gzip.decompress(Path(item["path"]).read_bytes()))
                assert prior.digest(Path(item["path"])) == item["sha256"]
                x, y = matrix[local], observed[local]
                assert payload["header"]["input_sha256"] == prior.h.key({"matrix": x.tolist(), "observed": y.tolist()})
                saved = payload["fit"]["selected"]
                witness = witness_index[outer, seed, world, label]
                assert saved is not None and not witness["conditional_failed"]
                normalization = float(np.max(x @ prior.AMPLITUDES))
                feature = np.exp(x @ prior.AMPLITUDES - normalization)
                independent_coefficients, _ = nnls(np.column_stack((np.ones(len(x)), feature)), y)
                independent_mse = mse(np.column_stack((np.ones(len(x)), feature)) @ independent_coefficients - y)
                assert math.isclose(independent_mse, witness["profiled_witness_mse"], rel_tol=2e-10, abs_tol=2e-14)
                oracle_all = oracle_prediction(matrix, witness["witness_floor"], witness["witness_scale"], normalization)
                assert math.isclose(
                    mse(oracle_all[local] - y), witness["profiled_witness_mse"], rel_tol=2e-10, abs_tol=2e-14
                )
                predictions_by_arm = {
                    "generating_teacher": 0.6 + np.exp(1 + matrix @ prior.AMPLITUDES),
                    "oracle_amplitudes_profiled": oracle_all,
                    "generating_cell_fitted": prior.h.prediction(matrix, saved),
                    "cv_selected_profile": np.asarray(fitted["inner_predictions"]),
                }
                identity = {"outer_fold": outer, "noise": seed, "world": world, "family": family, "inner_fold": label}
                for arm, values in predictions_by_arm.items():
                    residual = values[held] - observed[held]
                    records.append(
                        identity
                        | {
                            "arm": arm,
                            "training_n": len(local),
                            "held_inner_n": len(held),
                            "held_inner_weight": len(held) / len(train),
                            "held_inner_mse": mse(residual),
                            "held_inner_bias": float(residual.mean()),
                            "held_inner_sse": float(residual @ residual),
                            "training_mse": None if arm == "cv_selected_profile" else mse(values[local] - y),
                            "training_code_min": float(aggregate_code[local].min()),
                            "training_code_max": float(aggregate_code[local].max()),
                            "held_code_min": float(aggregate_code[held].min()),
                            "held_code_max": float(aggregate_code[held].max()),
                        }
                    )
                    predictions.extend(
                        identity
                        | {
                            "arm": arm,
                            "row_id": rows.iloc[train[i]].row_id,
                            "observed": observed[i],
                            "predicted": values[i],
                        }
                        for i in held
                    )
                parameters.append(
                    identity
                    | {
                        "floor": saved["floor"],
                        "canonical_intercept": (
                            None if saved["scale"] == 0 else math.log(saved["scale"]) - saved["normalization"]
                        ),
                        **dict(
                            zip(
                                ("benefit_web", "benefit_code", "harm_web", "harm_code"),
                                saved["amplitudes"],
                                strict=True,
                            )
                        ),
                        "oracle_amplitude_floor": witness["witness_floor"],
                        "oracle_amplitude_intercept": (
                            None if witness["witness_scale"] == 0 else math.log(witness["witness_scale"]) - normalization
                        ),
                        "unresolved": payload["fit"]["unresolved"],
                    }
                )
                audits.append(
                    identity | {"independent_mse": independent_mse, "witness_mse": witness["profiled_witness_mse"]}
                )
    assert len(records) == 216 and len(parameters) == len(audits) == 54
    blocks = pd.DataFrame(records)
    keys = ["outer_fold", "noise", "world", "family", "arm"]
    blocks["held_inner_sse_fraction"] = blocks.held_inner_sse / blocks.groupby(keys).held_inner_sse.transform("sum")
    pooled = blocks.groupby(keys, as_index=False).agg(
        held_inner_n=("held_inner_n", "sum"), held_inner_sse=("held_inner_sse", "sum")
    )
    pooled["held_inner_mse"] = pooled.held_inner_sse / pooled.held_inner_n
    assert len(pooled) == 72
    outputs = {
        "blocks_v1.csv": blocks.to_csv(index=False),
        "pooled_v1.csv": pooled.to_csv(index=False),
        "parameters_v1.csv": pd.DataFrame(parameters).to_csv(index=False),
        "held_inner_predictions_v1.csv": pd.DataFrame(predictions).to_csv(index=False),
        "linear_profile_audit_v1.json": json.dumps({"passed": True, "records": audits}, indent=2, sort_keys=True) + "\n",
    }
    for name, content in outputs.items():
        path = OUTPUT / name
        if path.exists() and path.read_text() != content:
            raise ValueError("Preserve versioned results: " + name)
        path.write_text(content)
    result = {
        "registration_sha256": prior.digest(OUTPUT / "registration.json"),
        "blocks": len(blocks),
        "contexts_and_arms": len(pooled),
        "prediction_rows": len(predictions),
        "linear_profiles_audited": len(audits),
        "maximum_witness_mse_discrepancy": max(abs(r["independent_mse"] - r["witness_mse"]) for r in audits),
        "files": {name: prior.digest(OUTPUT / name) for name in outputs},
        "scientific_promotion": False,
    }
    path = OUTPUT / "complete_v1.json"
    content = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != content:
        raise ValueError("Preserve completed version")
    path.write_text(content)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
