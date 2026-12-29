# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP065: whole-search parallel-memory recovery on a fixed synthetic stress fold."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import prepare_starcoder_parallel_retention_20261028 as bank
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    run_tpp40_acquisition_retention_oracle_20261015 as oracle,
)

model, prior = bank.model, bank.prior
ROOT = bank.ROOT.parent / "parallel_retention_synthetic"
SCOPE = "tp065_outer4_clean_and_seed17_six_worlds_native_and_known_floor"
STRENGTHS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
MODES = tuple((mu,) for mu in STRENGTHS) + tuple(itertools.combinations(STRENGTHS, 2))
CLOCKS = ("equal_group", "global_pool")
KINETIC_FAMILIES = ("one", "zero_plus", "positive_two", "two")
FAMILIES = ("static", *(f"{clock}_{kind}" for clock in CLOCKS for kind in KINETIC_FAMILIES))
WORLDS: tuple[dict[str, Any], ...] = (
    {"name": "native_null", "kind": "native", "clock": None, "modes": [0.0]},
    {"name": "heterogeneous_null", "kind": "heterogeneous", "clock": None, "modes": [0.0]},
    {"name": "equal_one", "kind": "temporal", "clock": "equal_group", "modes": [3.0]},
    {"name": "equal_two", "kind": "temporal", "clock": "equal_group", "modes": [0.3, 3.0]},
    {"name": "pool_one", "kind": "temporal", "clock": "global_pool", "modes": [3.0]},
    {"name": "pool_two", "kind": "temporal", "clock": "global_pool", "modes": [0.3, 3.0]},
)
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-065",
    "scope": SCOPE,
    "worlds": WORLDS,
    "teacher_shape": oracle.SHAPE,
    "teacher_floor": 0.6,
    "teacher_intercept": 1.0,
    "one_mode_coefficients": [1.0, 3.0, 0.1, 0.1],
    "two_mode_coefficients": [0.9, 0.3, 0.1, 2.7, 0.1, 0.1],
    "two_mode_tied_coefficients": [1.0, 3.0, 0.1, 0.1],
    "noise": {"clean": 0.0, "20261017": 0.003},
    "noise_pairing": "One saved full vector reused across teachers; training entries only enter fitting",
    "outer_fold": 4,
    "inner_folds": 3,
    "floor_arms": ["native", "known"],
    "native_floor": "Training-median gamma[1,6], provisional2.5, flat1.5; full native response family",
    "known_floor": "Oracle absolute0.6; diagnostic only, not deployable",
    "feature_menu": "All168 native shapes; all7 single strengths and21 distinct pairs, including zero",
    "families": FAMILIES,
    "amplitude_ablation": "Zero-plus and positive-two subsets each retain every one-mode candidate",
    "penalty": "Ridge on summed benefit amplitudes per bucket and physical-harm amplitudes; native ridge grid",
    "selection": (
        "Shape/strength/ridge at provisional gamma; refine floor at winner only, exactly native two-stage order"
    ),
    "contexts": 24,
    "heads": 216,
    "held_access": "Score after all24 context completion receipts exist; fit loads training-only JSON",
    "primary_diagnostics": "Held response and matched gain errors, null false gain, menu regret and optimism",
    "reference_gain_rmse_budget_bpb": 0.001,
    "qualification": "Targeted development stress only; no all-fold, empirical, or optimizer qualification",
    "prior_failures": "All previous floor, amplitude, prediction and selection failures remain binding",
    "scientific_promotion": False,
    "raw_optimization": False,
    "deadline": "17:59:30 UTC 28 October 2026; four GiB free; at most four local workers",
}


def sources() -> set[Path]:
    return bank.sources() | {
        Path(__file__),
        Path(oracle.__file__),
        Path(oracle.geometry.__file__),
        Path(oracle.benchmark.__file__),
        Path(__file__).with_name("test_starcoder_parallel_retention_synthetic_20261028.py"),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    return bank.inputs() | {
        bank.ROOT / "registration.json",
        bank.ROOT / "complete.json",
        bank.ROOT / "features.npz",
        bank.ROOT / "contexts.json",
        bank.ROOT / "audit_report_v1.json",
    }


def registered() -> str:
    registration = prior.prior.read(ROOT / "registration.json")
    assert registration["status"] == "registered" and registration["contract"] == json.loads(json.dumps(CONTRACT))
    assert registration["environment"] == oracle.benchmark.environment_identity()
    for field, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(registration[field]) == {str(p.resolve()) for p in paths}
        for filename, expected in registration[field].items():
            assert prior.digest(Path(filename)) == expected
    identity = prior.digest(ROOT / "registration.json")
    assert prior.prior.read(ROOT / "execution_approval.json") == {"scope": SCOPE, "registration_sha256": identity}
    return identity


def contexts() -> list[tuple[str, str, str]]:
    return [
        (world["name"], noise, floor) for world in WORLDS for noise in CONTRACT["noise"] for floor in ("native", "known")
    ]


def folder(context: tuple[str, str, str]) -> Path:
    world, noise, floor = context
    return ROOT / "cells" / world / noise / floor


@lru_cache(maxsize=1)
def features() -> tuple[Any, pd.DataFrame, dict]:
    data, folds = oracle.inputs()
    complete = prior.prior.read(bank.ROOT / "complete.json")
    for name, expected in complete["files"].items():
        assert prior.digest(bank.ROOT / name) == expected
    states = {}
    with np.load(bank.ROOT / "features.npz", allow_pickle=False) as archive:
        for spec in prior.prior.read(bank.ROOT / "contexts.json"):
            states[spec["clock"], spec["rate"], spec["power"], spec["mu"]] = archive[spec["key"]]
    return data, folds, states


def matrix(clock: str, shape: dict, modes: tuple[float, ...], tied: bool = False) -> np.ndarray:
    data, _, states = features()
    total = data.early + data.late
    native = model.mariner.design_matrix(total, shape)
    benefits = [-native[:, :2] if tied or mu == 0 else states[clock, shape["rate"], shape["power"], mu] for mu in modes]
    return model.design_matrix(np.stack(benefits), native[:, 2:])


def family_profile(candidates: tuple[model.Candidate, ...], profile: list[dict], kind: str) -> list[dict]:
    """Keep the registered nested subset without changing candidate indices."""
    kept = []
    for record in profile:
        modes = candidates[record["candidate_index"]].modes
        if kind == "static":
            include = modes == (0.0,)
        elif kind == "one":
            include = len(modes) == 1
        elif kind == "zero_plus":
            include = len(modes) == 1 or 0.0 in modes
        elif kind == "positive_two":
            include = len(modes) == 1 or 0.0 not in modes
        elif kind == "two":
            include = True
        else:
            raise ValueError(f"Unknown registered family: {kind}")
        if include:
            kept.append(record)
    return kept


def winner_profile_error(
    candidates: tuple[model.Candidate, ...],
    profile: list[dict],
    response: np.ndarray,
    splits: tuple,
    known_floor: float | None,
) -> float:
    best = min(
        (record for record in profile if record["rmse"] is not None),
        key=lambda record: (record["rmse"], record["candidate_index"], record["ridge_index"]),
    )
    candidate = candidates[best["candidate_index"]]
    predicted = model.inner_prediction(
        candidate.matrix,
        response,
        splits,
        best["ridge"],
        model.amplitude_penalty(2, len(candidate.modes)),
        model.mariner.KAPPA_PROVISIONAL,
        known_floor,
    )
    actual = model.response_rmse(predicted, response)
    error = abs(actual - best["rmse"])
    if not math.isfinite(actual) or error > 2e-12 * max(1, abs(actual)):
        raise ValueError("Saved profile winner does not reproduce its provisional inner score")
    return error


def prepare() -> None:
    identity = registered()
    if (ROOT / "prepared/complete.json").exists():
        complete = prior.prior.read(ROOT / "prepared/complete.json")
        assert complete["identity"] == identity
        for name, expected in complete["files"].items():
            assert prior.digest(ROOT / "prepared" / name) == expected
        return
    data, folds, _ = features()
    split = oracle.split_indices(data.rows, folds, 4)
    noise_vector = np.random.default_rng(20261017).normal(0, 0.003, len(data.rows))
    for world in WORLDS:
        name = world["name"]
        if world["kind"] == "heterogeneous":
            truth, _ = oracle.truth_values(data.early, data.late, data.alpha, data.total_scales, world, None)
            tied_truth = truth.copy()
        else:
            coefficients = np.asarray(
                CONTRACT["two_mode_coefficients"] if len(world["modes"]) == 2 else CONTRACT["one_mode_coefficients"]
            )
            clock = world["clock"] or CLOCKS[0]
            truth = 0.6 + np.exp(1.0 + matrix(clock, oracle.SHAPE, tuple(world["modes"])) @ coefficients)
            tied_truth = 0.6 + np.exp(1.0 + matrix(clock, oracle.SHAPE, tuple(world["modes"]), True) @ coefficients)
        target_folder = ROOT / "prepared" / name
        target_folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target_folder / "truth.npz", truth=truth, tied_truth=tied_truth, noise=noise_vector)
        for noise in CONTRACT["noise"]:
            train = split["train"]
            observed = truth[train] + (0 if noise == "clean" else noise_vector[train])
            feasibility = {"full": oracle.floor_feasibility(observed, 0.6)}
            for index, (inner_train, _) in enumerate(model.temporal.inner_splits(split["inner"])):
                feasibility[f"inner{index}"] = oracle.floor_feasibility(observed[inner_train], 0.6)
            prior.save(
                target_folder / f"training_{noise}.json",
                {
                    "identity": identity,
                    "train_indices": train.tolist(),
                    "inner_labels": split["inner"].tolist(),
                    "observed": observed.tolist(),
                    "floor_feasibility": feasibility,
                },
            )
    paths = [p for p in (ROOT / "prepared").rglob("*") if p.is_file()]
    prior.save(
        ROOT / "prepared/complete.json",
        {"identity": identity, "files": {str(p.relative_to(ROOT / "prepared")): prior.digest(p) for p in paths}},
    )


def fit_context(context: tuple[str, str, str]) -> None:
    identity = registered()
    world, noise, floor_arm = context
    output = folder(context)
    if (output / "complete.json").exists():
        receipt = prior.prior.read(output / "complete.json")
        assert receipt["identity"] == identity
        for name, expected in receipt["files"].items():
            assert prior.digest(output / name) == expected
        return
    prior.resource_guard()
    name = f"{world}/training_{noise}.json"
    complete = prior.prior.read(ROOT / "prepared/complete.json")
    assert complete["identity"] == identity and prior.digest(ROOT / "prepared" / name) == complete["files"][name]
    training = prior.prior.read(ROOT / "prepared" / name)
    train, response = np.asarray(training["train_indices"], int), np.asarray(training["observed"], float)
    splits = tuple(model.temporal.inner_splits(np.asarray(training["inner_labels"], int)))
    known_floor = 0.6 if floor_arm == "known" else None
    output.mkdir(parents=True, exist_ok=True)
    fits = {}
    native_profile = None
    with threadpool_limits(limits=1):
        for clock in CLOCKS:
            candidates, profile = [], []
            for mode_index, modes in enumerate(MODES):
                prior.resource_guard()
                block = output / "profile" / clock / f"modes{mode_index:02d}.json"
                begin = len(candidates)
                for shape_index, shape in enumerate(model.mariner.SHAPES):
                    candidates.append(
                        model.Candidate(
                            f"m{mode_index:02d}_s{shape_index:03d}",
                            modes,
                            dict(shape),
                            matrix(clock, shape, modes)[train],
                        )
                    )
                if block.exists():
                    saved = prior.prior.read(block)
                    assert saved["identity"] == identity and saved["begin"] == begin and saved["modes"] == list(modes)
                    profile.extend(saved["profile"])
                    continue
                records = []
                if mode_index == 0 and native_profile is not None:
                    records = native_profile
                else:
                    penalty = model.amplitude_penalty(2, len(modes))
                    for index in range(begin, len(candidates)):
                        for ridge_index, ridge in enumerate(model.mariner.RIDGE_GRID):
                            failure = None
                            try:
                                predicted = model.inner_prediction(
                                    candidates[index].matrix,
                                    response,
                                    splits,
                                    ridge,
                                    penalty,
                                    model.mariner.KAPPA_PROVISIONAL,
                                    known_floor,
                                )
                                score = model.response_rmse(predicted, response)
                            except RuntimeError as error:
                                failure, score = str(error), float("inf")
                            records.append(
                                {
                                    "candidate_index": index,
                                    "ridge_index": ridge_index,
                                    "ridge": ridge,
                                    "rmse": score if math.isfinite(score) else None,
                                    "failure": failure,
                                }
                            )
                prior.save(block, {"identity": identity, "begin": begin, "modes": list(modes), "profile": records})
                profile.extend(records)
                if mode_index == 0:
                    native_profile = records
            candidate_tuple = tuple(candidates)
            selections = [(f"{clock}_{kind}", kind) for kind in KINETIC_FAMILIES]
            if clock == CLOCKS[0]:
                selections.insert(0, ("static", "static"))
            for family, kind in selections:
                used_profile = family_profile(candidate_tuple, profile, kind)
                replay_error = winner_profile_error(candidate_tuple, used_profile, response, splits, known_floor)
                fit, refinement = model.select_from_profile(
                    candidate_tuple, used_profile, response, splits, 2, 2, known_floor
                )
                value = fit.to_json() | {
                    "identity": identity,
                    "clock": clock,
                    "family": family,
                    "floor_arm": floor_arm,
                    "refinement": refinement,
                    "provisional_score_replay_error": replay_error,
                    "nonfinite_candidates": sum(record["rmse"] is None for record in used_profile),
                    "failed_nnls_candidates": sum(record["failure"] is not None for record in used_profile),
                }
                if known_floor is not None:
                    value["gamma"] = None
                prior.save(output / f"{family}.json", value)
                fits[family] = value
    assert len(fits) == len(FAMILIES)
    prior.save(
        output / "complete.json",
        {"identity": identity, "files": {f"{name}.json": prior.digest(output / f"{name}.json") for name in fits}},
    )


def fit(workers: int) -> None:
    identity = registered()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(fit_context, contexts(), chunksize=1):
            pass
    prior.save(ROOT / "fits_complete.json", {"identity": identity, "contexts": 24, "heads": 216})


def score() -> None:
    identity = registered()
    assert prior.prior.read(ROOT / "fits_complete.json") == {"identity": identity, "contexts": 24, "heads": 216}
    for context in contexts():
        receipt = prior.prior.read(folder(context) / "complete.json")
        assert receipt["identity"] == identity
        for name, expected in receipt["files"].items():
            assert prior.digest(folder(context) / name) == expected
    prepared = prior.prior.read(ROOT / "prepared/complete.json")
    assert prepared["identity"] == identity
    for name, expected in prepared["files"].items():
        assert prior.digest(ROOT / "prepared" / name) == expected
    data, folds, _ = features()
    split = oracle.split_indices(data.rows, folds, 4)
    held = np.concatenate((split["test"], split["tied_test"]))
    records, predictions = [], []
    for context in contexts():
        world, noise, floor = context
        with np.load(ROOT / "prepared" / world / "truth.npz", allow_pickle=False) as archive:
            truth, tied_truth = archive["truth"], archive["tied_truth"]
        for family in CONTRACT["families"]:
            saved = prior.prior.read(folder(context) / f"{family}.json")
            h = saved["head"]
            head = model.mariner.Head(h["intercept"], np.asarray(h["coefficients"]), h["floor"])
            actual = model.predict_unclipped(head, matrix(saved["clock"], saved["shape"], tuple(saved["modes"])))
            tied = model.predict_unclipped(head, matrix(saved["clock"], saved["shape"], tuple(saved["modes"]), True))
            gain, true_gain = tied - actual, tied_truth - truth
            selection = min(held, key=lambda i: (actual[i], data.rows.iloc[i].policy_id))
            finite = bool(np.isfinite(actual).all() and np.isfinite(tied).all())
            records.append(
                {
                    "world": world,
                    "noise": noise,
                    "floor_arm": floor,
                    "family": family,
                    "finite": finite,
                    "response_rmse": model.response_rmse(actual[held], truth[held]),
                    "tied_row_rmse": model.response_rmse(actual[split["tied_test"]], truth[split["tied_test"]]),
                    "counterfactual_tied_rmse": model.response_rmse(tied[held], tied_truth[held]),
                    "held_truth_below_fitted_floor": int(np.sum(truth[held] < head.floor)),
                    "tied_truth_below_fitted_floor": int(np.sum(tied_truth[held] < head.floor)),
                    "gain_rmse": model.response_rmse(gain[held], true_gain[held]),
                    "gain_bias": float(np.mean(gain[held] - true_gain[held])),
                    "maximum_predicted_gain": float(np.max(gain[held])),
                    "true_maximum_gain": float(np.max(true_gain[held])),
                    "regret": float(truth[selection] - np.min(truth[held])),
                    "optimism": float(truth[selection] - actual[selection]),
                    "selected_row": data.rows.iloc[selection].row_id,
                    "selected_floor": head.floor,
                    "gamma": saved["gamma"],
                    "modes": saved["modes"],
                    "ridge": saved["ridge"],
                    "inner_rmse": saved["inner_rmse"],
                    "nonfinite_candidates": saved["nonfinite_candidates"],
                    "refinement_success": saved["refinement_success"],
                }
            )
            for index in held:
                predictions.append(
                    {
                        "world": world,
                        "noise": noise,
                        "floor_arm": floor,
                        "family": family,
                        "row_id": data.rows.iloc[index].row_id,
                        "tied": bool(data.rows.iloc[index].tied),
                        "observed_truth": truth[index],
                        "predicted": actual[index],
                        "true_matched_gain": true_gain[index],
                        "predicted_matched_gain": gain[index],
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
    parser.add_argument("stage", choices=("prepare", "fit", "score"))
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.workers not in range(1, 5):
        raise ValueError("Use one to four local workers")
    if arguments.stage == "prepare":
        prepare()
    elif arguments.stage == "fit":
        fit(arguments.workers)
    else:
        score()
