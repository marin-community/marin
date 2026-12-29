# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""Author replay of forty completed known-floor heads, without scientific imports.

Recomputes selected NNLS systems and scores only. Exhaustive candidate profiles
are checked structurally; their unselected numerical solves are not repeated.
No scientific selection, integration, new policy optimization, or actual labels.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import sqlite3
import sys
import traceback
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
STAGE1 = PARENT / "stage1"
EXTENSION = PARENT / "oracle_extension"
DATA = PARENT.parent / "two_phase_benchmark_20260921/v3/prepared/starcoder_wsd80_dense"
REGISTRATION_SHA = "c57d2b55f6c42fd310cd38cfbef7801dd56d6548329c26e546889fcf952d4149"
IDENTITY_SHA = "73955ef0862160c5062953f15d1c7de6d99585734bab484128b267d97341b66e"
STATUS = "known_floor_diagnostic_not_method"
CLOCKS = ("equal_group", "global_pool")
NOISES = ("clean", "20261015", "20261016", "20261017")
STRENGTHS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
RIDGES = (0.0, 0.001, 0.01, 0.1, 1.0)
SHAPES = [
    {"rate": rate, "power": power, "threshold": float(threshold)}
    for rate in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
    for power in (0.3, 0.5, 0.7, 1.0)
    for threshold in range(1, 7)
]
TRUTH_SHAPE = {"rate": 0.25, "power": 0.7, "threshold": 3.0}
ROW_COLUMNS = ("row_id", "policy_id", "group_id", "source", "region", "tied")
FOLD_COLUMNS = ("panel", "repeat", "outer_fold", "row_id", "role", "inner_fold")
POLICY_KEYS = {"phase0", "phase1", "phase0_epochs", "phase1_epochs", "c0", "c1"}


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Checks:
    """Record numerical discrepancies without suppressing a failed audit."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.maximum: dict[str, float] = {}
        self.files: dict[str, str] = {}

    def exact(self, actual: Any, expected: Any, name: str) -> None:
        self.counts[name] = self.counts.get(name, 0) + 1
        if actual != expected:
            raise AssertionError(f"{name}: {actual!r} != {expected!r}")

    def numeric(self, actual: Any, expected: Any, name: str, tolerance: float = 1e-10) -> None:
        actual, expected = np.asarray(actual, float), np.asarray(expected, float)
        self.exact(actual.shape, expected.shape, f"{name}_shape")
        difference = float(np.max(abs(actual - expected), initial=0))
        self.maximum[name] = max(self.maximum.get(name, 0), difference)
        self.counts[name] = self.counts.get(name, 0) + actual.size
        if not np.isfinite(actual).all() or not np.isfinite(expected).all() or difference > tolerance:
            raise AssertionError(f"{name}: maximum difference {difference}, tolerance {tolerance}")

    def hashed(self, path: Path, expected: str) -> None:
        actual = digest(path)
        self.exact(actual, expected, "sha256")
        self.files[str(path)] = actual

    def receipt(self, folder: Path, identity: dict[str, Any]) -> dict[str, Any]:
        path = folder / "complete.json"
        receipt = read(path)
        self.files[str(path)] = digest(path)
        self.exact(receipt["identity"], identity, "receipt_identity")
        for name, sha in receipt["files"].items():
            self.hashed(folder / name, sha)
        for name, sha in receipt["dependencies"].items():
            self.hashed(Path(name), sha)
        return receipt


def provenance(check: Checks) -> tuple[dict[str, Any], dict[str, Any]]:
    check.hashed(ROOT / "registration.json", REGISTRATION_SHA)
    check.hashed(ROOT / "execution_identity.json", IDENTITY_SHA)
    registration, identity = read(ROOT / "registration.json"), read(ROOT / "execution_identity.json")
    check.exact(
        identity,
        {name: registration[name] for name in ("source_hashes", "input_hashes", "environment", "stage1_prerequisite")}
        | {"registration_sha256": REGISTRATION_SHA},
        "identity_contract",
    )
    environment = {"python": sys.version} | {
        name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl")
    }
    check.exact(environment, registration["environment"], "runtime")
    for name in ("source_hashes", "input_hashes"):
        for path, sha in registration[name].items():
            check.hashed(Path(path), sha)
    approval = read(ROOT / "execution_approval.json")
    for name, expected in {
        "scope": registration["scope"],
        "registration_sha256": REGISTRATION_SHA,
        "execution_identity_sha256": IDENTITY_SHA,
    }.items():
        check.exact(approval[name], expected, "approval")
    seal = read(STAGE1 / "result_manifest.json")
    for name, item in seal["files"].items():
        check.hashed(STAGE1 / name, item["sha256"])
    check.exact(seal["learned_stage_ready"], False, "prior_floor_failure_preserved")
    check.exact(
        read(STAGE1 / "prepared/preflight.json")["learned_floor_domain_ready"], False, "prior_floor_failure_preserved"
    )
    preflight = read(STAGE1 / "prepared/preflight.json")
    check.exact(sum(not item["gamma_feasible"] for item in preflight["floor_checks"]), 137, "prior_gamma_failure_count")
    check.receipt(ROOT, identity)
    check.exact(len(list((ROOT / "cells").glob("*/*/*/complete.json"))), 40, "completed_head_count")
    check.exact(list((ROOT / "cells").glob("*/*/*/numerical_failure.json")), [], "numerical_failures")
    return registration, identity


def geometry(check: Checks) -> dict[str, Any]:
    meta = read(DATA / "metadata.json")
    check.exact(meta["buckets"], ["nemotron_full", "starcoder"], "bucket_order")
    with np.load(DATA / "policies.npz", allow_pickle=False) as archive:
        check.exact(set(archive.files), POLICY_KEYS, "policy_only_archive")
        arrays = {name: archive[name].copy() for name in POLICY_KEYS}
    rows = pd.read_csv(DATA / "rows.csv", usecols=list(ROW_COLUMNS))
    folds = pd.read_csv(DATA / "folds.csv", usecols=list(FOLD_COLUMNS))
    part = folds.loc[(folds.repeat == 0) & (folds.outer_fold == 0)]
    lookup = {name: index for index, name in enumerate(rows.row_id)}
    split = {
        role: np.array([lookup[name] for name in part.loc[part.role == role, "row_id"]], int)
        for role in ("train", "test", "tied_test")
    }
    labels = part.loc[part.role == "train", "inner_fold"].to_numpy(int)
    check.exact(set(labels), {0, 1, 2}, "inner_label_scope")
    check.exact(tuple(map(len, split.values())), (291, 35, 3), "split_counts")
    check.exact(bool(rows.iloc[split["train"]].tied.any()), False, "tied_training_exclusion")
    check.exact(
        set(rows.iloc[split["train"]].group_id) & set(rows.iloc[split["test"]].group_id), set(), "outer_group_split"
    )
    for label in range(3):
        check.exact(
            set(rows.iloc[split["train"][labels == label]].group_id)
            & set(rows.iloc[split["train"][labels != label]].group_id),
            set(),
            "inner_group_split",
        )
    first, last = arrays["phase0_epochs"], arrays["phase1_epochs"]
    alpha, scales = float(meta["alpha"]), arrays["c0"] + arrays["c1"]
    total = first[split["test"]] + last[split["test"]]
    q0 = np.vstack((first[split["test"]], alpha * total, first[split["tied_test"]]))
    q1 = np.vstack((last[split["test"]], (1 - alpha) * total, last[split["tied_test"]]))
    indices = np.r_[split["test"], split["test"], split["tied_test"]]
    query = pd.DataFrame(
        {
            "role": ["asymmetric"] * 35 + ["matched_tied"] * 35 + ["actual_tied"] * 3,
            "source_index": indices,
            "row_id": rows.iloc[indices].row_id.to_numpy(),
        }
    )
    return {
        "first": first,
        "last": last,
        "alpha": alpha,
        "scales": scales,
        "split": split,
        "labels": labels,
        "query0": q0,
        "query1": q1,
        "query": query,
    }


def native_tied(first: np.ndarray, last: np.ndarray, alpha: float) -> bool:
    total = first + last
    a = np.divide(first, total, out=np.full_like(total, alpha), where=total > 0)
    b = np.divide(last, total, out=np.full_like(total, 1 - alpha), where=total > 0)
    tolerance = 64 * np.finfo(float).eps
    return bool(np.all(abs(a - alpha) <= tolerance * alpha) and np.all(abs(b - 1 + alpha) <= tolerance * (1 - alpha)))


class Cache:
    """Read only already converged feature rows needed by selected candidates."""

    def __init__(
        self, connection: sqlite3.Connection, check: Checks, registration: dict[str, Any], data: dict[str, Any]
    ):
        self.connection, self.check = connection, check
        self.contexts: dict[tuple[str, float, float, float], str] = {}
        expected_runtime = {
            name: registration["environment"][name] for name in ("python", "numpy", "scipy", "threadpoolctl")
        }
        expected_runtime["sqlite"] = sqlite3.sqlite_version
        for context_key, body in connection.execute("SELECT key,identity FROM contexts"):
            value = json.loads(body)
            check.exact(key(value), context_key, "cache_context_hash")
            check.exact(value["runtime"], expected_runtime, "cache_runtime")
            config, scales = value["config"], data["scales"]
            clock = config["clock"]
            check.exact(clock in CLOCKS, True, "clock_scope")
            masses = np.full(2, 0.5) if clock == CLOCKS[0] else (1 / scales) / np.sum(1 / scales)
            check.exact(
                config,
                {
                    "clock": clock,
                    "scales": scales.tolist(),
                    "masses": masses.tolist(),
                    "groups": ["first", "second"],
                    "relative_tolerance": 1e-11,
                    "max_panels": 512,
                },
                "cache_config",
            )
            check.exact(value["alpha"], data["alpha"], "cache_alpha")
            for path, sha in value["sources"].items():
                check.exact(sha, registration["source_hashes"][path], "cache_source")
            check.exact(
                value["rate"] in {item["rate"] for item in SHAPES}
                and value["power"] in {item["power"] for item in SHAPES}
                and value["mu"] in STRENGTHS,
                True,
                "cache_shape_strength_scope",
            )
            lookup = (clock, value["rate"], value["power"], value["mu"])
            check.exact(lookup in self.contexts, False, "unique_context")
            self.contexts[lookup] = context_key
        failed = connection.execute(
            "SELECT COUNT(*) FROM features WHERE json_extract(response,'$.status') != 'complete'"
        ).fetchone()[0]
        check.exact(failed, 0, "cache_failure_preserved")

    def matrix(self, early: np.ndarray, late: np.ndarray, fit: dict[str, Any]) -> np.ndarray:
        shape, alpha = fit["shape"], fit["alpha"]
        rate, power, threshold = (shape[name] for name in ("rate", "power", "threshold"))
        mu, clock = fit["parameters"].get("mu", 0), fit["feature_config"]["clock"]
        benefits = []
        for first, last in zip(early, late, strict=True):
            native = -np.expm1(-((rate * (first + last)) ** power))
            if mu == 0 or native_tied(first, last, alpha):
                benefits.append(native)
                continue
            context = self.contexts[(clock, rate, power, mu)]
            request = {"early": first.tolist(), "late": last.tolist()}
            row = self.connection.execute(
                "SELECT request,response,response_sha256 FROM features WHERE context=? AND policy=?",
                (context, key(request)),
            ).fetchone()
            if row is None:
                raise ValueError("A selected nonnative feature is absent from the saved cache")
            request_text, response_text, sha = row
            self.check.exact(json.loads(request_text), request, "cached_policy")
            self.check.exact(hashlib.sha256(response_text.encode()).hexdigest(), sha, "cached_response_hash")
            response = json.loads(response_text)
            self.check.exact(response["status"], "complete", "selected_feature_status")
            self.check.exact(response["exact_native"], False, "selected_nonnative_branch")
            self.check.exact(response["relative_error_estimate"] <= 1e-11, True, "selected_feature_convergence")
            self.check.numeric(response["benefit"], -np.expm1(-np.asarray(response["hazard"])), "benefit_hazard", 2e-15)
            benefits.append(np.asarray(response["benefit"]))
        harm = np.logaddexp(0, np.log1p(early + late) - threshold) ** 2
        return np.column_stack((-np.asarray(benefits), harm))


def refit(matrix: np.ndarray, observed: np.ndarray, ridge: float) -> dict[str, Any]:
    """Direct centered augmented NNLS, independent of the native QR reduction."""
    target = np.log(np.maximum(observed - 0.6, 1e-9))
    mean_x, mean_y = matrix.mean(axis=0), float(target.mean())
    design, response = matrix - mean_x, target - mean_y
    if ridge > 0:
        design = np.vstack((design, math.sqrt(ridge) * np.eye(matrix.shape[1])))
        response = np.r_[response, np.zeros(matrix.shape[1])]
    coefficients, _ = nnls(design, response, maxiter=10000)
    return {"floor": 0.6, "intercept": mean_y - float(mean_x @ coefficients), "coefficients": coefficients.tolist()}


def predict(matrix: np.ndarray, head: dict[str, Any]) -> np.ndarray:
    return head["floor"] + np.exp(np.clip(head["intercept"] + matrix @ np.asarray(head["coefficients"]), -30, 30))


def scores(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    error, gain, true_gain = predicted - truth, predicted[35:70] - predicted[:35], truth[35:70] - truth[:35]
    return {
        "query_max_abs_error": float(np.max(abs(error))),
        "query_rmse": float(np.sqrt(np.mean(error**2))),
        "asymmetric_rmse": float(np.sqrt(np.mean(error[:35] ** 2))),
        "matched_tied_rmse": float(np.sqrt(np.mean(error[35:70] ** 2))),
        "actual_tied_rmse": float(np.sqrt(np.mean(error[70:] ** 2))),
        "gain_rmse": float(np.sqrt(np.mean((gain - true_gain) ** 2))),
        "true_gain_rms": float(np.sqrt(np.mean(true_gain**2))),
        "maximum_absolute_predicted_gain": float(np.max(abs(gain))),
    }


def profile(check: Checks, fit: dict[str, Any], native: dict[str, Any] | None) -> dict[str, Any]:
    space, trials = fit["search_space"], fit["selection_profile"]
    check.exact(space["shapes"], SHAPES, "full_shape_grid")
    check.exact(space["ridges"], list(RIDGES), "full_ridge_grid")
    parameters = [{}] if native is None else [{"mu": value} for value in STRENGTHS]
    check.exact(space["parameters"], parameters, "full_strength_grid")
    check.exact(
        (space["gammas"], space["refinement_results"], space["test_grid_override"]), ([], [], False), "no_floor_search"
    )
    expected = {
        (shape, strength, ridge) for shape in range(168) for strength in range(len(parameters)) for ridge in range(5)
    }
    seen: dict[tuple[int, int, int], Any] = {}
    for trial in trials:
        indices = tuple(trial[name] for name in ("shape_index", "parameter_index", "ridge_index"))
        check.exact(trial["gamma"], None, "known_floor_only")
        if indices in seen:
            check.exact(trial["inner_rmse"], seen[indices], "profile_cached_score")
        seen[indices] = trial["inner_rmse"]
    check.exact(set(seen), expected, "whole_profile_coverage")
    check.exact(space["unique_cv_evaluations"], len(expected), "unique_cv_count")
    check.exact(len(trials), len(expected) + int(native is not None), "trial_count")
    winner = min(
        range(len(trials)),
        key=lambda i: (
            math.inf if trials[i]["inner_rmse"] is None else trials[i]["inner_rmse"],
            trials[i]["parameter_index"],
            trials[i]["shape_index"],
            trials[i]["ridge_index"],
            i,
        ),
    )
    check.exact(space["selected_trial_index"], winner, "deterministic_profile_argmin")
    chosen = trials[winner]
    check.exact(fit["shape"], SHAPES[chosen["shape_index"]], "selected_shape")
    check.exact(fit["ridge"], RIDGES[chosen["ridge_index"]], "selected_ridge")
    check.exact(fit["parameters"], parameters[chosen["parameter_index"]], "selected_strength")
    check.exact(fit["inner_rmse"], chosen["inner_rmse"], "selected_cv_score")
    check.exact((fit["known_floor"], fit["head"]["floor"], fit["kappa"]), (0.6, 0.6, None), "known_floor_contract")
    retained = space["retained_matched_null"]
    if native is None:
        check.exact(retained, None, "native_no_retention")
    else:
        check.exact(trials[0]["stage"], "retained_matched_null", "native_retained_stage")
        check.exact(retained["shape_index"], SHAPES.index(native["shape"]), "native_retained_shape")
        check.exact(retained["ridge_index"], RIDGES.index(native["ridge"]), "native_retained_ridge")
        check.numeric(retained["rescored_inner_rmse"], native["inner_rmse"], "native_fresh_cv", 1e-12)
        check.exact(fit["inner_rmse"] <= native["inner_rmse"] + 1e-15, True, "native_competition")
    return {
        "profile_trials": len(trials),
        "unique_candidates": len(expected),
        "nonfinite_candidate_scores": sum(value is None for value in seen.values()),
    }


def replay() -> None:
    check, records, comparison = Checks(), [], []
    registration, identity = provenance(check)
    data = geometry(check)
    train, labels = data["split"]["train"], data["labels"]
    summary = read(ROOT / "summary.json")
    check.exact(
        (summary["heads"], summary["status"], summary["learned_floor_domain_ready"], summary["scientific_promotion"]),
        (40, STATUS, False, False),
        "summary_disposition",
    )
    with (
        np.load(STAGE1 / "prepared/clean.npz", allow_pickle=False) as clean,
        np.load(STAGE1 / "prepared/noise.npz", allow_pickle=False) as noises,
        np.load(STAGE1 / "prepared/matched_tied.npz", allow_pickle=False) as ties,
        closing(sqlite3.connect(f"file:{ROOT / 'features.sqlite'}?mode=ro", uri=True)) as connection,
        threadpool_limits(limits=1),
    ):
        cache = Cache(connection, check, registration, data)
        extension_identity = read(EXTENSION / "execution_identity.json")
        check.receipt(EXTENSION / "oracle_completion", extension_identity)
        for world in registration["contract"]["worlds"]:
            name = world["name"]
            truth = np.r_[
                clean[name][data["split"]["test"]],
                ties[name][data["split"]["test"]],
                clean[name][data["split"]["tied_test"]],
            ]
            candidates = (
                ("aggregate_mariner", *CLOCKS) if world["clock"] is None else ("aggregate_mariner", world["clock"])
            )
            for noise in NOISES:
                observed, native = clean[name][train] + noises[noise][train], None
                for candidate in candidates:
                    folder = ROOT / "cells" / name / noise / candidate
                    receipt = check.receipt(folder, identity)
                    check.exact(
                        receipt["spec"],
                        {"world": world, "noise": noise, "candidate": candidate, "outer_fold": 0, "status": STATUS},
                        "cell_spec",
                    )
                    fit, inner, saved = (
                        read(folder / "fit.json"),
                        read(folder / "inner.json"),
                        read(folder / "scores.json"),
                    )
                    coverage = profile(check, fit, native)
                    check.exact(fit["alpha"], data["alpha"], "fit_alpha")
                    check.exact(
                        fit["model"],
                        "aggregate_mariner" if native is None else "causal_acquisition_retention",
                        "fit_model",
                    )
                    clock = CLOCKS[0] if native is None else candidate
                    pools = 1 / data["scales"]
                    masses = np.full(2, 0.5) if clock == CLOCKS[0] else pools / np.sum(pools)
                    check.exact(
                        fit["feature_config"],
                        {
                            "clock": clock,
                            "scales": data["scales"].tolist(),
                            "masses": masses.tolist(),
                            "groups": ["first", "second"],
                            "relative_tolerance": 1e-11,
                            "max_panels": 512,
                        },
                        "fit_feature_config",
                    )
                    check.exact(sorted(item["label"] for item in inner["inner_heads"]), [0, 1, 2], "inner_head_coverage")
                    check.exact(
                        fit["feature_runtime"],
                        {key: registration["environment"][key] for key in ("python", "numpy", "scipy", "threadpoolctl")}
                        | {"sqlite": sqlite3.sqlite_version},
                        "fit_runtime",
                    )
                    for path, sha in fit["feature_source_hashes"].items():
                        check.exact(sha, registration["source_hashes"][path], "fit_sources")
                    matrix = cache.matrix(data["first"][train], data["last"][train], fit)
                    query_matrix = cache.matrix(data["query0"], data["query1"], fit)
                    check.numeric(inner["observed"], observed, "training_only_noise", 0)
                    fitted = refit(matrix, observed, fit["ridge"])
                    check.numeric(
                        predict(query_matrix, fit["head"]), predict(query_matrix, fitted), "independent_full_query"
                    )
                    check.numeric(predict(matrix, fit["head"]), predict(matrix, fitted), "independent_full_training")
                    check.numeric(fit["head"]["coefficients"], fitted["coefficients"], "independent_coefficients", 1e-7)
                    check.numeric(fit["head"]["intercept"], fitted["intercept"], "independent_intercept", 1e-7)
                    oof = np.empty(len(train))
                    for item in inner["inner_heads"]:
                        label = item["label"]
                        keep, held = np.flatnonzero(labels != label), np.flatnonzero(labels == label)
                        check.exact((item["train"], item["held"]), (keep.tolist(), held.tolist()), "inner_membership")
                        head = refit(matrix[keep], observed[keep], fit["ridge"])
                        oof[held] = predict(matrix[held], head)
                        check.numeric(predict(matrix[held], item["head"]), oof[held], "independent_inner_head")
                        check.exact(item["head"]["floor"], 0.6, "inner_known_floor")
                    check.numeric(inner["inner_predictions"], oof, "inner_oof")
                    score = float(np.sqrt(np.mean((oof - observed) ** 2)))
                    check.numeric(score, fit["inner_rmse"], "selected_cv_numeric")
                    check.numeric(inner["inner_rmse"], fit["inner_rmse"], "selected_cv_saved", 1e-12)
                    predicted = predict(query_matrix, fit["head"])
                    frame = pd.read_csv(folder / "predictions.csv")
                    check.exact(
                        frame[list(data["query"].columns)].to_dict("list"), data["query"].to_dict("list"), "query_rows"
                    )
                    check.numeric(frame.truth, truth, "query_clean_truth", 2e-15)
                    check.numeric(frame.predicted, predicted, "query_replay", 2e-15)
                    computed = scores(predicted, truth)
                    applicable = noise == "clean" and (world["kind"] == "native" or candidate == world["clock"])
                    check.exact(
                        saved["clean_matching_recovery_reference_applicable"], applicable, "clean_reference_scope"
                    )
                    check.exact(
                        saved["clean_matching_recovery_reference_met"],
                        computed["query_max_abs_error"] <= 1e-8 if applicable else None,
                        "clean_reference_disposition",
                    )
                    check.exact(
                        (saved["shape"], saved["ridge"], saved["selected_mu"], saved["floor"], saved["gamma"]),
                        (fit["shape"], fit["ridge"], fit["parameters"].get("mu", 0), 0.6, None),
                        "selected_summary_parameters",
                    )
                    check.exact(
                        saved["selected_upper_boundary"], fit["parameters"].get("mu", 0) == 30, "upper_boundary_flag"
                    )
                    for metric, value in computed.items():
                        check.numeric(saved[metric], value, "query_scores", 2e-14)
                    logit = fit["head"]["intercept"] + query_matrix @ np.asarray(fit["head"]["coefficients"])
                    check.exact(
                        saved["numerical"],
                        {
                            "finite_logits": bool(np.isfinite(logit).all()),
                            "native_lower_clip_count": int(np.sum(logit < -30)),
                            "native_upper_clip_count": int(np.sum(logit > 30)),
                        },
                        "clip_counts",
                    )
                    check.exact(
                        (saved["scientific_promotion"], saved["learned_floor_domain_ready"]),
                        (False, False),
                        "cell_disposition",
                    )
                    row = next(
                        item
                        for item in summary["records"]
                        if item["world"]["name"] == name and item["noise"] == noise and item["candidate"] == candidate
                    )
                    for metric, value in saved.items():
                        check.exact(row[metric], value, "summary_cell")
                    if candidate == "aggregate_mariner":
                        native = fit
                        native_scores = saved
                    for metric, delta in row["delta_vs_native"].items():
                        check.numeric(delta, saved[metric] - native_scores[metric], "summary_delta", 2e-14)
                    records.append(
                        {
                            "world": name,
                            "noise": noise,
                            "candidate": candidate,
                            "shape": fit["shape"],
                            "ridge": fit["ridge"],
                            "mu": fit["parameters"].get("mu", 0),
                            **coverage,
                            **computed,
                        }
                    )
                    previous = EXTENSION / "cells" / "outer0" / noise / name / candidate
                    check.receipt(previous, extension_identity)
                    old_fit, old_scores = read(previous / "fit.json"), read(previous / "scores.json")
                    old_frame = pd.read_csv(previous / "predictions.csv")
                    check.exact(
                        old_frame[list(data["query"].columns)].to_dict("list"),
                        data["query"].to_dict("list"),
                        "comparison_query_rows",
                    )
                    check.numeric(old_frame.truth, truth, "comparison_truth", 2e-15)
                    selected = old_fit["profiles"][old_fit["selected_index"]]
                    comparison.append(
                        {
                            "world": name,
                            "noise": noise,
                            "candidate": candidate,
                            "full_shape": json.dumps(fit["shape"], sort_keys=True),
                            "full_ridge": fit["ridge"],
                            "full_mu": fit["parameters"].get("mu", 0),
                            "fixed_shape": json.dumps(TRUTH_SHAPE, sort_keys=True),
                            "fixed_ridge": 0,
                            "fixed_mu": selected["mu"],
                            **{f"full_{metric}": value for metric, value in computed.items()},
                            **{f"fixed_{metric}": old_scores[metric] for metric in computed},
                            **{f"delta_{metric}": value - old_scores[metric] for metric, value in computed.items()},
                        }
                    )
    output = ROOT / "audit"
    pd.DataFrame(comparison).to_csv(output / "known_floor_vs_fixed_shape_v1.csv", index=False)
    report = {
        "passed": True,
        "author_validation_not_independent_certification": True,
        "selected_heads": len(records),
        "selected_inner_heads": 3 * len(records),
        "profile_trials_structurally_checked": sum(item["profile_trials"] for item in records),
        "unselected_candidate_scores_numerically_recomputed": False,
        "selected_cache_features_replayed_without_new_integration": True,
        "fit_status": STATUS,
        "scientific_promotion": False,
        "learned_floor_domain_ready": False,
        "prior_gamma_domain_failure_count": 137,
        "comparison_scope": (
            "Same outer-0 folds, truths, noise and queries. Fixed-shape oracle uses ridge 0; "
            "full search varies both shape and ridge. Differences do not isolate shape alone."
        ),
        "checks": check.counts,
        "maximum_absolute_discrepancies": check.maximum,
        "records": records,
        "source_sha256": digest(Path(__file__)),
        "input_hashes": check.files,
        "comparison_sha256": digest(output / "known_floor_vs_fixed_shape_v1.csv"),
    }
    (output / "author_replay_report_v1.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("passed", "selected_heads", "selected_inner_heads", "profile_trials_structurally_checked")
            }
        )
    )


def main() -> None:
    output = ROOT / "audit"
    report = output / "author_replay_report_v1.json"
    failure = output / "author_replay_failure_v1.json"
    if report.exists() or failure.exists():
        raise FileExistsError("Preserve this versioned author validation and use a new reviewed revision")
    try:
        replay()
    except Exception as error:
        failure.write_text(
            json.dumps(
                {
                    "passed": False,
                    "exception": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                    "source_sha256": digest(Path(__file__)),
                    "author_validation_not_independent_certification": True,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        raise


if __name__ == "__main__":
    main()
