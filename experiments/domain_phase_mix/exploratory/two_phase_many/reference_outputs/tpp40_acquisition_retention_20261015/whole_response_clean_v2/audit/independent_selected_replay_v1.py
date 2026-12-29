# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas"]
# ///
"""Independent saved TP043 selected-head arithmetic and gate replay, without fitters."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
DATA = PARENT.parent / "two_phase_benchmark_20260921/v3/prepared/starcoder_wsd80_dense"
COMPLETE_SHA = "bee3959bdf45c76a2f68508fb0d2bd6b876a3a36678999dcec5ff29f2d75ceba"
COUNTS: Counter[str] = Counter()
MAXIMUM: dict[str, float] = {}


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def exact(actual: Any, expected: Any, name: str) -> None:
    COUNTS[name] += 1
    if actual != expected:
        raise AssertionError(f"{name}: {actual!r} != {expected!r}")


def numeric(actual: Any, expected: Any, name: str, tolerance: float = 2e-12) -> None:
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    exact(a.shape, b.shape, name + "_shape")
    difference = float(np.max(abs(a - b), initial=0))
    COUNTS[name] += a.size
    MAXIMUM[name] = max(MAXIMUM.get(name, 0), difference)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or difference > tolerance:
        raise AssertionError(f"{name}: {difference} > {tolerance}")


def rms(values: Any) -> float:
    return math.hypot(*np.asarray(values, float)) / math.sqrt(len(values))


def native_tie(early: np.ndarray, late: np.ndarray, alpha: float) -> bool:
    total = early + late
    a = np.divide(early, total, out=np.full_like(total, alpha), where=total > 0)
    b = np.divide(late, total, out=np.full_like(total, 1 - alpha), where=total > 0)
    eps = 64 * np.finfo(float).eps
    return bool(np.all(abs(a - alpha) <= eps * alpha) and np.all(abs(b - (1 - alpha)) <= eps * (1 - alpha)))


def design(
    connection: sqlite3.Connection, contexts: dict, early: np.ndarray, late: np.ndarray, spec: dict, alpha: float
) -> np.ndarray:
    shape, mu = spec["shape"], spec["mu"]
    benefit = []
    for first, last in zip(early, late, strict=True):
        if mu == 0 or native_tie(first, last, alpha):
            benefit.append(-np.expm1(-((shape["rate"] * (first + last)) ** shape["power"])))
            continue
        context = contexts[(spec["clock"], shape["rate"], shape["power"], mu)]
        request = {"early": first.tolist(), "late": last.tolist()}
        row = connection.execute(
            "SELECT request,response,response_sha256 FROM features WHERE context=? AND policy=?", (context, key(request))
        ).fetchone()
        if row is None:
            raise AssertionError("Missing qualified selected feature")
        exact(json.loads(row[0]), request, "cached_request")
        exact(hashlib.sha256(row[1].encode()).hexdigest(), row[2], "cached_response_hash")
        value = json.loads(row[1])
        exact(value["status"], "complete", "cached_convergence")
        exact(value["relative_error_estimate"] <= 1e-11, True, "cached_relative_error")
        numeric(value["benefit"], -np.expm1(-np.asarray(value["hazard"])), "cached_readout", 2e-15)
        benefit.append(value["benefit"])
    harm = np.logaddexp(0, np.log1p(early + late) - shape["threshold"]) ** 2
    return np.column_stack((-np.asarray(benefit), harm))


def prediction(matrix: np.ndarray, head: dict) -> np.ndarray:
    if head["scale"] == 0:
        return np.full(len(matrix), head["floor"])
    return head["floor"] + np.exp(
        math.log(head["scale"]) + matrix @ np.asarray(head["amplitudes"]) - head["normalization"]
    )


def head_math(matrix: np.ndarray, observed: np.ndarray, head: dict) -> None:
    amplitude = np.asarray(head["amplitudes"])
    exact(bool(np.all(amplitude >= 0) and head["floor"] >= 0 and head["scale"] >= 0), True, "head_constraints")
    logits = matrix @ amplitude
    numeric(head["normalization"], max(logits), "normalization", 0)
    phi = np.exp(logits - max(logits))
    residual = head["floor"] + head["scale"] * phi - observed
    numeric(rms(residual) ** 2, head["raw_mean_squared_bpb"], "training_mse")
    x, y = phi.astype(np.longdouble), observed.astype(np.longdouble)
    candidates = [
        (np.longdouble(0), max(np.longdouble(0), (x @ y) / (x @ x))),
        (max(np.longdouble(0), y.mean()), np.longdouble(0)),
    ]
    centered = x - x.mean()
    if centered @ centered > 0:
        k = (centered @ (y - y.mean())) / (centered @ centered)
        f = y.mean() - k * x.mean()
        if f >= 0 and k >= 0:
            candidates.append((f, k))
    optimum = float(min(np.mean((f + k * x - y) ** 2) for f, k in candidates))
    numeric(rms(residual) ** 2, optimum, "conditional_linear_profile", 2e-10)
    gradient = 2 * head["scale"] / (len(matrix) * 0.003**2) * (matrix - matrix[np.argmax(logits)]).T @ (phi * residual)
    numeric(gradient, head["gradient"], "selected_gradient", 1e-8)
    stored_gradient = np.asarray(head["gradient"])
    projected = np.where((amplitude == 0) & (stored_gradient > 0), 0, stored_gradient)
    exact(
        head["first_order_tolerance_met"],
        bool(not head["nonregular_learned_floor"] and max(abs(projected)) <= 1e-10),
        "stored_first_order_flag",
    )


def metrics(frame: pd.DataFrame) -> dict:
    y, p = frame.truth.to_numpy(), frame.predicted.to_numpy()
    error, role = p - y, frame.role.to_numpy()
    order = sorted(range(len(frame)), key=lambda i: (p[i], role[i], str(frame.iloc[i].row_id)))
    frontier = order[: math.ceil(len(frame) / 5)]
    n = int(sum(role == "asymmetric"))
    gain, true_gain = p[n : 2 * n] - p[:n], y[n : 2 * n] - y[:n]
    result = {
        "query_rmse": rms(error),
        "query_max_abs_error": max(abs(error)),
        "calibration_bias": error.mean(),
        "mean_optimism": -error.mean(),
        "gain_rmse": rms(gain - true_gain),
        "true_gain_rms": rms(true_gain),
        "maximum_absolute_predicted_gain": max(abs(gain)),
        "maximum_positive_predicted_gain": max(0, max(gain)),
        "frontier_indices": frontier,
        "frontier_rmse": rms(error[frontier]),
        "frontier_mean_optimism": -error[frontier].mean(),
        "frontier_maximum_optimism": max(-error[frontier]),
        "selected_role": role[order[0]],
        "selected_row_id": str(frame.iloc[order[0]].row_id),
        "selected_optimism": -error[order[0]],
    }
    for kind in ("asymmetric", "matched_tied", "actual_tied"):
        values = error[role == kind]
        result.update(
            {
                f"{kind}_count": len(values),
                f"{kind}_rmse": rms(values),
                f"{kind}_bias": values.mean(),
                f"{kind}_max_abs_error": max(abs(values)),
            }
        )
    result.update({f"regret_at_{k}": min(y[order[:k]]) - min(y) for k in (1, 3, 5)})
    return result


def checks(world: str, candidate: str, score: dict, native: dict, limits: dict) -> list[dict]:
    correct = world == "native_null" or (world, candidate) in (
        ("equal_positive", "equal_group"),
        ("pool_positive", "global_pool"),
    )
    values = []
    if correct:
        values.extend(
            (name, score[name], limits["correct_family_rmse"], False)
            for name in ("asymmetric_rmse", "actual_tied_rmse", "matched_tied_rmse")
        )
        values.extend(
            [
                (
                    "frontier_absolute_mean_optimism",
                    abs(score["frontier_mean_optimism"]),
                    limits["frontier_absolute_mean_optimism"],
                    False,
                ),
                ("regret_at_1", score["regret_at_1"], limits["regret_at_1"], False),
            ]
        )
    if world == "native_null":
        values.append(
            (
                "exact_null_absolute_gain",
                score["maximum_absolute_predicted_gain"],
                limits["exact_null_maximum_absolute_gain"],
                False,
            )
        )
    if world.endswith("null"):
        values.extend(
            [
                (
                    "null_maximum_positive_gain",
                    score["maximum_positive_predicted_gain"],
                    limits["null_maximum_positive_gain"],
                    False,
                ),
                ("null_gain_rmse", score["gain_rmse"], limits["null_gain_rmse"], False),
            ]
        )
    if world.endswith("positive") and correct:
        values.extend(
            [
                ("positive_gain_rmse", score["gain_rmse"], limits["positive_gain_rmse"], False),
                (
                    "positive_gain_zero_baseline_ratio",
                    score["gain_rmse"],
                    limits["positive_gain_zero_baseline_ratio"] * score["true_gain_rms"],
                    True,
                ),
            ]
        )
    if world == "heterogeneous_null" and candidate != "aggregate_mariner":
        values.extend(
            (
                f"misspecified_null_{name}",
                score[name],
                native[name] + limits["misspecified_null_native_rmse_allowance"],
                False,
            )
            for name in ("asymmetric_rmse", "actual_tied_rmse", "matched_tied_rmse")
        )
    values.append(("upper_boundary", float(score["selected_upper_boundary"]), 0.0, False))
    return [
        dict(
            name=name,
            value=float(value),
            limit=float(limit),
            strict=strict,
            passed=bool(value < limit if strict else value <= limit),
        )
        for name, value, limit, strict in values
    ]


def main() -> None:
    exact(sha(ROOT / "complete.json"), COMPLETE_SHA, "completion_pin")
    registration, identity, completion = (
        read(ROOT / name) for name in ("registration.json", "execution_identity.json", "complete.json")
    )
    for kind in ("source_hashes", "input_hashes"):
        for path, digest in registration[kind].items():
            exact(sha(Path(path)), digest, "source_or_input_pin")
    exact(
        identity,
        {name: registration[name] for name in ("source_hashes", "input_hashes", "environment")}
        | {"registration_sha256": sha(ROOT / "registration.json")},
        "identity",
    )
    for path, digest in completion["files"].items():
        exact(sha(ROOT / path), digest, "completion_file")
    summary = read(ROOT / "summary.json")
    meta = read(DATA / "metadata.json")
    rows = pd.read_csv(DATA / "rows.csv", usecols=["row_id", "tied"])
    folds = pd.read_csv(DATA / "folds.csv")
    part = folds[(folds["repeat"] == 0) & (folds.outer_fold == 0)]
    lookup = {name: i for i, name in enumerate(rows.row_id)}
    indices = {
        role: np.array([lookup[name] for name in part[part.role == role].row_id])
        for role in ("train", "test", "tied_test")
    }
    labels = part[part.role == "train"].inner_fold.to_numpy(int)
    exact([len(indices[k]) for k in indices], [291, 35, 3], "split_counts")
    exact(bool(rows.iloc[indices["train"]].tied.any()), False, "asymmetric_training_only")
    with np.load(DATA / "policies.npz", allow_pickle=False) as archive:
        first, last = archive["phase0_epochs"].copy(), archive["phase1_epochs"].copy()
    alpha = meta["alpha"]
    total = first[indices["test"]] + last[indices["test"]]
    q0 = np.vstack((first[indices["test"]], alpha * total, first[indices["tied_test"]]))
    q1 = np.vstack((last[indices["test"]], (1 - alpha) * total, last[indices["tied_test"]]))
    qindex = np.r_[indices["test"], indices["test"], indices["tied_test"]]
    qroles = ["asymmetric"] * 35 + ["matched_tied"] * 35 + ["actual_tied"] * 3
    results, native_scores, native_fits = [], {}, {}
    contexts = {}
    cache_path = PARENT / "known_floor_diagnostic/features.sqlite"
    if Path(str(cache_path) + "-wal").exists():
        exact(Path(str(cache_path) + "-wal").stat().st_size, 0, "empty_cache_wal")
    with (
        closing(sqlite3.connect(f"file:{cache_path}?mode=ro&immutable=1", uri=True)) as connection,
        np.load(PARENT / "stage1/prepared/clean.npz", allow_pickle=False) as clean,
        np.load(PARENT / "stage1/prepared/matched_tied.npz", allow_pickle=False) as tied,
    ):
        for context_key, text in connection.execute("SELECT key,identity FROM contexts"):
            context = json.loads(text)
            exact(key(context), context_key, "cache_context")
            contexts[(context["config"]["clock"], context["rate"], context["power"], context["mu"])] = context_key
        for item in summary["rows"]:
            world, candidate = item["world"], item["candidate"]
            folder = ROOT / "cells" / world / candidate
            fit, score = read(folder / "fit.json"), read(folder / "scores.json")
            exact(item, {"world": world, "candidate": candidate, **score}, "summary_row")
            for name in ("fit_complete.json", "score_complete.json"):
                receipt = read(folder / name)
                for path, digest in receipt["files"].items():
                    exact(sha(folder / path), digest, "cell_receipt")
            spec, head = fit["selected_candidate"], fit["selected"]
            train = indices["train"]
            exact(fit["train_indices"], train.tolist(), "training_order")
            observed = clean[world][train]
            matrix = design(connection, contexts, first[train], last[train], spec, alpha)
            head_math(matrix, observed, head)
            inner_predictions = np.empty(len(train))
            for record in fit["selected_inner_records"]:
                path = Path(record["path"])
                exact(sha(path), record["sha256"], "inner_checkpoint")
                saved = json.loads(gzip.decompress(path.read_bytes()))["fit"]
                a, b = np.flatnonzero(labels != record["label"]), np.flatnonzero(labels == record["label"])
                exact(record["train_indices"], a.tolist(), "inner_train")
                exact(record["held_indices"], b.tolist(), "inner_held")
                head_math(matrix[a], observed[a], saved["selected"])
                inner_predictions[b] = prediction(matrix[b], saved["selected"])
            numeric(inner_predictions, fit["inner_predictions"], "inner_predictions", 2e-10)
            numeric(rms(inner_predictions - observed) ** 2, fit["inner_mse"], "selected_cv_mse")
            profiles = read(folder / "profiles.json")["profiles"]
            winner = min(
                (p for p in profiles if p["eligible_for_selection"]),
                key=lambda p: (p["inner_mse"], p["spec"]["strength_index"], p["spec"]["shape_index"]),
            )
            exact(spec, winner["spec"], "saved_cv_winner")
            exact(fit["inner_predictions"], winner["inner_predictions"], "winner_oof_binding")
            if candidate == "aggregate_mariner":
                native_fits[world] = fit
            elif spec["mu"] == 0:
                exact(
                    fit,
                    native_fits[world] | {"candidate": candidate, "native_full_fit_reused": True},
                    "complete_native_retention",
                )
            frame = pd.read_csv(folder / "predictions.csv", float_precision="round_trip")
            exact(frame.role.tolist(), qroles, "query_roles")
            exact(frame.source_index.tolist(), qindex.tolist(), "query_indices")
            exact(frame.row_id.tolist(), rows.iloc[qindex].row_id.tolist(), "query_ids")
            truth = np.r_[
                clean[world][indices["test"]], tied[world][indices["test"]], clean[world][indices["tied_test"]]
            ]
            numeric(frame.truth, truth, "query_truth", 0)
            query_matrix = design(connection, contexts, q0, q1, spec, alpha)
            numeric(prediction(query_matrix, head), frame.predicted, "query_prediction", 2e-10)
            values = metrics(frame)
            for name, value in values.items():
                if isinstance(value, (str, list)):
                    exact(value, score[name], "query_rank")
                else:
                    numeric(value, score[name], "query_metric")
            inner_unresolved = any(r["unresolved"] for r in fit["selected_inner_records"])
            exact(score["selected_inner_unresolved"], inner_unresolved, "selected_inner_status")
            exact(
                score["unresolved"],
                bool(
                    fit["full_unresolved"]
                    or inner_unresolved
                    or head["scale"] == 0
                    or score["query_exponential_underflow_count"]
                ),
                "selected_unresolved",
            )
            exact(score["selected_upper_boundary"], spec["mu"] == 30, "upper_boundary")
            if candidate == "aggregate_mariner":
                native_scores[world] = score
            expected = checks(
                world, candidate, score, native_scores[world], registration["contract"]["historical_performance_gates"]
            )
            exact(score["historical_performance_checks"], expected, "gate_contract")
            exact(
                score["historical_performance_status"],
                "pass" if all(g["passed"] for g in expected) else "fail",
                "gate_status",
            )
            results.append(
                {
                    "world": world,
                    "candidate": candidate,
                    "selected_mu": spec["mu"],
                    "shape": spec["shape"],
                    "floor": head["floor"],
                    "inner_unresolved": inner_unresolved,
                    "full_unresolved": fit["full_unresolved"],
                    "unresolved": score["unresolved"],
                    "applicable_gate_count": len(expected),
                    **{
                        name: score[name]
                        for name in (
                            "query_max_abs_error",
                            "asymmetric_rmse",
                            "actual_tied_rmse",
                            "matched_tied_rmse",
                            "gain_rmse",
                            "regret_at_1",
                            "regret_at_3",
                            "regret_at_5",
                            "maximum_absolute_predicted_gain",
                        )
                    },
                }
            )
    exact(len(results), 10, "ten_heads")
    exact(summary["unresolved_heads"], sum(r["unresolved"] for r in results), "summary_unresolved")
    exact(summary["historical_performance_complete"], True, "historical_complete")
    exact(
        summary["historical_performance_passed"],
        all(g["passed"] for r in summary["rows"] for g in r["historical_performance_checks"]),
        "historical_pass",
    )
    exact(summary["scientific_promotion"], False, "no_promotion")
    exact(summary["original_stage2_remains_blocked"], True, "prior_block_retained")
    report = {
        "passed": True,
        "source_sha256": sha(Path(__file__)),
        "complete_sha256": COMPLETE_SHA,
        "scope": (
            "10 selected full and 30 selected inner heads; 730 held query rows; frozen CV winner bindings "
            "and all applicable historical gates. No optimizer rerun or ODE integration."
        ),
        "counts": dict(COUNTS),
        "maximum_discrepancy_by_check": MAXIMUM,
        "rows": results,
        "limitations": [
            "Nonnative features inherit the sealed cache qualification; this replay checks their hashes "
            "and hazard-to-benefit arithmetic, not new ODE solutions.",
            "Unselected optimizer trials and all 20,160 conditional histories are outside this independent "
            "numerical replay; the separately reviewed author auditor covers their structural status and decisions.",
            "Gradient parity tolerance is 1e-8; the strict 1e-10 status is checked from stored gradients, "
            "not independently certified by this replay.",
            "Mechanical historical pass includes two deliberately misspecified positive-world aggregate controls "
            "with only an upper-boundary check. It is not a claim that all ten heads are calibrated.",
            "Clean outer-fold-zero recovery does not qualify noisy data, other folds, real outcomes, "
            "or continuous policy optima. The original learned-floor prerequisite remains failed.",
        ],
    }
    path = ROOT / "audit/independent_selected_replay_report_v1.json"
    text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != text:
        raise ValueError("Preserve prior audit report")
    path.write_text(text)
    print(json.dumps({"passed": True, "report_sha256": sha(path), "counts": dict(COUNTS), "maximum": MAXIMUM}))


if __name__ == "__main__":
    main()
