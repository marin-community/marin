# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "threadpoolctl"]
# ///
"""Parallel additive memory features and a MARINER-style log-head estimator.

There is no data loader, kinetic grid, or scientific execution in this module.
The caller supplies every feature matrix, inner split, and search setting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar, nnls

from experiments.domain_phase_mix.exploratory.two_phase_many import tpp40_temporal_models_20261014 as temporal

mariner = temporal.mariner


def design_matrix(benefits: np.ndarray, harm: np.ndarray) -> np.ndarray:
    """Assemble mode-major negative benefits followed by physical harm."""
    if benefits.ndim != 3 or harm.shape != (benefits.shape[1], benefits.shape[2]):
        raise ValueError("Expected mode-by-row-by-bucket benefits and row-by-bucket harm")
    return np.column_stack([*(-value for value in benefits), harm])


def amplitude_penalty(buckets: int, modes: int) -> np.ndarray:
    """Penalize each bucket's summed benefit amplitude and its harm amplitude."""
    result = np.zeros((2 * buckets, (modes + 1) * buckets))
    for mode in range(modes):
        result[:buckets, mode * buckets : (mode + 1) * buckets] = np.eye(buckets)
    result[buckets:, modes * buckets :] = np.eye(buckets)
    return result


def nonnegative_head(
    matrix: np.ndarray, target: np.ndarray, ridge: float, penalty: np.ndarray
) -> tuple[float, np.ndarray]:
    """Solve centered log-deficit regression with a specified linear ridge map."""
    width = matrix.shape[1]
    if penalty.shape[1] != width or target.shape != (len(matrix),):
        raise ValueError("Feature, penalty, and target dimensions differ")
    design_mean, target_mean = matrix.mean(0), float(target.mean())
    rows, rhs = matrix - design_mean, target - target_mean
    if ridge:
        rows = np.vstack((rows, math.sqrt(ridge) * penalty))
        rhs = np.concatenate((rhs, np.zeros(len(penalty))))
    if len(rows) > 2 * width:
        q, rows = np.linalg.qr(rows, mode="reduced")
        rhs = q.T @ rhs
    coefficients, _ = nnls(rows, rhs, maxiter=mariner.NNLS_MAXITER_FACTOR * width)
    return target_mean - float(design_mean @ coefficients), coefficients


def fit_head(
    matrix: np.ndarray,
    response: np.ndarray,
    ridge: float,
    penalty: np.ndarray,
    gamma: float,
    known_floor: float | None = None,
) -> mariner.Head:
    """Fit from training outcomes only; an absolute floor is diagnostic-only."""
    floor = (
        mariner.floor_value(response, mariner.FloorSpec(float("nan"), 0.0, gamma))
        if known_floor is None
        else known_floor
    )
    if np.any(response < floor):
        raise ValueError("The requested floor exceeds a training observation")
    target = np.log(np.maximum(response - floor, mariner.DEFICIT_FLOOR))
    intercept, coefficients = nonnegative_head(matrix, target, ridge, penalty)
    return mariner.Head(float(intercept), coefficients, float(floor))


def predict_unclipped(head: mariner.Head, matrix: np.ndarray) -> np.ndarray:
    """Preserve overflow as a failed prediction instead of clipping the response."""
    with np.errstate(over="ignore", under="ignore"):
        return head.floor + np.exp(head.intercept + matrix @ head.coefficients)


def inner_prediction(
    matrix: np.ndarray,
    response: np.ndarray,
    splits: tuple[tuple[np.ndarray, np.ndarray], ...],
    ridge: float,
    penalty: np.ndarray,
    gamma: float,
    known_floor: float | None = None,
) -> np.ndarray:
    predicted = np.full_like(response, np.nan)
    seen = np.zeros(len(response), dtype=int)
    for train, held in splits:
        head = fit_head(matrix[train], response[train], ridge, penalty, gamma, known_floor)
        predicted[held] = predict_unclipped(head, matrix[held])
        seen[held] += 1
    if not np.all(seen == 1):
        raise ValueError("Inner folds must predict each training row exactly once")
    return predicted


def response_rmse(prediction: np.ndarray, response: np.ndarray) -> float:
    if not np.isfinite(prediction).all():
        return float("inf")
    with np.errstate(over="ignore"):
        return float(np.sqrt(np.mean((prediction - response) ** 2)))


@dataclass(frozen=True)
class Candidate:
    key: str
    modes: tuple[float, ...]
    shape: dict[str, float]
    matrix: np.ndarray


@dataclass(frozen=True)
class SelectedFit:
    candidate: Candidate
    ridge: float
    gamma: float
    flat: bool
    inner_rmse: float
    head: mariner.Head
    refinement_success: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "key": self.candidate.key,
            "modes": list(self.candidate.modes),
            "shape": self.candidate.shape,
            "ridge": self.ridge,
            "gamma": self.gamma,
            "flat": self.flat,
            "inner_rmse": self.inner_rmse,
            "refinement_success": self.refinement_success,
            "head": {
                "intercept": self.head.intercept,
                "coefficients": self.head.coefficients.tolist(),
                "floor": self.head.floor,
            },
        }


def select_from_profile(
    candidates: tuple[Candidate, ...],
    profile: list[dict[str, Any]],
    response: np.ndarray,
    splits: tuple[tuple[np.ndarray, np.ndarray], ...],
    buckets: int,
    maximum_modes: int,
    known_floor: float | None = None,
) -> tuple[SelectedFit, list[dict[str, Any]]]:
    """Select a provisional-CV winner, then refine only its floor multiplier."""
    allowed = [
        record
        for record in profile
        if len(candidates[record["candidate_index"]].modes) <= maximum_modes and record["rmse"] is not None
    ]
    if not allowed:
        raise ValueError("No finite candidate in the registered mode family")
    best = min(allowed, key=lambda record: (record["rmse"], record["candidate_index"], record["ridge_index"]))
    candidate = candidates[best["candidate_index"]]
    ridge = float(best["ridge"])
    penalty = amplitude_penalty(buckets, len(candidate.modes))
    evaluations = []

    def objective(log_gamma: float) -> float:
        gamma = math.exp(log_gamma)
        prediction = inner_prediction(candidate.matrix, response, splits, ridge, penalty, gamma, known_floor)
        score = response_rmse(prediction, response)
        evaluations.append({"gamma": gamma, "rmse": score if math.isfinite(score) else None})
        return score if math.isfinite(score) else mariner.INFINITE_CV_PENALTY

    gamma, flat, success = mariner.KAPPA_PROVISIONAL, False, True
    if known_floor is None:
        low, high = mariner.KAPPA_BOUNDS
        result = minimize_scalar(
            objective,
            bounds=(math.log(low), math.log(high)),
            method="bounded",
            options={"maxiter": mariner.KAPPA_SEARCH_EVALUATIONS, "xatol": mariner.KAPPA_SEARCH_XATOL},
        )
        gamma, success = math.exp(result.x), bool(result.success)
        flat = math.log(gamma) >= (1 - mariner.FLAT_PROFILE_FRACTION) * math.log(high)
        if flat:
            gamma = mariner.FLAT_PROFILE_KAPPA
    score = objective(math.log(gamma))
    if not math.isfinite(score) or score == mariner.INFINITE_CV_PENALTY:
        raise ValueError("The selected floor gives no finite inner prediction")
    head = fit_head(candidate.matrix, response, ridge, penalty, gamma, known_floor)
    return SelectedFit(candidate, ridge, gamma, flat, score, head, success), evaluations
