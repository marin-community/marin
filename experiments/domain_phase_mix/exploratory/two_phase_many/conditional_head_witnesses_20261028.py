# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Feasible prediction witnesses inside a fixed quadratic head objective budget."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Witnesses:
    lower: np.ndarray
    upper: np.ndarray
    lower_parameters: np.ndarray
    upper_parameters: np.ndarray
    baseline_objective: float
    budget: float
    faces: int
    ill_conditioned_faces: int
    infeasible_faces: int
    negative_candidates: int
    failed_feasibility: int


def objective(design: np.ndarray, response: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    residual = parameters @ design.T - response
    return np.sum(residual**2, axis=-1)


def prediction_witnesses(
    design: np.ndarray,
    response: np.ndarray,
    query: np.ndarray,
    baseline: np.ndarray,
    relative_budget: float,
) -> Witnesses:
    """Find verified feasible variations; skipped faces prevent an outer-bound claim.

    The first coefficient is an unconstrained intercept; all others are
    nonnegative. Design/response already include any ridge augmentation.
    """
    width = design.shape[1]
    assert response.shape == (len(design),) and baseline.shape == (width,)
    assert query.shape[1] == width and np.all(baseline[1:] >= 0) and relative_budget > 0
    initial = float(objective(design, response, baseline))
    budget = initial * (1 + relative_budget)
    lower = upper = query @ baseline
    lower, upper = lower.copy(), upper.copy()
    low_parameters = np.broadcast_to(baseline, (len(query), width)).copy()
    high_parameters = low_parameters.copy()
    faces = ill_conditioned = infeasible = negative = failed = 0
    for count in range(width):
        for active in combinations(range(1, width), count):
            faces += 1
            indices = np.asarray((0, *active))
            selected = design[:, indices]
            scales = np.linalg.norm(selected, axis=0)
            if np.any(scales == 0):
                ill_conditioned += 1
                continue
            normalized = selected / scales
            u, singular, vt = np.linalg.svd(normalized, full_matrices=False)
            if singular[-1] <= 1e-10 * singular[0]:
                ill_conditioned += 1
                continue
            center = vt.T @ ((u.T @ response) / singular)
            minimum = float(np.sum((normalized @ center - response) ** 2))
            if minimum > budget:
                infeasible += 1
                continue
            scaled_query = query[:, indices] / scales
            inverse_query = ((scaled_query @ vt.T) / singular**2) @ vt
            sensitivity = np.sum(scaled_query * inverse_query, axis=1)
            assert np.all(sensitivity > 0)
            magnitude = np.sqrt((budget - minimum) / sensitivity)
            for sign in (-1, 1):
                candidate = np.zeros((len(query), width))
                candidate[:, indices] = (center + sign * magnitude[:, None] * inverse_query) / scales
                eligible = np.all(candidate[:, 1:] >= 0, axis=1)
                negative += int((~eligible).sum())
                accepted = np.zeros(len(query), dtype=bool)
                for fraction in (1.0, 1 - 1e-8, 1 - 1e-6):
                    pending = eligible & ~accepted
                    if not pending.any():
                        break
                    trial = baseline + fraction * (candidate - baseline)
                    feasible = pending & (objective(design, response, trial) <= budget)
                    values = np.sum(query * trial, axis=1)
                    improves_low = feasible & (values < lower)
                    improves_high = feasible & (values > upper)
                    lower[improves_low], low_parameters[improves_low] = values[improves_low], trial[improves_low]
                    upper[improves_high], high_parameters[improves_high] = values[improves_high], trial[improves_high]
                    accepted |= feasible
                failed += int((eligible & ~accepted).sum())
    assert np.all(low_parameters[:, 1:] >= 0) and np.all(high_parameters[:, 1:] >= 0)
    assert np.all(objective(design, response, low_parameters) <= budget)
    assert np.all(objective(design, response, high_parameters) <= budget)
    return Witnesses(
        lower,
        upper,
        low_parameters,
        high_parameters,
        initial,
        budget,
        faces,
        ill_conditioned,
        infeasible,
        negative,
        failed,
    )
