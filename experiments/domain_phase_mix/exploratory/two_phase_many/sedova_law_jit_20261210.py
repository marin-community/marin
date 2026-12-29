# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A compiled objective for the per-bucket Sedova et al. law of ``related_work_mixing_laws_20261210``.

The numpy objective spends about 200 microseconds per call on array overhead, and an eight-start fit with the strict
L-BFGS-B tolerances makes about 10^5 calls. This module computes the same Huber loss and gradient in one numba loop
(same parameterization, clipping, share floor and non-finite handling) and runs the same multistart: the same starts
from ``initial_parameters`` with the same seeds, the same optimizer and the same tolerances. Results agree with the
numpy fit up to floating-point summation order, which can move L-BFGS-B's path in fits with more parameters than
training rows.
"""

from __future__ import annotations

import math

import numba
import numpy as np
from scipy.optimize import minimize

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    related_work_mixing_laws_20261210 as laws,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    single_phase_observatory_models_20260902 as base,
)

LAW = laws.Law.SEDOVA


@numba.njit(cache=True)
def sedova_huber(
    theta: np.ndarray,
    weights: np.ndarray,
    epochs: np.ndarray,
    pool: np.ndarray,
    response: np.ndarray,
    delta: float,
    log_bound: float,
    exponent_low: float,
    exponent_high: float,
    share_floor: float,
) -> tuple[float, np.ndarray]:
    rows, m = weights.shape
    parameters = theta.shape[0]
    gradient = np.zeros(parameters)
    floor = theta[0]
    log_a = min(max(theta[1], -log_bound), log_bound)
    log_alpha = min(max(theta[2], exponent_low), exponent_high)
    log_r1 = min(max(theta[3], -log_bound), log_bound)
    a = math.exp(log_a)
    alpha = math.exp(log_alpha)
    r1 = math.exp(log_r1)
    # Softmax over [0, theta[4 : 3 + m]], as scipy's logsumexp computes it.
    z = np.zeros(m)
    for j in range(1, m):
        z[j] = theta[3 + j]
    peak = z.max()
    total = 0.0
    for j in range(m):
        total += math.exp(z[j] - peak)
    log_norm = peak + math.log(total)
    tau = np.empty(m)
    for j in range(m):
        tau[j] = math.exp(z[j] - log_norm)
    linear = np.zeros(m)
    for j in range(1, m):
        linear[j] = theta[2 + m + j]
    scale = delta * delta
    loss_sum = 0.0
    u = np.empty(m)
    for i in range(rows):
        v = 0.0
        dr1 = 0.0
        lin = 0.0
        for j in range(m):
            # Below one epoch the repeat terms are exactly zero (decay = exp(0) = 1), so skip their exponential.
            if epochs[i, j] > 1.0:
                over = epochs[i, j] - 1.0
                decay = math.exp(-over / r1)
                u[j] = min(weights[i, j], pool[j]) + pool[j] * r1 * (1.0 - decay)
                dr1 += pool[j] * ((1.0 - decay) - (over / r1) * decay) * tau[j]
            else:
                u[j] = min(weights[i, j], pool[j])
            v += u[j] * tau[j]
            lin += weights[i, j] * linear[j]
        v = max(v, share_floor)
        power = a * v**-alpha
        prediction = floor + power + lin
        if not math.isfinite(prediction):
            return math.inf, np.zeros(parameters)
        residual = prediction - response[i]
        magnitude = abs(residual)
        if magnitude <= delta:
            loss_sum += 0.5 * residual * residual
            psi = residual
        else:
            loss_sum += delta * (magnitude - 0.5 * delta)
            psi = delta if residual > 0 else (-delta if residual < 0 else 0.0)
        d_v = -alpha * power / v
        gradient[0] += psi
        gradient[1] += psi * power
        gradient[2] += psi * (-power * math.log(v) * alpha)
        gradient[3] += psi * d_v * dr1 * r1
        for j in range(1, m):
            gradient[3 + j] += psi * d_v * tau[j] * (u[j] - v)
            gradient[2 + m + j] += psi * weights[i, j]
    for p in range(parameters):
        gradient[p] /= rows * scale
        if not math.isfinite(gradient[p]):
            return math.inf, np.zeros(parameters)
    return loss_sum / rows / scale, gradient


def objective(theta: np.ndarray, x: laws.Inputs, response: np.ndarray) -> tuple[float, np.ndarray]:
    low, high = laws.EXPONENT_LOG_BOUND
    return sedova_huber(
        theta, x.weights, x.epochs, x.pool, response, laws.HUBER_DELTA, laws.LOG_BOUND, low, high, laws.SHARE_FLOOR
    )


def fit(x: laws.Inputs, response: np.ndarray, seed: int) -> tuple[np.ndarray, float, int]:
    """``laws.fit_law`` for the Sedova law, with the compiled objective."""
    x = laws.Inputs(
        np.ascontiguousarray(x.weights, dtype=float),
        np.ascontiguousarray(x.epochs, dtype=float),
        np.ascontiguousarray(x.pool, dtype=float),
    )
    response = np.ascontiguousarray(response, dtype=float)
    rng = np.random.default_rng(seed)
    best_theta, best_loss, converged = None, float("inf"), 0
    for start in range(laws.N_STARTS):
        theta0 = laws.initial_parameters(LAW, x, response, rng, 0.0 if start == 0 else 0.5)
        result = minimize(
            objective,
            theta0,
            args=(x, response),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": laws.MAX_ITER, "gtol": 1e-10, "ftol": 1e-15},
        )
        converged += int(result.success)
        if np.isfinite(result.fun) and result.fun < best_loss:
            best_theta, best_loss = np.asarray(result.x, dtype=float), float(result.fun) * laws.HUBER_DELTA**2
    if best_theta is None:
        raise RuntimeError("Sedova law: no start reached a finite loss")
    return best_theta, best_loss, converged


class FastSedova(laws.LawModel):
    """``LawModel`` for the Sedova law whose fit uses the compiled objective; prediction is unchanged."""

    def fit(self, features: base.Features, response: np.ndarray, train: np.ndarray, inner, seed: int) -> base.Fitted:
        del inner
        x = laws.Inputs.from_features(features, train)
        theta, loss, converged = fit(x, response[train], seed)
        count = laws.parameter_count(self.law, features.buckets)
        return base.Fitted(
            {},
            0.0,
            theta,
            {
                "converged": converged > 0,
                "converged_starts": converged,
                "boundary_hits": 0,
                "effective_rank": base.effective_rank(features.weights[train]),
                "columns": features.buckets,
                "fitted_dof": count,
                "nonlinear_dof": count,
                "inner_cv_rmse": float("nan"),
                "candidates": laws.N_STARTS,
                "huber_loss": loss,
            },
        )


@numba.njit(cache=True)
def sedova_residual_jacobian(
    theta: np.ndarray,
    weights: np.ndarray,
    epochs: np.ndarray,
    pool: np.ndarray,
    response: np.ndarray,
    log_bound: float,
    exponent_low: float,
    exponent_high: float,
    share_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Residuals (prediction minus response) and their Jacobian, with the numpy law's parameterization."""
    rows, m = weights.shape
    parameters = theta.shape[0]
    residual = np.empty(rows)
    jacobian = np.zeros((rows, parameters))
    floor = theta[0]
    a = math.exp(min(max(theta[1], -log_bound), log_bound))
    alpha = math.exp(min(max(theta[2], exponent_low), exponent_high))
    r1 = math.exp(min(max(theta[3], -log_bound), log_bound))
    z = np.zeros(m)
    for j in range(1, m):
        z[j] = theta[3 + j]
    peak = z.max()
    total = 0.0
    for j in range(m):
        total += math.exp(z[j] - peak)
    log_norm = peak + math.log(total)
    tau = np.empty(m)
    for j in range(m):
        tau[j] = math.exp(z[j] - log_norm)
    u = np.empty(m)
    for i in range(rows):
        v = 0.0
        dr1 = 0.0
        lin = 0.0
        for j in range(m):
            if epochs[i, j] > 1.0:
                over = epochs[i, j] - 1.0
                decay = math.exp(-over / r1)
                u[j] = min(weights[i, j], pool[j]) + pool[j] * r1 * (1.0 - decay)
                dr1 += pool[j] * ((1.0 - decay) - (over / r1) * decay) * tau[j]
            else:
                u[j] = min(weights[i, j], pool[j])
            v += u[j] * tau[j]
            if j > 0:
                lin += weights[i, j] * theta[2 + m + j]
        v = max(v, share_floor)
        power = a * v**-alpha
        residual[i] = floor + power + lin - response[i]
        d_v = -alpha * power / v
        jacobian[i, 0] = 1.0
        jacobian[i, 1] = power
        jacobian[i, 2] = -power * math.log(v) * alpha
        jacobian[i, 3] = d_v * dr1 * r1
        for j in range(1, m):
            jacobian[i, 3 + j] = d_v * tau[j] * (u[j] - v)
            jacobian[i, 2 + m + j] = weights[i, j]
    return residual, jacobian
