# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit the fixed-scale forms of published mixing laws on the archived 39-bucket swarms.

These laws are offline regressions over proxy runs, so they are compared here as fit-only rows of the
Appendix B.2.2 table: out-of-fold scores on all 58 components of the three swarms, through the 2026-09-17 screen
harness (certify tier, five mixture-blocked folds), exactly as the 2026-12-08 published-harm rows were. No new
training runs are needed, which matters because the swarm data is no longer in GCS.

Each law is reduced to one fixed model size and token budget, written per task t over the M = 39 bucket weights w,
the bucket epochs E_i, and p_i = P_i / D, the bucket's pool as a fraction of the proxy's tokens (the panel's
inventory is D / P_i). The equations were read from the papers (scratchpad papers/, 2026-12-10); every choice below
that the paper does not make is marked "ours".

- Shukor et al. (2025), additive law at fixed (N, D) (their App. B.1): f = E + 1 / sum_i C_i w_i^gamma_i, with
  C, gamma > 0 (positivity is ours). 79 parameters.
- Sedova et al. (2026), L_fix (their Eq. 5.3) generalized to many buckets (ours): f = E + A V^-alpha + sum_i g_i w_i,
  V = sum_i tau_i u_i, u_i = min(w_i, p_i) + p_i r1 (1 - exp(-(E_i - 1)_+ / r1)). The paper has one scarce source and
  one generic source; per-bucket tau (softmax, so A carries the scale) and g (one fixed at zero, since a common shift is
  absorbed by E) are ours, as is u_i = w_i below one epoch (the paper states the law only from one pass). 80
  parameters. The only law here whose loss can rise with one bucket's weight.
- InfoLaw (Liu et al., 2026), Eq. 5-6 with a free information density per bucket (ours; the paper's one-parameter
  density assumes quality-ranked slices of one source): f = a * info^-b, info = sum_i f_i p_i min(E_i, 1)
  (1 - exp(-kappa max(E_i, 1))), f = softmax. Repetition saturates the benefit but never harms. 41 parameters.
- CAMEL (Li et al., 2026), Theorem 2.2 at fixed capacity: f = C + sum_l K_l <t_l, w>^-alpha_l with k = 3 latent
  domains whose profiles t are fitted per task (ours; the paper shares them across benchmarks and chose k = 5; k = 2
  collapses to one index, since the two shares sum to one). 85 parameters.
- AutoScale (Kang et al., 2025), the per-domain law of its direct data optimization at fixed budget, with Theorem 1's
  amplitudes (ours, so the fit does not depend on the token unit): f = c + sum_i B_i (n_i + w_i)^-g_i, n_i the
  equivalent data from other domains as a fraction of D. 118 parameters.

BiMix is not fitted: it predicts each domain's loss from that domain's own share, and our tasks have no home bucket.
Ye et al.'s law is Olmix's regression, which the table already has.

Every law is fitted per task with the Huber loss used for Olmix (delta 0.02 BPB) by multistart L-BFGS-B on analytic
gradients; the papers use Huber or least squares with multistart or basin hopping, and none regularizes.

usage, from the repository root:
  OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 uv run python -m \
    experiments.domain_phase_mix.exploratory.two_phase_many.related_work_mixing_laws_20261210 smoke
  ... related_work_mixing_laws_20261210 screen --workers 12
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import importlib
import json
import time
from enum import StrEnum
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    benchmark_single_phase_observatory_20260902 as bench,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    screen_mariner_harm_forms_20260917 as screen_runner,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    single_phase_observatory_models_20260902 as base,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    single_phase_observatory_registry_20260902 as registry,
)

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "reference_outputs/related_work_mixing_laws_20261210"
MODULE_NAME = "experiments.domain_phase_mix.exploratory.two_phase_many.related_work_mixing_laws_20261210"
HUBER_DELTA = 0.02  # BPB; the Olmix fit's delta (olmix_loglinear_fit.DEFAULT_HUBER_DELTA)
N_STARTS = 8
MAX_ITER = 15000  # enough for most starts to converge; 3000 left AutoScale short (2026-12-10 check)
CAMEL_K = 3  # latent domains; the paper chose 5 by ablation, and 2 collapses to one index because shares sum to one
LOG_BOUND = 20.0  # bound on log-parameterized amplitudes and scales
EXPONENT_LOG_BOUND = (-10.0, 3.0)  # exponents between e^-10 and about 20
SHARE_FLOOR = 1e-9  # keeps powers of zero shares finite


class Law(StrEnum):
    SHUKOR = "shukor_additive"
    SEDOVA = "sedova_multibucket"
    INFOLAW = "infolaw_free_density"
    CAMEL = "camel_k3"
    AUTOSCALE = "autoscale_amplitudes"


DISPLAY = {
    Law.SHUKOR: "Shukor et al. additive law",
    Law.SEDOVA: "Sedova et al. law, per bucket",
    Law.INFOLAW: "InfoLaw, free densities",
    Law.CAMEL: "CAMEL, three latent domains",
    Law.AUTOSCALE: "AutoScale per-domain law",
}


@dataclasses.dataclass(frozen=True)
class Inputs:
    """The rows a law sees: weights, epochs, and each bucket's pool as a fraction of the proxy's tokens."""

    weights: np.ndarray
    epochs: np.ndarray
    pool: np.ndarray  # p_i = P_i / D, one per bucket

    @classmethod
    def from_features(cls, features: base.Features, rows: np.ndarray) -> Inputs:
        return cls(features.weights[rows], features.exposures[rows], 1.0 / features.inventory)


def _softmax(z: np.ndarray) -> np.ndarray:
    return np.exp(z - logsumexp(z))


def _clip_log(values: np.ndarray) -> np.ndarray:
    return np.clip(values, -LOG_BOUND, LOG_BOUND)


def _clip_exponent(values: np.ndarray) -> np.ndarray:
    return np.clip(values, *EXPONENT_LOG_BOUND)


# Each law maps a parameter vector to predictions and their Jacobian (rows x parameters).


def shukor(theta: np.ndarray, x: Inputs) -> tuple[np.ndarray, np.ndarray]:
    m = x.weights.shape[1]
    floor, log_c, log_g = theta[0], _clip_log(theta[1 : 1 + m]), _clip_exponent(theta[1 + m :])
    c, g = np.exp(log_c), np.exp(log_g)
    w = np.maximum(x.weights, 0.0)
    positive = w > 0
    log_w = np.log(np.where(positive, w, 1.0))
    terms = np.where(positive, c * np.exp(g * log_w), 0.0)
    s = np.maximum(terms.sum(axis=1), SHARE_FLOOR)
    prediction = floor + 1.0 / s
    d_s = -1.0 / s**2
    jacobian = np.empty((len(w), len(theta)))
    jacobian[:, 0] = 1.0
    jacobian[:, 1 : 1 + m] = d_s[:, None] * terms
    jacobian[:, 1 + m :] = d_s[:, None] * terms * log_w * g
    return prediction, jacobian


def _sedova_parts(theta: np.ndarray, x: Inputs):
    m = x.weights.shape[1]
    floor, log_a, log_r1 = theta[0], _clip_log(theta[1]), _clip_log(theta[3])
    log_alpha = _clip_exponent(theta[2])
    z = np.concatenate([[0.0], theta[4 : 3 + m]])
    linear = np.concatenate([[0.0], theta[3 + m :]])
    tau = _softmax(z)
    a, alpha, r1 = np.exp(log_a), np.exp(log_alpha), np.exp(log_r1)
    over = np.maximum(x.epochs - 1.0, 0.0)
    decay = np.exp(-over / r1)
    u = np.minimum(x.weights, x.pool) + x.pool * r1 * (1.0 - decay)
    v = np.maximum(u @ tau, SHARE_FLOOR)
    return floor, a, alpha, r1, tau, linear, over, decay, u, v


def sedova(theta: np.ndarray, x: Inputs) -> tuple[np.ndarray, np.ndarray]:
    m = x.weights.shape[1]
    floor, a, alpha, r1, tau, linear, over, decay, u, v = _sedova_parts(theta, x)
    power = a * v**-alpha
    prediction = floor + power + x.weights @ linear
    d_v = -alpha * power / v
    du_dr1 = x.pool * ((1.0 - decay) - (over / r1) * decay)
    jacobian = np.empty((len(v), len(theta)))
    jacobian[:, 0] = 1.0
    jacobian[:, 1] = power
    jacobian[:, 2] = -power * np.log(v) * alpha
    jacobian[:, 3] = d_v * (du_dr1 @ tau) * r1
    jacobian[:, 4 : 3 + m] = d_v[:, None] * tau[1:] * (u[:, 1:] - v[:, None])
    jacobian[:, 3 + m :] = x.weights[:, 1:]
    return prediction, jacobian


def infolaw(theta: np.ndarray, x: Inputs) -> tuple[np.ndarray, np.ndarray]:
    m = x.weights.shape[1]
    log_scale, log_kappa = _clip_log(theta[0]), _clip_log(theta[2])
    log_b = _clip_exponent(theta[1])
    density = _softmax(np.concatenate([[0.0], theta[3 : 2 + m]]))
    b, kappa = np.exp(log_b), np.exp(log_kappa)
    seen = x.pool * np.minimum(x.epochs, 1.0)
    passes = np.maximum(x.epochs, 1.0)
    saturation = np.exp(-kappa * passes)
    q = seen * (1.0 - saturation)
    info = np.maximum(q @ density, SHARE_FLOOR)
    prediction = np.exp(log_scale) * info**-b
    d_info = -b * prediction / info
    jacobian = np.empty((len(info), len(theta)))
    jacobian[:, 0] = prediction
    jacobian[:, 1] = -prediction * np.log(info) * b
    jacobian[:, 2] = d_info * ((seen * saturation * passes) @ density) * kappa
    jacobian[:, 3 : 2 + m] = d_info[:, None] * density[1:] * (q[:, 1:] - info[:, None])
    return prediction, jacobian


def camel(theta: np.ndarray, x: Inputs) -> tuple[np.ndarray, np.ndarray]:
    """C + sum_l K_l <t_l, w>^-alpha_l over k = 3 latent domains; each bucket's profile t_{., j} is a softmax."""
    m = x.weights.shape[1]
    floor = theta[0]
    log_k = _clip_log(theta[1 : 1 + CAMEL_K])
    log_a = _clip_exponent(theta[1 + CAMEL_K : 1 + 2 * CAMEL_K])
    logits = np.concatenate([np.zeros((m, 1)), theta[1 + 2 * CAMEL_K :].reshape(m, CAMEL_K - 1)], axis=1)
    profile = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))  # bucket x latent domain, rows sum to one
    shares = np.clip(x.weights @ profile, SHARE_FLOOR, None)  # rows x latent domain
    k, a = np.exp(log_k), np.exp(log_a)
    terms = k * shares**-a
    prediction = floor + terms.sum(axis=1)
    d_share = -a * terms / shares  # rows x latent domain
    jacobian = np.empty((len(shares), len(theta)))
    jacobian[:, 0] = 1.0
    jacobian[:, 1 : 1 + CAMEL_K] = terms
    jacobian[:, 1 + CAMEL_K : 1 + 2 * CAMEL_K] = -terms * np.log(shares) * a
    # d share_l / d logit_{j, n} = w_j t_{j, l} (delta_{l n} - t_{j, n}), for the free columns n = 1 .. k - 1
    for n in range(1, CAMEL_K):
        weighted = x.weights * profile[:, n]  # rows x bucket: w_j t_{j, n}
        block = d_share[:, n][:, None] * weighted - (d_share @ profile.T) * weighted
        jacobian[:, 1 + 2 * CAMEL_K + (n - 1) :: CAMEL_K - 1][:, :m] = block
    return prediction, jacobian


def autoscale(theta: np.ndarray, x: Inputs) -> tuple[np.ndarray, np.ndarray]:
    m = x.weights.shape[1]
    floor = theta[0]
    log_b, log_n = (_clip_log(theta[1 + k * m : 1 + (k + 1) * m]) for k in range(2))
    log_n = np.maximum(log_n, EXPONENT_LOG_BOUND[0])  # equivalent data of at least e^-10 of the budget
    log_g = _clip_exponent(theta[1 + 2 * m :])
    b, n, g = np.exp(log_b), np.exp(log_n), np.exp(log_g)
    base_data = n + np.maximum(x.weights, 0.0)
    terms = b * base_data**-g
    prediction = floor + terms.sum(axis=1)
    jacobian = np.empty((len(base_data), len(theta)))
    jacobian[:, 0] = 1.0
    jacobian[:, 1 : 1 + m] = terms
    jacobian[:, 1 + m : 1 + 2 * m] = -g * terms / base_data * n
    jacobian[:, 1 + 2 * m :] = -terms * np.log(base_data) * g
    return prediction, jacobian


LAW_FUNCTIONS = {
    Law.SHUKOR: shukor,
    Law.SEDOVA: sedova,
    Law.INFOLAW: infolaw,
    Law.CAMEL: camel,
    Law.AUTOSCALE: autoscale,
}


def parameter_count(law: Law, m: int) -> int:
    return {
        Law.SHUKOR: 1 + 2 * m,
        Law.SEDOVA: 4 + 2 * (m - 1),
        Law.INFOLAW: 3 + (m - 1),
        Law.CAMEL: 1 + 2 * CAMEL_K + (CAMEL_K - 1) * m,
        Law.AUTOSCALE: 1 + 3 * m,
    }[law]


def initial_parameters(law: Law, x: Inputs, response: np.ndarray, rng: np.random.Generator, jitter: float) -> np.ndarray:
    """A deterministic start that matches the mean response, perturbed by `jitter` for the other starts."""
    m = x.weights.shape[1]
    low, mean = float(response.min()), float(response.mean())
    floor = low - 0.25 * (mean - low + 1e-3)
    gap = max(mean - floor, 1e-3)
    if law is Law.SHUKOR:
        theta = np.concatenate([[floor], np.full(m, np.log(1.0 / gap)), np.zeros(m)])
    elif law is Law.SEDOVA:
        alpha, r1 = 0.5, 1.0
        u = np.minimum(x.weights, x.pool) + x.pool * r1 * (1.0 - np.exp(-np.maximum(x.epochs - 1.0, 0.0) / r1))
        v = float(np.mean(u.mean(axis=1)))
        theta = np.concatenate(
            [
                [floor, np.log(gap) + alpha * np.log(max(v, SHARE_FLOOR)), np.log(alpha), np.log(r1)],
                np.zeros(m - 1),
                np.zeros(m - 1),
            ]
        )
    elif law is Law.INFOLAW:
        b, kappa = 0.05, 1.0
        q = x.pool * np.minimum(x.epochs, 1.0) * (1.0 - np.exp(-kappa * np.maximum(x.epochs, 1.0)))
        info = float(np.mean(q.mean(axis=1)))
        theta = np.concatenate(
            [[np.log(mean) + b * np.log(max(info, SHARE_FLOOR)), np.log(b), np.log(kappa)], np.zeros(m - 1)]
        )
    elif law is Law.CAMEL:
        theta = np.concatenate(
            [
                [floor],
                np.full(CAMEL_K, np.log(gap / (2 * CAMEL_K))),
                np.full(CAMEL_K, np.log(0.5)),
                rng.normal(0.0, 0.1, size=m * (CAMEL_K - 1)),
            ]
        )
    else:
        theta = np.concatenate(
            [[floor], np.full(m, np.log(gap / (2 * m))), np.full(m, np.log(0.05)), np.full(m, np.log(0.3))]
        )
    if jitter:
        theta = theta + rng.normal(0.0, jitter, size=theta.shape)
        if law in (Law.SHUKOR, Law.CAMEL, Law.AUTOSCALE, Law.SEDOVA):
            theta[0] = floor  # keep the floor below the data
    return theta


def huber_objective(theta: np.ndarray, law: Law, x: Inputs, response: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean Huber loss in units of delta^2, so its gradient is far above L-BFGS-B's tolerances (same minimizer)."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        prediction, jacobian = LAW_FUNCTIONS[law](theta, x)
    residual = prediction - response
    magnitude = np.abs(residual)
    inside = magnitude <= HUBER_DELTA
    loss = np.where(inside, 0.5 * residual**2, HUBER_DELTA * (magnitude - 0.5 * HUBER_DELTA))
    psi = np.where(inside, residual, HUBER_DELTA * np.sign(residual))
    if not np.all(np.isfinite(prediction)):
        return float("inf"), np.zeros_like(theta)
    scale = HUBER_DELTA**2
    gradient = jacobian.T @ psi / (len(response) * scale)
    if not np.all(np.isfinite(gradient)):
        return float("inf"), np.zeros_like(theta)
    return float(loss.mean() / scale), gradient


def fit_law(law: Law, x: Inputs, response: np.ndarray, seed: int) -> tuple[np.ndarray, float, int]:
    """Multistart L-BFGS-B; returns the best parameters, their Huber loss, and how many starts converged."""
    rng = np.random.default_rng(seed)
    best_theta, best_loss, converged = None, float("inf"), 0
    for start in range(N_STARTS):
        theta0 = initial_parameters(law, x, response, rng, 0.0 if start == 0 else 0.5)
        result = minimize(
            huber_objective,
            theta0,
            args=(law, x, response),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": MAX_ITER, "gtol": 1e-10, "ftol": 1e-15},
        )
        converged += int(result.success)
        if np.isfinite(result.fun) and result.fun < best_loss:
            best_theta, best_loss = np.asarray(result.x, dtype=float), float(result.fun) * HUBER_DELTA**2
    if best_theta is None:
        raise RuntimeError(f"{law}: no start reached a finite loss")
    return best_theta, best_loss, converged


@dataclasses.dataclass(frozen=True)
class LawModel:
    """One published mixing law at fixed scale, fitted per task (the benchmark's single-phase model protocol)."""

    model_id: str
    law: Law

    def fit(self, features: base.Features, response: np.ndarray, train: np.ndarray, inner, seed: int) -> base.Fitted:
        del inner
        x = Inputs.from_features(features, train)
        theta, loss, converged = fit_law(self.law, x, response[train], seed)
        count = parameter_count(self.law, features.buckets)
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
                "candidates": N_STARTS,
                "huber_loss": loss,
            },
        )

    def predict(self, fitted: base.Fitted, features: base.Features, rows: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            prediction, _ = LAW_FUNCTIONS[self.law](fitted.head, Inputs.from_features(features, rows))
        return prediction

    def nonlinear_dof(self, features: base.Features) -> int:
        return parameter_count(self.law, features.buckets)


MODELS = tuple(LawModel(f"rw1210_{law.value}", law) for law in Law)


def register_models() -> None:
    for model in MODELS:
        registry.ENTRY_BY_ID[model.model_id] = registry.ModelEntry(
            model.model_id,
            "reference",
            (),
            f"related_work_{model.law.value}",
            DISPLAY[model.law],
            registry._mechanisms(coordinate="weight", head="signed", estimator="huber_multistart"),
            "none",
            "none",
            f"multistart L-BFGS-B on analytic gradients ({N_STARTS} starts, Huber delta {HUBER_DELTA})",
            "none",
            registry._static(model),
            note=DISPLAY[model.law],
        )


def source_paths() -> tuple[Path, ...]:
    return tuple(dict.fromkeys((Path(__file__), *screen_runner.source_paths())))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Smoke test: every law on one component of each swarm, first fold.


def run_smoke() -> None:
    register_models()
    for panel_name in bench.THIRTY_NINE_BUCKET_PANELS:
        panel = bench.load_panel(panel_name)
        group = panel.groups[0]
        response = np.asarray(group.outcomes[:, 0], dtype=float)
        rows = np.arange(panel.features.rows)
        train, test = rows[rows % 5 != 0], rows[rows % 5 == 0]
        for model in MODELS:
            started = time.monotonic()
            fitted = model.fit(panel.features, response, train, None, 0)
            prediction = model.predict(fitted, panel.features, test)
            rmse = float(np.sqrt(np.mean((prediction - response[test]) ** 2)))
            print(
                json.dumps(
                    {
                        "panel": panel_name,
                        "component": group.components[0],
                        "model": model.model_id,
                        "seconds": round(time.monotonic() - started, 1),
                        "test_rmse": round(rmse, 5),
                        "converged_starts": fitted.diagnostics["converged_starts"],
                        "finite": bool(np.isfinite(prediction).all()),
                    }
                ),
                flush=True,
            )


# Screen: out-of-fold scores on all components, through the 2026-09-17 runner (as the 2026-12-08 harm rows).


def prepare_screen(output: Path) -> dict:
    panels = tuple(bench.load_panel(name) for name in bench.THIRTY_NINE_BUCKET_PANELS)
    current = json.loads(
        json.dumps(
            {
                "version": 1,
                "sources": {str(path.resolve()): digest(path) for path in source_paths()},
                "split_hash": bench.manifest_hash(bench.split_manifest(panels, 1)),
                "panel_inputs": {panel.name: panel.input_hashes for panel in panels},
                "models": [{"model_id": model.model_id, "law": model.law.value} for model in MODELS],
                "huber_delta": HUBER_DELTA,
                "n_starts": N_STARTS,
            }
        )
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "screen_manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != current:
            raise ValueError("Source, input or model identity changed; use a new output directory.")
    else:
        path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
    return current


@functools.cache
def initialize_screen_worker(output: Path) -> None:
    expected = json.loads((output / "screen_manifest.json").read_text())
    for path, checksum in expected["sources"].items():
        if digest(Path(path)) != checksum:
            raise ValueError(f"Source changed since registration: {path}")
    register_models()


def fit_screen_task(task: bench.FitTask, output: Path, split_hash: str) -> str:
    initialize_screen_worker(output)
    path = bench.shard_path(output, task)
    saved = bench.load_shard(path)
    if saved is not None and (str(saved.get("status", "")) != "ok" or not np.isfinite(saved["prediction"]).all()):
        path.rename(path.with_suffix(f".failed-{time.time_ns()}.npz"))
    return bench.fit_one(task, output, split_hash)


def run_parallel(function_name: str, tasks: list, workers: int, progress: Path) -> None:
    module = importlib.import_module(MODULE_NAME)
    started, counts = time.monotonic(), {}
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        results = joblib.Parallel(n_jobs=workers, return_as="generator_unordered")(
            joblib.delayed(getattr(module, function_name))(*task) for task in tasks
        )
        for index, status in enumerate(results, 1):
            counts[status] = counts.get(status, 0) + 1
            if index % 24 == 0 or index == len(tasks) or status == "failed":
                elapsed = time.monotonic() - started
                line = json.dumps(
                    {
                        "completed": index,
                        "total": len(tasks),
                        "elapsed": round(elapsed),
                        "eta": round(elapsed / index * (len(tasks) - index)),
                        **counts,
                    }
                )
                print(line, flush=True)
                with progress.open("a") as handle:
                    handle.write(line + "\n")


def run_screen(output: Path, workers: int, report_only: bool) -> None:
    register_models()
    manifest = prepare_screen(output)
    ids = tuple(model.model_id for model in MODELS)
    plan = dataclasses.replace(bench.tier_plan("certify", panels=bench.THIRTY_NINE_BUCKET_PANELS), curves=())
    tasks = bench.plan_tasks(plan, ids)
    tasks.sort(key=lambda task: (task.fold, task.component_index, task.panel, task.target, task.model_id))
    if not report_only:
        run_parallel(
            "fit_screen_task",
            [(task, output, manifest["split_hash"]) for task in tasks],
            workers,
            output / "progress.jsonl",
        )
    screen_runner.report(tasks, output, manifest["split_hash"], "certify")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("smoke", "screen"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.stage == "smoke":
        run_smoke()
    else:
        run_screen(args.output / "screen", args.workers, args.report_only)


if __name__ == "__main__":
    main()
