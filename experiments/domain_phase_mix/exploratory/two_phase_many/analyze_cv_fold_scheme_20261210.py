# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Mixture-blocked against random cross-validation folds on the Qwen3 360M/1.6B swarm (2026-12-10).

MARINER selects its shapes, ridge weight, and floor on three inner folds, and the paper scores every surrogate on five
outer folds. Both use mixture-blocked folds (k-means on square-root mixture weights). This analysis asks whether that
choice beats random folds in two measurable ways, using the frozen held-out set (proxy runs no fit ever saw) as truth:

A. Selection. Whole-swarm fits whose choices are made on blocked or on random inner folds, each over several fold
   seeds, scored on the held-out set by RMSE, Spearman, and top-1 regret of the aggregated objective (the measured
   loss of the held-out mixture with the lowest prediction, minus the lowest measured loss), on every held-out
   coordinate and on those below the best swarm run. Differences are paired bootstraps over held-out coordinates.
B. Estimation. Out-of-fold RMSE on the swarm under blocked or random outer folds (inner folds of the same kind),
   against the held-out RMSE of the matching whole-swarm fit: the scheme whose out-of-fold error is closer to the
   held-out error estimates the error on new mixtures better. MARINER and Olmix, so the effect on the comparison
   between surrogates is visible too.

Blocked seed 0 reproduces the observatory's folds (Table 10 and the paper's held-out fits).

usage: OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 uv run --offline --no-sync --with lightgbm==4.7.0 python -m \\
    experiments.domain_phase_mix.exploratory.two_phase_many.analyze_cv_fold_scheme_20261210 [--workers 12]
"""

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.domain_phase_mix.exploratory.two_phase_many import (  # noqa: E402
    benchmark_single_phase_observatory_20260902 as benchmark,
)

PANEL = "delphi_3e18_39bucket"
MODELS = {"MARINER": "weibull_softplus_unscaled@kappa_floor_link_flat15_nocap", "Olmix": "olmix_loglinear_taskwise"}
TARGETS = ("uncheatable", "table9")
SCHEMES = ("blocked", "random")
SELECTION_SEEDS = {"MARINER": 10, "Olmix": 2}  # Part A fold seeds per scheme
ESTIMATION_SEEDS = {"MARINER": 3, "Olmix": 2}  # Part B fold seeds per scheme
BOOTSTRAP = 2000
OUTPUT = SCRIPT_DIR / "reference_outputs" / "cv_fold_scheme_20261210"


def fold_labels(weights: np.ndarray, folds: int, scheme: str, seed: int) -> np.ndarray:
    if scheme == "blocked":
        return benchmark.olmix_benchmark.block_labels(weights, folds, seed)
    return np.random.default_rng(seed).permutation(np.arange(len(weights)) % folds)


def partition(panel, rows: np.ndarray, folds: int, scheme: str, seed: int) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Folds over ``rows``; the calibration (proportional) rows train in every fold and validate in none."""
    labels = fold_labels(panel.features.weights[rows], folds, scheme, seed)
    labels = benchmark.pin_calibration(labels, np.flatnonzero(np.isin(rows, benchmark.calibration_rows(panel))))
    return tuple((rows[labels != index], rows[labels == index]) for index in range(folds))


def inner_seed(scheme: str, seed: int) -> int:
    return benchmark.HELDOUT_INNER_SEED + seed if scheme == "blocked" else 7_000 + seed


def outer_seeds(scheme: str, seed: int, fold: int) -> tuple[int, int]:
    if scheme == "blocked":  # seed 0 is the observatory's repeat 0
        return benchmark.FOLD_SEED + 100 * seed, benchmark.FOLD_SEED + 10_000 * seed + 100 * fold
    return 11_000 + seed, 13_000 + 100 * seed + fold


def fit_whole(model: str, target: str, index: int, scheme: str, seed: int) -> dict:
    panel = benchmark.load_panel(PANEL)
    entry = benchmark.registry.ENTRY_BY_ID[MODELS[model]]
    group = panel.group(target)
    component = str(group.components[index])
    _bank, bank_features = benchmark.heldout_features(panel, target)
    features = dataclasses.replace(benchmark.registry.apply_transform(panel.features, entry), component=component)
    rows = np.arange(panel.rows)
    task = benchmark.FitTask(MODELS[model], PANEL, target, index, component, 0, 0)
    fitted_model = entry.build(features)
    fitted = fitted_model.fit(
        features,
        group.outcomes[:, index],
        rows,
        partition(panel, rows, 3, scheme, inner_seed(scheme, seed)),
        benchmark._seed(task),
    )
    query = benchmark.registry.apply_transform(bank_features, entry)
    prediction = np.asarray(fitted_model.predict(fitted, query, np.arange(len(_bank))), dtype=float)
    return {
        "part": "A",
        "model": model,
        "target": target,
        "index": index,
        "scheme": scheme,
        "seed": seed,
        "prediction": prediction,
        "shape": json.dumps(fitted.shape, sort_keys=True),
        "ridge": float(fitted.ridge),
    }


def fit_fold(model: str, target: str, index: int, scheme: str, seed: int) -> dict:
    """All five outer folds of one component; returns the out-of-fold prediction of every scored swarm row."""
    panel = benchmark.load_panel(PANEL)
    entry = benchmark.registry.ENTRY_BY_ID[MODELS[model]]
    group = panel.group(target)
    component = str(group.components[index])
    features = dataclasses.replace(benchmark.registry.apply_transform(panel.features, entry), component=component)
    rows = np.arange(panel.rows)
    oof = np.full(panel.rows, np.nan)
    outer_seed, _ = outer_seeds(scheme, seed, 0)
    for fold, (train, test) in enumerate(partition(panel, rows, benchmark.OUTER_FOLDS, scheme, outer_seed)):
        _, seed_inner = outer_seeds(scheme, seed, fold)
        task = benchmark.FitTask(MODELS[model], PANEL, target, index, component, seed, fold)
        fitted_model = entry.build(features)
        inner = partition(panel, train, benchmark.INNER_FOLDS, scheme, seed_inner)
        fitted = fitted_model.fit(features, group.outcomes[:, index], train, inner, benchmark._seed(task))
        oof[test] = np.asarray(fitted_model.predict(fitted, features, test), dtype=float)
    return {
        "part": "B",
        "model": model,
        "target": target,
        "index": index,
        "scheme": scheme,
        "seed": seed,
        "prediction": oof,
    }


def metrics(predicted: np.ndarray, measured: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(np.mean((predicted - measured) ** 2))),
        "spearman": float(stats.spearmanr(predicted, measured).statistic),
        "regret": float(measured[np.argmin(predicted)] - measured.min()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    panel = benchmark.load_panel(PANEL)
    tasks = []
    for model in MODELS:
        for target in TARGETS:
            for index in range(len(panel.group(target).components)):
                for scheme in SCHEMES:
                    tasks += [(fit_whole, model, target, index, scheme, s) for s in range(SELECTION_SEEDS[model])]
                    tasks += [(fit_fold, model, target, index, scheme, s) for s in range(ESTIMATION_SEEDS[model])]
    tasks.sort(key=lambda task: task[1] != "Olmix")  # the slow fits first
    log = (OUTPUT / "progress.log").open("w")
    started, results = time.monotonic(), []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        stream = Parallel(n_jobs=args.workers, return_as="generator_unordered", batch_size=1)(
            delayed(function)(*rest) for function, *rest in tasks
        )
        for done, result in enumerate(stream, start=1):
            results.append(result)
            if done % 20 == 0 or done == len(tasks):
                elapsed = time.monotonic() - started
                remaining = elapsed / done * (len(tasks) - done)
                log.write(f"{done}/{len(tasks)} done, {elapsed / 60:.1f} min, ETA {remaining / 60:.1f} min\n")
                log.flush()
    summarize(panel, results)


def summarize(panel, results: list[dict]) -> None:
    rng = np.random.default_rng(20_261_210)
    rows_a, rows_b, report = [], [], {}
    for target in TARGETS:
        group = panel.group(target)
        weights = group.aggregation_weights
        bank, _features = benchmark.heldout_features(panel, target)
        heldout = bank[benchmark.HELDOUT_TARGET_COLUMNS[target][1]].to_numpy(float)
        swarm = group.outcomes @ weights
        scored = np.setdiff1d(np.arange(panel.rows), benchmark.calibration_rows(panel))
        below = heldout < swarm[scored].min()
        for model in MODELS:
            for part, seeds in (("A", SELECTION_SEEDS[model]), ("B", ESTIMATION_SEEDS[model])):
                for scheme in SCHEMES:
                    for seed in range(seeds):
                        chosen = [
                            r
                            for r in results
                            if (r["part"], r["model"], r["target"], r["scheme"], r["seed"])
                            == (part, model, target, scheme, seed)
                        ]
                        chosen.sort(key=lambda r: r["index"])
                        assert len(chosen) == len(group.components), (part, model, target, scheme, seed)
                        aggregate = np.column_stack([r["prediction"] for r in chosen]) @ weights
                        if part == "A":
                            for subset, mask in (("all", np.ones_like(below)), ("below swarm", below)):
                                rows_a.append(
                                    {
                                        "target": target,
                                        "model": model,
                                        "scheme": scheme,
                                        "seed": seed,
                                        "subset": subset,
                                        "n": int(mask.sum()),
                                        **metrics(aggregate[mask], heldout[mask]),
                                    }
                                )
                            rows_a[-1]["_prediction"] = aggregate
                        else:
                            oof = metrics(aggregate[scored], swarm[scored])
                            rows_b.append(
                                {
                                    "target": target,
                                    "model": model,
                                    "scheme": scheme,
                                    "seed": seed,
                                    **{f"oof_{key}": value for key, value in oof.items()},
                                }
                            )
        # Part A paired bootstrap for MARINER: blocked minus random, metrics averaged over fold seeds.
        predictions = {
            scheme: np.array(
                [
                    r["_prediction"]
                    for r in rows_a
                    if r.get("_prediction") is not None
                    and (r["target"], r["model"], r["scheme"]) == (target, "MARINER", scheme)
                ]
            )
            for scheme in SCHEMES
        }
        for subset, mask in (("all", np.ones_like(below)), ("below swarm", below)):
            idx = np.flatnonzero(mask)
            draws = {key: [] for key in ("rmse", "spearman", "regret")}
            for _ in range(BOOTSTRAP):
                sample = rng.choice(idx, size=len(idx), replace=True)
                values = {s: [metrics(p[sample], heldout[sample]) for p in predictions[s]] for s in SCHEMES}
                for key in draws:
                    blocked = np.mean([v[key] for v in values["blocked"]])
                    draws[key].append(blocked - np.mean([v[key] for v in values["random"]]))
            point = {scheme: [metrics(p[idx], heldout[idx]) for p in predictions[scheme]] for scheme in SCHEMES}
            report[f"A/{target}/{subset}"] = {
                key: {
                    "blocked_mean": float(np.mean([v[key] for v in point["blocked"]])),
                    "blocked_seed_sd": float(np.std([v[key] for v in point["blocked"]], ddof=1)),
                    "random_mean": float(np.mean([v[key] for v in point["random"]])),
                    "random_seed_sd": float(np.std([v[key] for v in point["random"]], ddof=1)),
                    "difference_blocked_minus_random": float(
                        np.mean([v[key] for v in point["blocked"]]) - np.mean([v[key] for v in point["random"]])
                    ),
                    "ci95": [float(np.percentile(draws[key], 2.5)), float(np.percentile(draws[key], 97.5))],
                }
                for key in draws
            }
    for row in rows_a:
        row.pop("_prediction", None)
    table_a, table_b = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    heldout_rmse = (
        table_a[table_a.subset.eq("all")].groupby(["target", "model", "scheme"]).rmse.mean().rename("heldout_rmse")
    )
    estimation = (
        table_b.groupby(["target", "model", "scheme"])
        .agg(
            oof_rmse=("oof_rmse", "mean"),
            oof_rmse_seed_sd=("oof_rmse", "std"),
            oof_spearman=("oof_spearman", "mean"),
        )
        .join(heldout_rmse)
    )
    estimation["heldout_over_oof"] = estimation.heldout_rmse / estimation.oof_rmse
    table_a.to_csv(OUTPUT / "selection_by_seed.csv", index=False)
    table_b.to_csv(OUTPUT / "estimation_by_seed.csv", index=False)
    estimation.to_csv(OUTPUT / "estimation_summary.csv")
    (OUTPUT / "selection_summary.json").write_text(json.dumps(report, indent=1))
    print(estimation.round(4).to_string())
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
