# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Out-of-fold learning curves of Sedova et al.'s law, extended to every bucket, on Figure 7's subsets and folds.

Figure 7 (fig:r6) draws per-fold selection regret relative to a random pick from the learning-curve records of
MARINER, Olmix, both RegMix variants and the natural cubic spline (``regmix_oof_20260924``). This module fits the
fixed-scale Sedova et al. law of ``related_work_mixing_laws_20261210`` (per-bucket value weights and linear
penalties, eight-start L-BFGS-B on Olmix's Huber loss, with the compiled objective of ``sedova_law_jit_20261210``) on
the same twelve subset sizes, draws, pinned calibration run
and five mixture-blocked outer folds (``learning_curve_mariner_fits_20260908.cached_subset_design``), with the same
fit seeds. Figure 7 needs only out-of-fold predictions, so there is no whole-subset fit. Jobs run draw by draw, so
the first draws give a preview before the rest finish. Each job writes one record and is skipped on rerun; progress
with a Pacific ETA goes to ``progress.log``.

usage, from the repository root:
  OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 uv run python -m \
    experiments.domain_phase_mix.exploratory.two_phase_many.learning_curve_sedova_oof_20261210 verify
  ... run --draws 10 --workers 13
  ... metrics
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import importlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    benchmark_single_phase_observatory_20260902 as benchmark,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    learning_curve_mariner_fits_20260908 as fits,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    learning_curve_metrics_20260905 as metrics,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    related_work_mixing_laws_20261210 as laws,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    sedova_law_jit_20261210 as jit,
)

LOGGER = logging.getLogger("learning_curve_sedova")
MODULE_NAME = "experiments.domain_phase_mix.exploratory.two_phase_many.learning_curve_sedova_oof_20261210"
MODEL = "sedova"
LAW_MODEL = jit.FastSedova("rw1210_sedova_multibucket", laws.Law.SEDOVA)
OUTPUT_DIR = fits.OUTPUT_DIR / "sedova_oof_jit_20261210"
RECORD_DIR = OUTPUT_DIR / "records"
PACIFIC = ZoneInfo("America/Los_Angeles")


@dataclasses.dataclass(frozen=True)
class Job:
    target: str
    k: int
    draw: int
    chunk: int
    component_indices: tuple[int, ...]

    @property
    def label(self) -> str:
        return f"{self.target}/k{self.k:03d}/draw{self.draw:03d}/chunk{self.chunk:02d}"


def job_path(job: Job, record_dir: Path = RECORD_DIR) -> Path:
    return record_dir / job.target / f"k{job.k:03d}" / f"draw{job.draw:03d}_chunk{job.chunk:02d}.npz"


def enumerate_jobs(panel: benchmark.BenchPanel, draws: int) -> list[Job]:
    """Draw-major order, so every subset size of a draw finishes before the next draw starts."""
    jobs = []
    for draw in range(draws):
        for k in fits.SUBSET_SIZES:
            for target in fits.TARGETS:
                components = panel.group(target).components
                for chunk, indices in enumerate(fits.component_chunks(components)):
                    jobs.append(Job(target, k, draw, chunk, tuple(indices)))
    return jobs


def run_job(job: Job, record_dir: Path = RECORD_DIR) -> tuple[str, float]:
    """Fit one job's components in every outer fold and save their out-of-fold predictions."""
    path = job_path(job, record_dir)
    stored = benchmark.load_shard(path)
    if stored is not None and str(stored["status"]) == "ok":
        return "cached", 0.0
    started = time.monotonic()
    panel = benchmark.load_panel(fits.PANEL)
    group = panel.group(job.target)
    design = fits.cached_subset_design(job.k, job.draw)
    responses = np.asarray(group.outcomes[:, list(job.component_indices)], dtype=float)
    position = np.full(panel.rows, -1)
    position[design.rows] = np.arange(design.k)
    oof = np.full((design.k, len(job.component_indices)), np.nan)
    converged = np.zeros((fits.OUTER_FOLDS, len(job.component_indices)), dtype=int)
    for fold in range(fits.OUTER_FOLDS):
        train, inner, test = design.fit_rows(fold)
        for column, index in enumerate(job.component_indices):
            features = dataclasses.replace(panel.features, component=group.components[index])
            seed = fits.fit_seed(job.target, index, job.draw, fold)
            fitted = LAW_MODEL.fit(features, responses[:, column], train, inner, seed)
            oof[position[test], column] = LAW_MODEL.predict(fitted, features, test)
            converged[fold, column] = int(fitted.diagnostics["converged_starts"])
    if not np.isfinite(oof).all():
        raise ValueError(f"{job.label}: non-finite out-of-fold prediction")
    benchmark.atomic_save(
        path,
        {
            "status": "ok",
            "target": job.target,
            "k": job.k,
            "draw": job.draw,
            "chunk": job.chunk,
            "component_indices": np.asarray(job.component_indices),
            "rows": design.rows,
            "outer_labels": design.outer_labels,
            "oof_prediction": oof,
            "converged_starts": converged,
            "elapsed": time.monotonic() - started,
        },
    )
    return "fitted", time.monotonic() - started


def run_jobs(jobs: list[Job], workers: int) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log = OUTPUT_DIR / "progress.log"
    started = time.monotonic()
    done = fitted = 0
    draws_left = {job.draw for job in jobs}
    remaining = {draw: sum(1 for job in jobs if job.draw == draw) for draw in draws_left}
    results = Parallel(n_jobs=workers, return_as="generator_unordered")(delayed(_run_labelled)(job) for job in jobs)
    for job, status, _seconds in results:
        done += 1
        fitted += status == "fitted"
        remaining[job.draw] -= 1
        elapsed = time.monotonic() - started
        rate = elapsed / max(fitted, 1)
        left = sum(remaining.values())
        eta = datetime.datetime.now(PACIFIC) + datetime.timedelta(seconds=rate * left)
        line = (
            f"{datetime.datetime.now(PACIFIC):%H:%M} {done}/{len(jobs)} jobs ({status} {job.label}); "
            f"elapsed {elapsed / 60:.0f} min; projected finish {eta:%a %H:%M} PT"
        )
        if remaining[job.draw] == 0:
            line += f"; draw {job.draw} complete"
        with log.open("a") as handle:
            handle.write(line + "\n")


def _run_labelled(job: Job) -> tuple[Job, str, float]:
    status, seconds = run_job(job)
    return job, status, seconds


def oof_matrix(panel: benchmark.BenchPanel, target: str, k: int, draw: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All components' out-of-fold predictions for one subset, or raise if a chunk is missing."""
    group = panel.group(target)
    chunks = fits.component_chunks(group.components)
    oof = np.full((k, len(group.components)), np.nan)
    rows = labels = None
    for chunk, indices in enumerate(chunks):
        payload = benchmark.load_shard(job_path(Job(target, k, draw, chunk, tuple(indices))))
        if payload is None or str(payload["status"]) != "ok":
            raise FileNotFoundError(f"{target} k={k} draw={draw} chunk={chunk} has no record")
        oof[:, list(indices)] = payload["oof_prediction"]
        rows, labels = payload["rows"], payload["outer_labels"]
    return oof, np.asarray(rows), np.asarray(labels)


def metric_rows(draws: int) -> pd.DataFrame:
    """Per-fold and fold-mean out-of-fold rows in the layout of the study's metrics_long.csv."""
    panel = benchmark.load_panel(fits.PANEL)
    rows: list[dict[str, Any]] = []
    for target in fits.TARGETS:
        group = panel.group(target)
        repeat_sd = panel.repeat_sd.get(target, float("nan"))
        basin = np.zeros(panel.rows, dtype=bool)
        basin[panel.basin_rows(target)] = True
        for k in fits.SUBSET_SIZES:
            for draw in range(draws):
                try:
                    oof, subset, labels = oof_matrix(panel, target, k, draw)
                except FileNotFoundError:
                    continue
                observed = group.aggregate[subset]
                predicted = oof @ group.aggregation_weights
                common = {"target": target, "model": MODEL, "k": k, "draw": draw, "evaluation": "oof"}
                rows.append(
                    common
                    | {"stratum": "pooled", "fold": -1}
                    | metrics.scored(observed, predicted, basin[subset], repeat_sd)
                )
                folds = []
                for fold in range(fits.OUTER_FOLDS):
                    mask = labels == fold
                    folds.append(
                        common
                        | {"stratum": "fold", "fold": fold}
                        | metrics.scored(observed[mask], predicted[mask], basin[subset][mask], repeat_sd)
                    )
                rows.extend(folds)
                frame = pd.DataFrame(folds)
                numeric = [c for c in frame.columns if c not in common and c not in ("stratum", "fold")]
                rows.append(common | {"stratum": "fold_mean", "fold": -1} | {c: float(frame[c].mean()) for c in numeric})
    return pd.DataFrame(rows)


def verify() -> None:
    """One small job per target into a scratch directory, then its metric rows."""
    panel = benchmark.load_panel(fits.PANEL)
    scratch = OUTPUT_DIR / "verify_records"
    for target in fits.TARGETS:
        indices = tuple(fits.component_chunks(panel.group(target).components)[0][:2])
        job = Job(target, 20, 0, 0, indices)
        status, seconds = run_job(job, scratch)
        payload = benchmark.load_shard(job_path(job, scratch))
        assert payload is not None and str(payload["status"]) == "ok"
        print(
            json.dumps(
                {
                    "job": job.label,
                    "status": status,
                    "seconds": round(seconds, 1),
                    "finite": bool(np.isfinite(payload["oof_prediction"]).all()),
                    "converged_starts_min": int(payload["converged_starts"].min()),
                }
            )
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify")
    run = commands.add_parser("run")
    run.add_argument("--draws", type=int, default=10)
    run.add_argument("--workers", type=int, default=13)
    score = commands.add_parser("metrics")
    score.add_argument("--draws", type=int, default=10)
    args = parser.parse_args()
    if args.command == "verify":
        verify()
        return
    if args.command == "run":
        panel = benchmark.load_panel(fits.PANEL)
        run_jobs(enumerate_jobs(panel, args.draws), args.workers)
        return
    frame = metric_rows(args.draws)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_DIR / "metrics_long.csv", index=False)
    means = frame[frame.stratum.eq("fold_mean")]
    print(means.groupby(["target", "k"]).size().to_string())


if __name__ == "__main__":
    # Run through the importable module so loky workers unpickle jobs and functions by reference.
    importlib.import_module(MODULE_NAME).main()
