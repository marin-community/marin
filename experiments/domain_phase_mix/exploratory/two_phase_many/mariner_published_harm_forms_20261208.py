# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Refit MARINER with two published-style harm terms on the archived 39-bucket swarms.

MARINER models harm with a squared softplus hinge in log epochs. The
2026-09-17 screen (mariner_harm_screen_models_20260917.py) tested 18 harm curves of our own design; this adds the two
closest forms from prior work, each inside MARINER's log deficit with its Weibull benefit, nonnegative amplitudes,
fitted floor, and shape and ridge search:

- Lovelace et al. (2026) charge repetition a power of the number of repeats, P * R^delta with R = epochs - 1. Here the
  harm is (E - 1)_+^p for p in {1, 1.5, 2}, divided by one constant per fit (the root mean square of its nonzero values
  over the fitted runs, an input-only quantity) so the shared ridge treats it like MARINER's harm. One unscaled p = 2
  variant checks that scaling does not drive the result.
- A threshold-free quadratic in log epochs, log(1 + E)^2, asks whether MARINER's fitted onset earns its parameter.

Two stages reuse the frozen harnesses:
  screen: out-of-fold scores on all 58 components of the three swarms (screen_mariner_harm_forms_20260917.py's
          certify tier, five mixture-blocked folds);
  banks:  full-swarm fits scored by which archived measured mixture each model selects
          (validate_mariner_policy_banks_20260917.py).

usage, from the repository root:
  OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 uv run python -m \
    experiments.domain_phase_mix.exploratory.two_phase_many.mariner_published_harm_forms_20261208 screen --workers 8
  ... mariner_published_harm_forms_20261208 banks --workers 4
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    benchmark_single_phase_observatory_20260902 as bench,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    mariner_harm_screen_models_20260917 as screen_models,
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
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    validate_mariner_policy_banks_20260917 as banks,
)

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "reference_outputs/mariner_published_harm_forms_20261208"
MODULE_NAME = "experiments.domain_phase_mix.exploratory.two_phase_many.mariner_published_harm_forms_20261208"
MODULE_SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
CandidateSpec = screen_models.CandidateSpec  # constructor alias; annotations name the class
CONTROL_ID = "pf1208_mariner"


def repeat_power_harm(exposure: np.ndarray, power: float) -> np.ndarray:
    """Lovelace et al.'s basis: a power of the repeats beyond the first pass, zero for one pass or less."""
    return np.maximum(np.asarray(exposure, dtype=float) - 1.0, 0.0) ** power


def nonzero_rms(values: np.ndarray) -> float:
    active = values[values > 0]
    return float(np.sqrt(np.mean(active**2))) if active.size else 1.0


def repeat_power_design(features: base.Features, shape: base.Shape, params) -> base.Design:
    settings = dict(params)
    harm = repeat_power_harm(features.exposures, settings["harm_power"]) / settings["scale"]
    return screen_models._design(screen_models._benefit(features, shape), harm)


def log_quadratic_design(features: base.Features, shape: base.Shape, params) -> base.Design:
    del params
    harm = np.log1p(np.maximum(features.exposures, 0.0)) ** 2
    return screen_models._design(screen_models._benefit(features, shape), harm)


def candidate_specs() -> tuple[screen_models.CandidateSpec, ...]:
    """The control reproduces canonical MARINER; the others replace only its harm term."""
    two_shapes = ("rate", "power")
    reduced_cost = "28 shapes x 5 ridges; canonical fitted floor"
    specs = [
        CandidateSpec(
            CONTROL_ID,
            "MARINER centered control",
            "control",
            "h=s^2-s(0)^2",
            "168 shapes x 5 ridges; canonical fitted floor",
            "Must reproduce the 2026-09-17 control's scores.",
            (("harm_power", 2.0),),
            ("rate", "power", "threshold"),
            screen_models.log_harm_design,
        )
    ]
    for power, tag in ((1.0, "1"), (1.5, "15"), (2.0, "2")):
        specs.append(
            CandidateSpec(
                f"pf1208_repeat_power_p{tag}",
                f"Repeat power p={power:g} (Lovelace et al.)",
                "published",
                f"h=(E-1)_+^{power:g}/rms",
                reduced_cost,
                "Worse ranking or selection than the squared log hinge.",
                (("harm_power", power), ("scaled", 1.0)),
                two_shapes,
                repeat_power_design,
            )
        )
    specs.extend(
        (
            CandidateSpec(
                "pf1208_repeat_power_p2_unscaled",
                "Repeat power p=2, unscaled",
                "sensitivity",
                "h=(E-1)_+^2",
                reduced_cost,
                "Differs from the scaled p=2 fit only through the effective ridge.",
                (("harm_power", 2.0), ("scaled", 0.0)),
                two_shapes,
                repeat_power_design,
            ),
            CandidateSpec(
                "pf1208_log_quadratic",
                "Quadratic in log epochs, no threshold",
                "threshold",
                "h=log(1+E)^2",
                reduced_cost,
                "Ties or beats MARINER, so the fitted onset does not earn its parameter.",
                (),
                two_shapes,
                log_quadratic_design,
            ),
        )
    )
    return tuple(specs)


def build_model(spec: screen_models.CandidateSpec, features: base.Features) -> base.FittedFloorModel:
    """As in the 2026-09-17 screen; the repeat-power scale is fixed from the fitted runs' exposures (no labels)."""
    frozen = registry.ENTRY_BY_ID[registry.FROZEN_ID].build(features)
    if not isinstance(frozen, base.FittedFloorModel) or not isinstance(frozen.base, base.GridModel):
        raise TypeError("the screen requires the frozen fitted-floor grid model")
    params = spec.variant_params
    settings = dict(params)
    if "scaled" in settings:
        scale = nonzero_rms(repeat_power_harm(features.exposures, settings["harm_power"])) if settings["scaled"] else 1.0
        params = (*params, ("scale", scale))
    identity = (spec, params, MODULE_SOURCE_HASH)

    def builder(query: base.Features, shape: base.Shape) -> base.Design:
        candidate, frozen_params, _ = identity
        return candidate.design_function(query, shape, frozen_params)

    distinct = {tuple((key, float(shape[key])) for key in spec.shape_keys): None for shape in frozen.base.shapes}
    grid = dataclasses.replace(
        frozen.base,
        model_id=spec.model_id,
        builder=builder,
        shapes=tuple(dict(shape) for shape in distinct),
        shape_dof=len(spec.shape_keys),
    )
    return dataclasses.replace(frozen, base=grid)


# Stage 1: out-of-fold screen on all components, through the 2026-09-17 runner's helpers.


def register_candidates() -> None:
    parent = registry.ENTRY_BY_ID[registry.FROZEN_ID]
    for spec in candidate_specs():
        registry.ENTRY_BY_ID[spec.model_id] = dataclasses.replace(
            parent,
            model_id=spec.model_id,
            role="ablation",
            parent=registry.FROZEN_ID,
            build=functools.partial(build_model, spec),
            note=spec.equation,
        )


def source_paths() -> tuple[Path, ...]:
    return tuple(dict.fromkeys((Path(__file__), *screen_runner.source_paths(), Path(banks.__file__))))


def prepare_screen(output: Path) -> dict:
    panels = tuple(bench.load_panel(name) for name in bench.THIRTY_NINE_BUCKET_PANELS)
    current = {
        "version": 1,
        "sources": {str(path.resolve()): screen_runner.digest(path) for path in source_paths()},
        "split_hash": bench.manifest_hash(bench.split_manifest(panels, 1)),
        "panel_inputs": {panel.name: panel.input_hashes for panel in panels},
        "candidates": [
            {key: value for key, value in dataclasses.asdict(spec).items() if key != "design_function"}
            for spec in candidate_specs()
        ],
    }
    current = json.loads(json.dumps(current))
    output.mkdir(parents=True, exist_ok=True)
    path = output / "screen_manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != current:
            raise ValueError("Source, input or candidate identity changed; use a new output directory.")
    else:
        path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
    return current


@functools.cache
def initialize_screen_worker(output: Path) -> None:
    expected = json.loads((output / "screen_manifest.json").read_text())
    for path, checksum in expected["sources"].items():
        if screen_runner.digest(Path(path)) != checksum:
            raise ValueError(f"Source changed since registration: {path}")
    register_candidates()


def fit_screen_task(task: bench.FitTask, output: Path, split_hash: str) -> str:
    initialize_screen_worker(output)
    path = bench.shard_path(output, task)
    saved = bench.load_shard(path)
    if saved is not None and (str(saved.get("status", "")) != "ok" or not np.isfinite(saved["prediction"]).all()):
        path.rename(path.with_suffix(f".failed-{time.time_ns()}.npz"))
    return bench.fit_one(task, output, split_hash)


def run_parallel(function_name: str, tasks: list, workers: int) -> None:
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
                eta = elapsed / index * (len(tasks) - index)
                print(
                    json.dumps(
                        {"completed": index, "total": len(tasks), "elapsed": round(elapsed), "eta": round(eta), **counts}
                    ),
                    flush=True,
                )


def run_screen(output: Path, workers: int, report_only: bool) -> None:
    register_candidates()
    manifest = prepare_screen(output)
    ids = tuple(spec.model_id for spec in candidate_specs())
    plan = dataclasses.replace(bench.tier_plan("certify", panels=bench.THIRTY_NINE_BUCKET_PANELS), curves=())
    tasks = bench.plan_tasks(plan, ids)
    tasks.sort(key=lambda task: (task.fold, task.component_index, task.panel, task.target, task.model_id))
    if not report_only:
        run_parallel("fit_screen_task", [(task, output, manifest["split_hash"]) for task in tasks], workers)
    screen_runner.report(tasks, output, manifest["split_hash"], "certify")


# Stage 2: selection among archived measured mixtures, through the 2026-09-17 bank replay. Its functions read their
# model list, candidate module and source list from module globals, so each process points them here first.

BANK_MODEL_IDS = (
    CONTROL_ID,
    "pf1208_repeat_power_p1",
    "pf1208_repeat_power_p15",
    "pf1208_repeat_power_p2",
    "pf1208_repeat_power_p2_unscaled",
    "pf1208_log_quadratic",
)


def point_bank_replay_here(output: Path) -> None:
    banks.candidates = sys.modules[__name__]
    banks.MODEL_IDS = BANK_MODEL_IDS
    banks.OUTPUT = output
    banks.screen = sys.modules[__name__]


def fit_bank_component(model_id: str, panel_name: str, target: str, index: int, output: Path) -> str:
    point_bank_replay_here(output)
    return banks.fit_component(model_id, panel_name, target, index, output)


def run_banks(output: Path, workers: int, report_only: bool) -> None:
    if not 1 <= workers <= 4:
        raise ValueError("Use at most four single-threaded workers")
    point_bank_replay_here(output)
    banks.prepare(output)
    tasks = [
        (model, panel_name, group.name, index, output)
        for panel_name in bench.THIRTY_NINE_BUCKET_PANELS
        for group in bench.load_panel(panel_name).groups
        for index in range(len(group.components))
        for model in BANK_MODEL_IDS
    ]
    if not report_only:
        run_parallel("fit_bank_component", tasks, workers)
    prediction, checks = banks.report_banks(output)
    banks.report_run_noise(prediction, output)
    banks.json_write(
        output / "verification.json",
        {"expected_fits": len(tasks), "actual_fits": len(pd.read_csv(output / "fits.csv")), "bank_inputs": checks},
    )
    print(json.dumps({"complete": True, "output": str(output)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("screen", "banks"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.stage == "screen":
        run_screen(args.output / "screen", args.workers, args.report_only)
    else:
        run_banks(args.output / "banks", args.workers, args.report_only)


if __name__ == "__main__":
    main()
