# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP066: common absolute floor at every frozen TP065 selected geometry."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    run_starcoder_parallel_retention_synthetic_20261028 as source,
)

model, prior = source.model, source.prior
ROOT = source.ROOT.parent / "parallel_retention_floor_diagnostic"
FLOOR_SOURCE = Path(__file__).with_name("round6_floor_cv_20260921.py")
SCOPE = "tp066_frozen216geometries_common_absolute_and_known_floor"
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-066",
    "scope": SCOPE,
    "source": "Every216 selected TP065 head, including both original floor arms and all ablations",
    "fixed": "Shape, strengths, mass scheme, ridge, training rows and folds",
    "new_arms": ["common_absolute_cv", "known_floor_same_geometry"],
    "common_floor": "Reuse NG2-016/017 fixed[-8,8] coarse/basin CV search; no domain or search changes",
    "head": "Same nonnegative log-deficit head and coupled sum penalty; no response clipping",
    "known_floor": "Diagnostic0.6, no true coefficients; exact adopt of known-source heads",
    "training": "Original asymmetric outer4 training JSON; shared floor tuned by original inner folds",
    "heads": 432,
    "qualification": "Paired floor/geometry attribution only, not a new qualified estimator",
    "nearest_routes": ["TP40-065", "NG2-016", "NG2-017", "TP40-057"],
    "novelty": "New paired diagnostic on the compact additive donor model; common-floor CV itself is prior work",
    "failures": "Retain scalar-search, NNLS and unclipped-response failures; do not rescue or omit a geometry",
    "scientific_promotion": False,
    "deadline": "17:59:30 UTC 28 October 2026;4GiB floor;4workers maximum",
}


def sources() -> set[Path]:
    return source.sources() | {
        Path(__file__),
        FLOOR_SOURCE,
        FLOOR_SOURCE.with_name("round3_log_head_20260921.py"),
        Path(__file__).with_name("test_parallel_retention_floor_20261028.py"),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    paths = source.inputs() | {
        source.ROOT / "registration.json",
        source.ROOT / "prepared/complete.json",
        source.ROOT / "fits_complete.json",
        source.ROOT / "audit_report_v2.json",
    }
    for context in source.contexts():
        paths.add(source.folder(context) / "complete.json")
        paths.update(source.folder(context) / f"{family}.json" for family in source.FAMILIES)
    paths.update((source.ROOT / "prepared").glob("*/training_*.json"))
    return paths


def registered() -> str:
    record = prior.prior.read(ROOT / "registration.json")
    assert record["status"] == "registered" and record["contract"] == CONTRACT
    assert record["environment"] == source.oracle.benchmark.environment_identity()
    for field, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(record[field]) == {str(p.resolve()) for p in paths}
        for name, expected in record[field].items():
            assert prior.digest(Path(name)) == expected
    identity = prior.digest(ROOT / "registration.json")
    assert prior.prior.read(ROOT / "execution_approval.json") == {"scope": SCOPE, "registration_sha256": identity}
    return identity


@lru_cache(maxsize=1)
def private_floor_search() -> Any:
    name = "_tp066_private_common_floor"
    spec = importlib.util.spec_from_file_location(name, FLOOR_SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class ConditionalHead:
    """Adapt the existing scalar-search prediction interface without clipping."""

    head: model.mariner.Head

    @property
    def floor(self) -> float:
        return self.head.floor

    def predict(self, matrix: np.ndarray, phase: np.ndarray) -> np.ndarray:
        if phase.shape != (len(matrix), 0):
            raise ValueError("All temporal features belong in the supplied matrix")
        return model.predict_unclipped(self.head, matrix)


def head_payload(head: model.mariner.Head) -> dict:
    return {"intercept": head.intercept, "coefficients": head.coefficients.tolist(), "floor": head.floor}


def fit_context(context: tuple[str, str, str]) -> None:
    identity = registered()
    world, noise, floor_arm = context
    folder = ROOT / "cells" / world / noise / floor_arm
    if (folder / "complete.json").exists():
        receipt = prior.prior.read(folder / "complete.json")
        assert receipt["identity"] == identity
        for name, expected in receipt["files"].items():
            assert prior.digest(folder / name) == expected
        return
    record = prior.prior.read(source.ROOT / "prepared" / world / f"training_{noise}.json")
    train = np.asarray(record["train_indices"], int)
    response = np.asarray(record["observed"], float)
    splits = tuple(model.temporal.inner_splits(np.asarray(record["inner_labels"], int)))
    files = []
    with threadpool_limits(limits=1):
        for family in source.FAMILIES:
            saved = prior.prior.read(source.folder(context) / f"{family}.json")
            matrix = source.matrix(saved["clock"], saved["shape"], tuple(saved["modes"]))[train]
            penalty = model.amplitude_penalty(2, len(saved["modes"]))
            for arm in CONTRACT["new_arms"]:
                prior.resource_guard()
                path = folder / f"{family}_{arm}.json"
                files.append(path)
                if path.exists():
                    assert prior.prior.read(path)["identity"] == identity
                    continue
                payload = {
                    "identity": identity,
                    "world": world,
                    "noise": noise,
                    "source_floor_arm": floor_arm,
                    "family": family,
                    "arm": arm,
                    "geometry": {key: saved[key] for key in ("shape", "modes", "clock", "ridge")},
                }
                calls = []

                def conditional(x, y, ridge, floor, penalty=penalty, calls=calls):
                    entry = {"rows": len(y), "floor": floor, "minimum": float(np.min(y)), "status": "started"}
                    calls.append(entry)
                    fitted = model.fit_head(x, y, ridge, penalty, 2.5, floor)
                    entry["status"] = "complete"
                    return ConditionalHead(fitted)

                try:
                    if arm == "known_floor_same_geometry":
                        if floor_arm == "known":
                            payload |= {
                                "status": "complete",
                                "head": saved["head"],
                                "inner_rmse": saved["inner_rmse"],
                                "adopted": True,
                            }
                        else:
                            fitted = model.fit_head(matrix, response, saved["ridge"], penalty, 2.5, 0.6)
                            prediction = model.inner_prediction(
                                matrix, response, splits, saved["ridge"], penalty, 2.5, 0.6
                            )
                            score = model.response_rmse(prediction, response)
                            if not np.isfinite(score):
                                raise FloatingPointError("Known-floor refit has nonfinite inner predictions")
                            payload |= {
                                "status": "complete",
                                "head": head_payload(fitted),
                                "inner_rmse": score,
                                "adopted": False,
                            }
                    else:
                        search = private_floor_search()
                        search.fixed_floor_head = conditional
                        result = search.search_floor_cv(matrix, response, saved["ridge"], splits)
                        fitted = model.fit_head(matrix, response, saved["ridge"], penalty, 2.5, result.floor)
                        payload |= {
                            "status": "complete",
                            "head": head_payload(fitted),
                            "inner_rmse": result.inner_rmse,
                            "search": result.to_json(),
                            "adopted": False,
                        }
                except (ValueError, RuntimeError, FloatingPointError) as error:
                    payload |= {"status": "failed", "exception": type(error).__name__, "message": str(error)}
                payload["conditional_calls"] = calls
                prior.save(path, payload)
    prior.save(folder / "complete.json", {"identity": identity, "files": {p.name: prior.digest(p) for p in files}})


def fit(workers: int) -> None:
    identity = registered()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(fit_context, source.contexts(), chunksize=1):
            pass
    prior.save(ROOT / "fits_complete.json", {"identity": identity, "heads": 432})


def score() -> None:
    identity = registered()
    assert prior.prior.read(ROOT / "fits_complete.json") == {"identity": identity, "heads": 432}
    prepared = prior.prior.read(source.ROOT / "prepared/complete.json")
    for name, expected in prepared["files"].items():
        assert prior.digest(source.ROOT / "prepared" / name) == expected
    data, folds, _ = source.features()
    split = source.oracle.split_indices(data.rows, folds, 4)
    held = np.concatenate((split["test"], split["tied_test"]))
    records, predictions = [], []
    for context in source.contexts():
        world, noise, floor_arm = context
        folder = ROOT / "cells" / world / noise / floor_arm
        receipt = prior.prior.read(folder / "complete.json")
        assert receipt["identity"] == identity and len(receipt["files"]) == 18
        with np.load(source.ROOT / "prepared" / world / "truth.npz", allow_pickle=False) as archive:
            truth, tied_truth = archive["truth"], archive["tied_truth"]
        for name, expected in receipt["files"].items():
            assert prior.digest(folder / name) == expected
            value = prior.prior.read(folder / name)
            base = {key: value[key] for key in ("world", "noise", "source_floor_arm", "family", "arm", "status")}
            if value["status"] != "complete":
                records.append(base | {"exception": value["exception"], "message": value["message"]})
                continue
            geometry, h = value["geometry"], value["head"]
            head = model.mariner.Head(h["intercept"], np.asarray(h["coefficients"]), h["floor"])
            actual = model.predict_unclipped(
                head, source.matrix(geometry["clock"], geometry["shape"], tuple(geometry["modes"]))
            )
            tied = model.predict_unclipped(
                head, source.matrix(geometry["clock"], geometry["shape"], tuple(geometry["modes"]), True)
            )
            gain, true_gain = tied - actual, tied_truth - truth
            selected = min(held, key=lambda i: (actual[i], data.rows.iloc[i].policy_id))
            records.append(
                base
                | {
                    "finite": bool(np.isfinite(actual).all() and np.isfinite(tied).all()),
                    "response_rmse": model.response_rmse(actual[held], truth[held]),
                    "gain_rmse": model.response_rmse(gain[held], true_gain[held]),
                    "max_predicted_gain": float(np.max(gain[held])),
                    "floor": head.floor,
                    "inner_rmse": value["inner_rmse"],
                    "regret": float(truth[selected] - np.min(truth[held])),
                    "optimism": float(truth[selected] - actual[selected]),
                }
            )
            for index in held:
                predictions.append(
                    base
                    | {
                        "row_id": data.rows.iloc[index].row_id,
                        "predicted": actual[index],
                        "truth": truth[index],
                        "gain": gain[index],
                        "true_gain": true_gain[index],
                    }
                )
    pd.DataFrame(records).to_csv(ROOT / "metrics_v1.csv", index=False)
    pd.DataFrame(predictions).to_csv(ROOT / "predictions_v1.csv", index=False)
    prior.save(
        ROOT / "score_complete.json", {"identity": identity, "heads": len(records), "scientific_promotion": False}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.workers not in range(1, 5):
        raise ValueError("Use one to four local workers")
    if arguments.stage == "fit":
        fit(arguments.workers)
    else:
        score()
