# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP074: conditional coefficient witnesses for every sealed measured smoke head."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import conditional_head_witnesses_20261028 as witness
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    run_parallel_retention_starcoder_smoke_20261028 as smoke,
)

ROOT = smoke.ROOT.parent / "conditional_head_sensitivity"
prior = smoke.prior
BUDGETS = (1e-4, 1e-3, 1e-2, 1e-1)
SCOPE = "tp074_fixed45smokeheads_four_objective_budgets_feasible_coefficient_witnesses"
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-074",
    "scope": SCOPE,
    "nearest_routes": ["TP40-068", "TP40-057", "TP40-066"],
    "novelty": "Measured fixed-floor/shape coefficient sensitivity; no new predictor or fitting procedure",
    "inputs": "All45sealedouter4smokeheads,229asymmetrictrainingrows,100metadata-onlyqueries",
    "objective": "Original summedlogdeficitSSE pluslambda squaredcoupledbenefit/harm penalty;interceptunpenalized",
    "relative_budgets": BUDGETS,
    "method": "Enumerateorthantfaces;normalizedSVDellipsoidextrema;retainonlyverifiednonnegativefeasiblewitnesses",
    "numerical_rules": "Skipzeroorsingularratio<=1e-10faces;verifyoriginalobjective;fractions1,1-1e-8,1-1e-6",
    "interpretation": "Feasible spans lower-bound attainable ranges; never statistical or certified outer intervals",
    "parameter_scaling": "No additional learned model parameter;conditional coefficient diagnostic only",
    "falsifier": (
        "Wide feasible spans establish conditional sensitivity at stated objective costs; narrow spans inconclusive"
    ),
    "held_barrier": "All45heads/180budgetcells durable before any held outcomes are joined",
    "scientific_promotion": False,
    "deadline": "17:59:30UTC28October2026;one local worker;4GiB free disk guard",
}


def sources() -> set[Path]:
    return smoke.sources() | {
        Path(__file__),
        Path(witness.__file__),
        Path(__file__).with_name("test_conditional_head_witnesses_20261028.py"),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    return smoke.inputs() | {
        smoke.ROOT / "result_manifest_v1.json",
        ROOT / "prepared.json",
    }


def prepare() -> None:
    rows = pd.read_csv(smoke.DATA / "rows.csv", keep_default_na=False)
    index = {row: number for number, row in enumerate(rows.row_id)}
    folds = pd.read_csv(smoke.DATA / "folds.csv")
    held = folds[(folds.repeat == 0) & (folds.outer_fold == 4) & folds.role.isin(("test", "tied_test"))]
    records = []
    for task in smoke.TASKS:
        folder = smoke.ROOT / "cells" / task
        completion = prior.prior.read(folder / "complete.json")
        for name in sorted(completion["files"]):
            saved = prior.prior.read(folder / name)
            assert saved["status"] == "complete"
            records.append({"task": task, "family": saved["family"], "path": str((folder / name).resolve())})
    assert len(records) == 45 and len(held) == 100
    prior.save(
        ROOT / "prepared.json",
        {
            "heads": records,
            "queries": (
                held[["row_id", "role"]]
                .merge(rows[["row_id", "policy_id", "group_id"]], on="row_id", validate="one_to_one")
                .to_dict(orient="records")
            ),
            "query_indices": [index[row] for row in held.row_id],
            "smoke_manifest": prior.digest(smoke.ROOT / "result_manifest_v1.json"),
        },
    )


def registered() -> str:
    registration = prior.prior.read(ROOT / "registration.json")
    assert registration["status"] == "registered" and registration["contract"] == json.loads(json.dumps(CONTRACT))
    assert registration["environment"] == smoke.source.oracle.benchmark.environment_identity()
    for field, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(registration[field]) == {str(path.resolve()) for path in paths}
        for name, expected in registration[field].items():
            assert prior.digest(Path(name)) == expected
    for name, expected in prior.prior.read(smoke.ROOT / "result_manifest_v1.json")["files"].items():
        assert prior.digest(smoke.ROOT / name) == expected
    identity = prior.digest(ROOT / "registration.json")
    assert prior.prior.read(ROOT / "execution_approval.json") == {"scope": SCOPE, "registration_sha256": identity}
    return identity


def solve() -> None:
    identity = registered()
    prepared = prior.prior.read(ROOT / "prepared.json")
    query_indices = np.asarray(prepared["query_indices"], int)
    for item in prepared["heads"]:
        prior.resource_guard()
        folder = ROOT / "cells" / item["task"] / item["family"]
        receipt = folder / "complete.json"
        if receipt.exists():
            saved_receipt = prior.prior.read(receipt)
            assert saved_receipt["identity"] == identity
            assert prior.digest(folder / "witnesses.npz") == saved_receipt["archive_sha256"]
            continue
        saved = prior.prior.read(Path(item["path"]))
        training = prior.prior.read(smoke.ROOT / "prepared" / f"{item['task']}.json")
        indices, y = np.asarray(training["train_indices"], int), np.asarray(training["observed"], float)
        matrix = smoke.source.matrix(saved["clock"], saved["shape"], tuple(saved["modes"]))
        head, ridge = saved["head"], saved["ridge"]
        floor = head["floor"]
        target = np.log(np.maximum(y - floor, 1e-9))
        baseline = np.r_[head["intercept"], head["coefficients"]]
        penalty = np.column_stack((np.zeros(4), smoke.model.amplitude_penalty(2, len(saved["modes"]))))
        train = np.column_stack((np.ones(len(indices)), matrix[indices]))
        query = np.column_stack((np.ones(len(query_indices)), matrix[query_indices]))
        design = np.vstack((train, np.sqrt(ridge) * penalty))
        response = np.r_[target, np.zeros(4)]
        gradient = 2 * design.T @ (design @ baseline - response)
        positive = baseline[1:] > 0
        defect = max(
            abs(gradient[0]),
            float(np.max(abs(gradient[1:][positive]), initial=0)),
            float(np.max(-gradient[1:][~positive], initial=0)),
        )
        gradient_scale = max(1.0, float(np.linalg.norm(design, 2) * np.linalg.norm(response)))
        arrays = {
            "baseline": baseline,
            "design": design,
            "response": response,
            "query": query,
            "train": train,
            "train_observed": y,
            "floor": np.asarray(floor),
        }
        diagnostics = []
        for number, budget in enumerate(BUDGETS):
            result = witness.prediction_witnesses(design, response, query, baseline, budget)
            arrays[f"lower{number}"], arrays[f"upper{number}"] = result.lower_parameters, result.upper_parameters
            diagnostics.append(
                {
                    "relative_budget": budget,
                    "baseline_objective": result.baseline_objective,
                    "budget": result.budget,
                    "faces": result.faces,
                    "ill_conditioned_faces": result.ill_conditioned_faces,
                    "infeasible_faces": result.infeasible_faces,
                    "negative_candidates": result.negative_candidates,
                    "failed_feasibility": result.failed_feasibility,
                }
            )
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "witnesses.npz"
        temporary = folder / "witnesses.tmp"
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        temporary.replace(path)
        prior.save(
            receipt,
            {
                "identity": identity,
                "head": item,
                "archive_sha256": prior.digest(path),
                "kkt_defect": defect,
                "scaled_kkt_defect": defect / gradient_scale,
                "diagnostics": diagnostics,
            },
        )
    prior.save(ROOT / "solve_complete.json", {"identity": identity, "heads": 45, "budget_cells": 180})


def score() -> None:
    identity = registered()
    assert prior.prior.read(ROOT / "solve_complete.json") == {"identity": identity, "heads": 45, "budget_cells": 180}
    prepared = prior.prior.read(ROOT / "prepared.json")
    outcomes = pd.read_csv(smoke.DATA / "outcomes.csv", float_precision="round_trip")
    records = []
    for item in prepared["heads"]:
        prior.resource_guard()
        folder = ROOT / "cells" / item["task"] / item["family"]
        receipt = prior.prior.read(folder / "complete.json")
        assert prior.digest(folder / "witnesses.npz") == receipt["archive_sha256"]
        observed = outcomes[smoke.TASKS[item["task"]]].to_numpy()[prepared["query_indices"]]
        with np.load(folder / "witnesses.npz", allow_pickle=False) as archive:
            floor, query, train = float(archive["floor"]), archive["query"], archive["train"]
            baseline = floor + np.exp(query @ archive["baseline"])
            baseline_training = float(
                np.sqrt(np.mean((floor + np.exp(train @ archive["baseline"]) - archive["train_observed"]) ** 2))
            )
            for number, budget in enumerate(BUDGETS):
                low, high = archive[f"lower{number}"], archive[f"upper{number}"]
                with np.errstate(over="ignore"):
                    lower = floor + np.exp(np.sum(query * low, axis=1))
                    upper = floor + np.exp(np.sum(query * high, axis=1))
                    low_train = np.sqrt(
                        np.mean((floor + np.exp(low @ train.T) - archive["train_observed"]) ** 2, axis=1)
                    )
                    high_train = np.sqrt(
                        np.mean((floor + np.exp(high @ train.T) - archive["train_observed"]) ** 2, axis=1)
                    )
                for index, metadata in enumerate(prepared["queries"]):
                    records.append(
                        {
                            "task": item["task"],
                            "family": item["family"],
                            **metadata,
                            "relative_budget": budget,
                            "observed": observed[index],
                            "baseline_predicted": baseline[index],
                            "baseline_optimism": observed[index] - baseline[index],
                            "lower_predicted": lower[index],
                            "upper_predicted": upper[index],
                            "feasible_span": upper[index] - lower[index],
                            "observed_within_span": lower[index] <= observed[index] <= upper[index],
                            "baseline_training_rmse": baseline_training,
                            "lower_training_rmse": low_train[index],
                            "upper_training_rmse": high_train[index],
                        }
                    )
    frame = pd.DataFrame(records)
    assert len(frame) == 18000
    frame.to_csv(ROOT / "witness_predictions_v1.csv", index=False)
    prior.save(
        ROOT / "score_complete.json",
        {
            "identity": identity,
            "rows": len(frame),
            "nonfinite_spans": int((~np.isfinite(frame.feasible_span)).sum()),
            "scientific_promotion": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "solve", "score"))
    arguments = parser.parse_args()
    with threadpool_limits(limits=1):
        {"prepare": prepare, "solve": solve, "score": score}[arguments.stage]()
