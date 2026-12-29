# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP076: fixed-shape floor/feature attribution with a zero-ridge control."""

import argparse
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import bound_conditional_head_range_20261028 as previous

smoke, prior = previous.previous.smoke, previous.prior
ROOT = previous.ROOT.parent / "fixed_geometry_floor_feature_attribution"
SCOPE = "tp076_all45smoke_geometries_twofeatures_twofloors_tworigdes_360heads"
ARMS = tuple(product(("selected", "static"), ("selected", "static"), ("selected", "zero")))
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-076",
    "scope": SCOPE,
    "nearest_routes": ["TP40-075", "TP40-066", "TP40-068"],
    "novelty": "Measured fixed-shape factorial attribution, including zero-ridge control; no new predictor",
    "heads": 360,
    "features": "Selected retention benefit or aggregate native benefit at the same saved acquisition/harm shape",
    "floors": "Selected head floor or same-task independently selected static-control floor; bothtrainingselected",
    "ridge": "Selected original value or zero; all duplicates retained",
    "fit": "OriginalconditionalNNLSlogdeficithead;coupledbenefitpenalty;unclippedprediction",
    "baseline_reproduction": "Selected/selected/selected must agree on train/query BPB to2e-8scaled;otherwise stop",
    "failure_policy": "FlooraboveanytrainingresponseorNNLSnonconvergencefailed;nonfinitequeriesfailedwholemenus",
    "held_barrier": "All360fitrecords durable before held labels joined",
    "parameter_scaling": "No new learned parameter; coefficients refitted at fixed controls",
    "falsifier": "Mixed/negative contrasts retained descriptively; no rescue or held choice",
    "scientific_promotion": False,
    "deadline": "17:59:30UTC28October2026;one local worker;4GiB free",
}


def sources() -> set[Path]:
    return previous.sources() | {Path(__file__), ROOT / "proposal_v1.md"}


def inputs() -> set[Path]:
    return previous.inputs() | {previous.ROOT / "result_manifest_v1.json"}


def registered() -> str:
    record = prior.prior.read(ROOT / "registration.json")
    assert record["status"] == "registered" and record["contract"] == CONTRACT
    assert record["environment"] == smoke.source.oracle.benchmark.environment_identity()
    for field, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(record[field]) == {str(path.resolve()) for path in paths}
        for name, expected in record[field].items():
            assert prior.digest(Path(name)) == expected
    for name, expected in prior.prior.read(previous.ROOT / "result_manifest_v1.json")["files"].items():
        assert prior.digest(previous.ROOT / name) == expected
    identity = prior.digest(ROOT / "registration.json")
    assert prior.prior.read(ROOT / "execution_approval.json") == {"scope": SCOPE, "registration_sha256": identity}
    return identity


def fit() -> None:
    identity = registered()
    prepared = prior.prior.read(previous.previous.ROOT / "prepared.json")
    static = {
        item["task"]: prior.prior.read(Path(item["path"])) for item in prepared["heads"] if item["family"] == "static"
    }
    query_indices = np.asarray(prepared["query_indices"], int)
    for item in prepared["heads"]:
        prior.resource_guard()
        original = prior.prior.read(Path(item["path"]))
        training = prior.prior.read(smoke.ROOT / "prepared" / f"{item['task']}.json")
        indices, response = np.asarray(training["train_indices"], int), np.asarray(training["observed"], float)
        files = {}
        for feature, floor_source, ridge_source in ARMS:
            name = f"{feature}_features__{floor_source}_floor__{ridge_source}_ridge"
            path = ROOT / "cells" / item["task"] / item["family"] / f"{name}.json"
            if path.exists():
                assert prior.prior.read(path)["identity"] == identity
                files[path.name] = prior.digest(path)
                continue
            modes = tuple(original["modes"]) if feature == "selected" else (0.0,)
            floor = original["head"]["floor"] if floor_source == "selected" else static[item["task"]]["head"]["floor"]
            ridge = original["ridge"] if ridge_source == "selected" else 0.0
            matrix = smoke.source.matrix(original["clock"], original["shape"], modes)
            record = {"identity": identity, "source": item, "arm": name, "modes": modes, "floor": floor, "ridge": ridge}
            if np.any(response < floor):
                prior.save(path, record | {"status": "failed", "reason": "floor_above_training_observation"})
                files[path.name] = prior.digest(path)
                continue
            penalty = smoke.model.amplitude_penalty(2, len(modes))
            try:
                system = smoke.joint.fixed_system(matrix[indices], response, ridge, penalty)
                head = smoke.joint.fit_fixed_system(system, floor)
            except (RuntimeError, np.linalg.LinAlgError) as error:
                prior.save(path, record | {"status": "failed", "reason": repr(error)})
                files[path.name] = prior.digest(path)
                continue
            if (feature, floor_source, ridge_source) == ("selected", "selected", "selected"):
                selected = np.r_[indices, query_indices]
                actual = smoke.model.predict_unclipped(head, matrix[selected])
                h = original["head"]
                expected = h["floor"] + np.exp(h["intercept"] + matrix[selected] @ np.asarray(h["coefficients"]))
                discrepancy = float(np.max(abs(actual - expected) / (1 + abs(expected))))
                if not np.isfinite(discrepancy) or discrepancy > 2e-8:
                    prior.save(ROOT / "baseline_reproduction_failure.json", {"item": item, "error": discrepancy})
                    raise AssertionError("Original cell did not reproduce; scoring is blocked")
                record["baseline_reproduction_error"] = discrepancy
            prior.save(
                path,
                record
                | {
                    "status": "complete",
                    "head": {
                        "intercept": head.intercept,
                        "coefficients": head.coefficients.tolist(),
                        "floor": head.floor,
                    },
                },
            )
            files[path.name] = prior.digest(path)
        prior.save(
            ROOT / "cells" / item["task"] / item["family"] / "complete.json", {"identity": identity, "files": files}
        )
    prior.save(ROOT / "fits_complete.json", {"identity": identity, "heads": 360})


def score() -> None:
    identity = registered()
    assert prior.prior.read(ROOT / "fits_complete.json") == {"identity": identity, "heads": 360}
    assert not (ROOT / "baseline_reproduction_failure.json").exists()
    prepared = prior.prior.read(previous.previous.ROOT / "prepared.json")
    queries = np.asarray(prepared["query_indices"], int)
    rows = pd.read_csv(smoke.DATA / "rows.csv", keep_default_na=False, dtype=str)
    outcomes = pd.read_csv(smoke.DATA / "outcomes.csv", float_precision="round_trip")
    roles = [item["role"] for item in prepared["queries"]]
    records, failures = [], []
    for item in prepared["heads"]:
        prior.resource_guard()
        original = prior.prior.read(Path(item["path"]))
        folder = ROOT / "cells" / item["task"] / item["family"]
        receipt = prior.prior.read(folder / "complete.json")
        assert len(receipt["files"]) == 8
        for name, expected in receipt["files"].items():
            assert prior.digest(folder / name) == expected
            saved = prior.prior.read(folder / name)
            if saved["status"] != "complete":
                failures.append({"task": item["task"], "family": item["family"], "arm": saved["arm"], "stage": "fit"})
                continue
            matrix = smoke.source.matrix(original["clock"], original["shape"], tuple(saved["modes"]))[queries]
            h = saved["head"]
            with np.errstate(over="ignore"):
                prediction = h["floor"] + np.exp(h["intercept"] + matrix @ np.asarray(h["coefficients"]))
            frame = rows.iloc[queries][["row_id", "policy_id", "group_id", "source", "region"]].copy()
            frame["role"] = roles
            frame["model"] = "attribution_" + item["family"] + "__" + saved["arm"]
            frame["panel"], frame["target"] = "starcoder_wsd80_dense", smoke.TASKS[item["task"]]
            frame["repeat"], frame["outer_fold"] = 0, 4
            frame["observed"], frame["predicted"] = outcomes[smoke.TASKS[item["task"]]].to_numpy()[queries], prediction
            frame.to_csv(folder / f"{saved['arm']}_predictions.csv", index=False)
            if not np.isfinite(prediction).all():
                failures.append({"task": item["task"], "family": item["family"], "arm": saved["arm"], "stage": "query"})
                continue
            records.append(frame)
    predictions = pd.concat(records, ignore_index=True)
    predictions.to_csv(ROOT / "predictions_v1.csv", index=False)
    smoke.scoring.score_predictions(predictions).to_csv(ROOT / "metrics_v1.csv", index=False)
    prior.save(
        ROOT / "score_complete.json",
        {"identity": identity, "finite_heads": len(records), "failures": failures, "scientific_promotion": False},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {"fit": fit, "score": score}[args.stage]()
