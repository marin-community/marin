# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""Prepare a one-fold measured smoke test of the unchanged joint-floor estimator."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import run_parallel_retention_joint_floor_20261028 as joint
from experiments.domain_phase_mix.exploratory.two_phase_many import two_phase_benchmark_scoring_20260921 as scoring

source, model, prior = joint.source, joint.model, joint.prior
ROOT = source.ROOT.parent / "parallel_retention_starcoder_smoke"
DATA = source.bank.DATA
BENCHMARK = DATA.parents[1]
OUTER = 4
TASKS = {
    "programming_languages": "eval/paloma/dolma_100_programing_languages-llama3/bpb",
    "github_cpp": "eval/uncheatable_eval/github_cpp-llama3/bpb",
    "github_python": "eval/uncheatable_eval/github_python-llama3/bpb",
    "c4_en": "eval/paloma/c4_en-llama3/bpb",
    "falcon_refinedweb": "eval/paloma/falcon-refinedweb-llama3/bpb",
}
SCOPE = "tp068_starcoder_outer4_five_frozen_tasks_full_joint_estimator_smoke"
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-068",
    "scope": SCOPE,
    "tasks": TASKS,
    "outer_fold": OUTER,
    "families": list(source.FAMILIES),
    "heads": 45,
    "estimator": "Exact TP067 feature/ridge/absolute-floor search, grids, penalty and unclipped prediction",
    "fit_information": "Only original asymmetric outer4 training endpoints and original grouped inner splits",
    "held_information": "Actual observed asymmetric and tied endpoints, queried only after all45 fits finish",
    "scope_reduction": "One frozen outer fold only; no estimator simplification",
    "references": ["effective_exposure_dsp", "aggregate_mariner_train_median"],
    "same_procedure_control": "The static family uses the same joint absolute-floor search",
    "missing_matched_outcomes": "No synthetic tied labels or gain-calibration claim for empirical rows",
    "structural": "Native response-family mapping sums each bucket's mode coefficients; floor search differs",
    "nearest_routes": ["TP40-055", "TP40-063", "TP40-065", "TP40-066", "TP40-067", "NG2-016", "NG2-017"],
    "novelty": (
        "First measured prediction test of the compact donor/additive two-memory model with joint floor selection"
    ),
    "parameter_scaling": "At most2B benefit plusB harm coefficients, one intercept/floor, shared shape and2strengths",
    "prerequisite": "Separate recorded review of completed TP067 diagnostics and numerical audits before execution",
    "qualification": "Measured smoke/falsification only; cannot satisfy all-fold or all-context qualification",
    "scientific_promotion": False,
    "raw_optimization": False,
    "deadline": "17:59:30UTC28October2026;4GiB free;at most4local workers",
}


def sources() -> set[Path]:
    return joint.sources() | {
        Path(__file__),
        Path(scoring.__file__),
        Path(__file__).with_name("test_parallel_retention_starcoder_smoke_20261028.py"),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    paths = source.bank.inputs() | {
        source.bank.ROOT / name
        for name in ("registration.json", "complete.json", "features.npz", "contexts.json", "audit_report_v1.json")
    }
    paths |= {
        DATA / "outcomes.csv",
        BENCHMARK / "prepared/manifest.json",
        BENCHMARK / "screen_calibration/run.json",
        BENCHMARK / "screen_calibration/predictions.csv",
        BENCHMARK / "screen_calibration/metrics.csv",
        BENCHMARK / "screen_policies/effective_exposure_dsp.json",
        BENCHMARK / "screen_policies/aggregate_mariner_train_median.json",
        joint.ROOT / "registration.json",
        joint.ROOT / "audit_report_v1.json",
        joint.ROOT / "profile_audit_v1.json",
        joint.ROOT / "score_complete.json",
        ROOT / "prerequisite_review.json",
    }
    paths.update(ROOT / "prepared" / f"{task}.json" for task in TASKS)
    return paths


def training_values(outcomes: np.ndarray, indices: np.ndarray, tied: np.ndarray) -> np.ndarray:
    """Return only the declared asymmetric training endpoints, preserving order."""
    if tied[indices].any():
        raise ValueError("Tied outcomes cannot enter the primary fitting track")
    selected = np.asarray(outcomes[indices], dtype=float)
    if not np.isfinite(selected).all():
        raise ValueError("All registered atomic training endpoints must be present")
    return selected


def prepare() -> None:
    metadata = prior.prior.read(BENCHMARK / "prepared/manifest.json")
    for name in ("metadata.json", "rows.csv", "policies.npz", "folds.csv", "outcomes.csv"):
        assert prior.digest(DATA / name) == metadata["outputs"][f"starcoder_wsd80_dense/{name}"]
    data, folds, _ = source.features()
    split = source.oracle.split_indices(data.rows, folds, OUTER)
    observed = pd.read_csv(DATA / "outcomes.csv", usecols=list(TASKS.values()), float_precision="round_trip")
    for task, target in TASKS.items():
        values = training_values(observed[target].to_numpy(float), split["train"], data.rows.tied.to_numpy(bool))
        payload = {
            "task": task,
            "target": target,
            "outer_fold": OUTER,
            "train_indices": split["train"].tolist(),
            "inner_labels": split["inner"].tolist(),
            "observed": values.tolist(),
            "outcomes_sha256": prior.digest(DATA / "outcomes.csv"),
            "folds_sha256": prior.digest(DATA / "folds.csv"),
        }
        path = ROOT / "prepared" / f"{task}.json"
        if path.exists():
            assert prior.prior.read(path) == payload
        else:
            prior.save(path, payload)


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
    assert prior.prior.read(ROOT / "prerequisite_review.json")["smoke_execution_ready"]
    return identity


def fit_task(task: str) -> None:
    identity = registered()
    output = ROOT / "cells" / task
    if (output / "complete.json").exists():
        receipt = prior.prior.read(output / "complete.json")
        assert receipt["identity"] == identity
        for name, expected in receipt["files"].items():
            assert prior.digest(output / name) == expected
        return
    prior.resource_guard()
    training = prior.prior.read(ROOT / "prepared" / f"{task}.json")
    train, response = np.asarray(training["train_indices"], int), np.asarray(training["observed"], float)
    splits = tuple(model.temporal.inner_splits(np.asarray(training["inner_labels"], int)))
    native_profile = None
    files = []
    with threadpool_limits(limits=1):
        for clock in source.CLOCKS:
            candidates, profile = [], []
            for mode_index, modes in enumerate(source.MODES):
                prior.resource_guard()
                block = output / "profile" / clock / f"modes{mode_index:02d}.json"
                begin = len(candidates)
                for shape_index, shape in enumerate(model.mariner.SHAPES):
                    candidates.append(
                        model.Candidate(
                            f"m{mode_index:02d}_s{shape_index:03d}",
                            modes,
                            dict(shape),
                            source.matrix(clock, shape, modes)[train],
                        )
                    )
                if block.exists():
                    saved = prior.prior.read(block)
                    assert saved["identity"] == identity and saved["begin"] == begin and saved["modes"] == list(modes)
                    records = saved["profile"]
                elif mode_index == 0 and native_profile is not None:
                    records = native_profile
                    prior.save(
                        block,
                        {
                            "identity": identity,
                            "begin": begin,
                            "modes": list(modes),
                            "profile": records,
                            "adopted": True,
                        },
                    )
                else:
                    records = []
                    penalty = model.amplitude_penalty(2, len(modes))
                    for index in range(begin, len(candidates)):
                        prior.resource_guard()
                        for ridge_index, ridge in enumerate(model.mariner.RIDGE_GRID):
                            record = {"candidate_index": index, "ridge_index": ridge_index, "ridge": ridge, "rmse": None}
                            try:
                                result = joint.floor_search(candidates[index].matrix, response, ridge, penalty, splits)
                                search = result.to_json()
                                record |= {
                                    "rmse": result.inner_rmse,
                                    "floor": result.floor,
                                    "search_sha256": joint.search_digest(search),
                                    "evaluations": search["unique_evaluations"],
                                    "conditional_solves": search["conditional_solves"],
                                    "bound_hits": search["bound_hits"],
                                    "failed_refinements": sum(not item["success"] for item in search["refinements"]),
                                    "failure": None,
                                }
                            except (ValueError, RuntimeError, FloatingPointError) as error:
                                record |= {"failure": type(error).__name__, "message": str(error)}
                            records.append(record)
                    prior.save(
                        block,
                        {
                            "identity": identity,
                            "begin": begin,
                            "modes": list(modes),
                            "profile": records,
                            "adopted": False,
                        },
                    )
                profile.extend(records)
                if mode_index == 0:
                    native_profile = records
            candidate_tuple = tuple(candidates)
            families = [(f"{clock}_{kind}", kind) for kind in source.KINETIC_FAMILIES]
            if clock == source.CLOCKS[0]:
                families.insert(0, ("static", "static"))
            for family, kind in families:
                path = output / f"{family}.json"
                files.append(path)
                allowed = source.family_profile(candidate_tuple, profile, kind)
                finite = [record for record in allowed if record["rmse"] is not None]
                if not finite:
                    prior.save(
                        path,
                        {
                            "identity": identity,
                            "family": family,
                            "status": "failed",
                            "reason": "No finite candidate",
                            "failed_candidates": len(allowed),
                        },
                    )
                    continue
                best = min(finite, key=lambda item: (item["rmse"], item["candidate_index"], item["ridge_index"]))
                candidate = candidates[best["candidate_index"]]
                penalty = model.amplitude_penalty(2, len(candidate.modes))
                replay = joint.floor_search(candidate.matrix, response, best["ridge"], penalty, splits).to_json()
                assert joint.search_digest(replay) == best["search_sha256"]
                head = model.fit_head(candidate.matrix, response, best["ridge"], penalty, 2.5, best["floor"])
                prior.save(
                    path,
                    {
                        "identity": identity,
                        "family": family,
                        "status": "complete",
                        "clock": clock,
                        "shape": candidate.shape,
                        "modes": list(candidate.modes),
                        "ridge": best["ridge"],
                        "floor": best["floor"],
                        "inner_rmse": best["rmse"],
                        "search": replay,
                        "head": joint.fixed.head_payload(head),
                        "failed_candidates": len(allowed) - len(finite),
                        "profile_winner": best,
                    },
                )
    prior.save(output / "complete.json", {"identity": identity, "files": {p.name: prior.digest(p) for p in files}})


def fit(workers: int) -> None:
    identity = registered()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(fit_task, TASKS, chunksize=1):
            pass
    prior.save(ROOT / "fits_complete.json", {"identity": identity, "tasks": 5, "heads": 45})


def score() -> None:
    identity = registered()
    assert prior.prior.read(ROOT / "fits_complete.json") == {"identity": identity, "tasks": 5, "heads": 45}
    data, folds, _ = source.features()
    split = source.oracle.split_indices(data.rows, folds, OUTER)
    held = np.concatenate((split["test"], split["tied_test"]))
    rows = pd.read_csv(DATA / "rows.csv", keep_default_na=False, dtype=str)
    observed = pd.read_csv(DATA / "outcomes.csv", usecols=list(TASKS.values()), float_precision="round_trip")
    records, failures = [], []
    for task, target in TASKS.items():
        output = ROOT / "cells" / task
        receipt = prior.prior.read(output / "complete.json")
        assert receipt["identity"] == identity and len(receipt["files"]) == 9
        for name, expected in receipt["files"].items():
            assert prior.digest(output / name) == expected
            saved = prior.prior.read(output / name)
            base = {"task": task, "family": saved["family"]}
            if saved["status"] != "complete":
                failures.append(base | {"stage": "fit", "reason": saved["reason"]})
                continue
            h = saved["head"]
            head = model.mariner.Head(h["intercept"], np.asarray(h["coefficients"]), h["floor"])
            predicted = model.predict_unclipped(
                head, source.matrix(saved["clock"], saved["shape"], tuple(saved["modes"]))[held]
            )
            frame = rows.iloc[held][["row_id", "policy_id", "group_id", "source", "region"]].copy()
            frame["role"] = ["test"] * len(split["test"]) + ["tied_test"] * len(split["tied_test"])
            frame["model"], frame["panel"], frame["target"] = (
                "parallel_donor_" + saved["family"],
                "starcoder_wsd80_dense",
                target,
            )
            frame["repeat"], frame["outer_fold"] = 0, OUTER
            frame["observed"], frame["predicted"] = observed[target].to_numpy(float)[held], predicted
            frame.to_csv(output / f"{saved['family']}_predictions.csv", index=False)
            if not np.isfinite(predicted).all():
                failures.append(base | {"stage": "query", "nonfinite_predictions": int((~np.isfinite(predicted)).sum())})
                continue
            records.append(frame)
    combined = pd.concat(records, ignore_index=True) if records else pd.DataFrame(columns=scoring.REQUIRED_COLUMNS)
    combined.to_csv(ROOT / "predictions_v1.csv", index=False)
    metrics = scoring.score_predictions(combined)
    metrics.to_csv(ROOT / "metrics_v1.csv", index=False)
    references = pd.read_csv(
        BENCHMARK / "screen_calibration/predictions.csv", float_precision="round_trip", keep_default_na=False
    )
    references = references[
        (references.repeat == 0)
        & (references.outer_fold == OUTER)
        & references.target.isin(TASKS.values())
        & references.model.isin(CONTRACT["references"])
    ]
    assert len(references) == 2 * 5 * len(held)
    reference_metrics = scoring.score_predictions(references)
    reference_metrics.to_csv(ROOT / "reference_metrics_v1.csv", index=False)
    joined = metrics.merge(
        reference_metrics, on=scoring.CELL_COLUMNS, suffixes=("_candidate", "_reference"), validate="many_to_many"
    )
    assert (joined.menu_fingerprint_candidate == joined.menu_fingerprint_reference).all()
    for metric in scoring.METRICS[1:]:
        joined[metric + "_difference"] = joined[metric + "_candidate"] - joined[metric + "_reference"]
    joined.to_csv(ROOT / "reference_comparison_v1.csv", index=False)
    prior.save(
        ROOT / "score_complete.json",
        {
            "identity": identity,
            "heads": 45,
            "finite_heads": len(records),
            "failures": failures,
            "scientific_promotion": False,
            "scope": "One-fold smoke, not the full frozen gate; missing cells remain failures",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "score"))
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.workers not in range(1, 5):
        raise ValueError("Use one to four local workers")
    if arguments.stage == "prepare":
        prepare()
    elif arguments.stage == "fit":
        fit(arguments.workers)
    else:
        score()
