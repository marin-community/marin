# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP072: unchanged parallel-memory estimator on all five measured StarCoder folds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    run_parallel_retention_starcoder_smoke_20261028 as smoke,
)

joint, scoring = smoke.joint, smoke.scoring
source, model, prior = smoke.source, smoke.model, smoke.prior
ROOT = smoke.ROOT.parent / "parallel_retention_starcoder_screen"
DATA, BENCHMARK, TASKS = smoke.DATA, smoke.BENCHMARK, smoke.TASKS
SCOPE = "tp072_all5_starcoder_folds_unchanged_joint_estimator_225heads"
NEW_FOLDS = (0, 1, 2, 3)
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-072",
    "scope": SCOPE,
    "nearest_routes": ["TP40-068", "TP40-067", "TP40-055"],
    "novelty": "Evaluation-scope extension only; same full estimator, five tasks and two donor clocks",
    "outer_folds": [0, 1, 2, 3, 4],
    "tasks": TASKS,
    "families": list(source.FAMILIES),
    "new_heads": 180,
    "adopted_heads": 45,
    "total_heads": 225,
    "adoption": "Exact immutable outer4 smoke fits and profiles; no refitting or replacement",
    "fit_information": "Original asymmetric endpoints and existing aggregate-grouped inner folds only",
    "estimator": "Unchanged168shapes28mode sets5ridges, coupled-sum penalty and complete absolute-floor search",
    "parameter_scaling": "At most2B benefit plusB harm coefficients; common floor/intercept/shape and two strengths",
    "scoring_barrier": "No new held scoring until all180newfits plus45adoptedfits are durable",
    "references": ["effective_exposure_dsp", "aggregate_mariner_train_median"],
    "falsifier": "Existing fullfold quick-screen fit, calibration and selection gates; no new onefold thresholds",
    "qualification": "Quick-screen coverage only; prior synthetic failures and required support/horizon checks remain",
    "raw_optimization": False,
    "scientific_promotion": False,
    "deadline": "17:59:30UTC28October2026; maximum4localworkers and4GiB free space; resume completed cells unchanged",
}


def sources() -> set[Path]:
    return smoke.sources() | {
        Path(__file__),
        Path(__file__).with_name("test_parallel_retention_starcoder_screen_20261028.py"),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    paths = smoke.inputs() | {
        smoke.ROOT / name
        for name in (
            "registration.json",
            "fits_complete.json",
            "score_complete.json",
            "audit_report_v1.json",
            "metric_audit_v1.json",
        )
    }
    paths.add(ROOT / "adoption_manifest_v1.json")
    paths.update(ROOT / "prepared" / f"outer{outer}" / f"{task}.json" for outer in NEW_FOLDS for task in TASKS)
    return paths


def prepare() -> None:
    data, folds, _ = source.features()
    outcomes = pd.read_csv(DATA / "outcomes.csv", usecols=list(TASKS.values()), float_precision="round_trip")
    for outer in NEW_FOLDS:
        split = source.oracle.split_indices(data.rows, folds, outer)
        for task, target in TASKS.items():
            values = smoke.training_values(
                outcomes[target].to_numpy(float), split["train"], data.rows.tied.to_numpy(bool)
            )
            prior.save(
                ROOT / "prepared" / f"outer{outer}" / f"{task}.json",
                {
                    "task": task,
                    "target": target,
                    "outer_fold": outer,
                    "train_indices": split["train"].tolist(),
                    "inner_labels": split["inner"].tolist(),
                    "observed": values.tolist(),
                    "outcomes_sha256": prior.digest(DATA / "outcomes.csv"),
                    "folds_sha256": prior.digest(DATA / "folds.csv"),
                },
            )
    paths = [smoke.ROOT / "registration.json", smoke.ROOT / "fits_complete.json"]
    paths.extend((smoke.ROOT / "cells").glob("*/*.json"))
    paths.extend((smoke.ROOT / "cells").glob("*/profile/*/*.json"))
    paths.extend((smoke.ROOT / "prepared").glob("*.json"))
    prior.save(
        ROOT / "adoption_manifest_v1.json",
        {
            "source_registration": prior.digest(smoke.ROOT / "registration.json"),
            "heads": 45,
            "files": {str(p.resolve()): prior.digest(p) for p in sorted(paths)},
        },
    )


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
    for name, expected in prior.prior.read(ROOT / "adoption_manifest_v1.json")["files"].items():
        assert prior.digest(Path(name)) == expected
    return identity


def fit_task(cell: tuple[int, str]) -> None:
    outer, task = cell
    identity = registered()
    output = ROOT / "cells" / f"outer{outer}" / task
    if (output / "complete.json").exists():
        receipt = prior.prior.read(output / "complete.json")
        assert receipt["identity"] == identity
        for name, expected in receipt["files"].items():
            assert prior.digest(output / name) == expected
        return
    prior.resource_guard()
    training = prior.prior.read(ROOT / "prepared" / f"outer{outer}" / f"{task}.json")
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
    jobs = [(outer, task) for outer in NEW_FOLDS for task in TASKS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(fit_task, jobs, chunksize=1):
            pass
    prior.save(ROOT / "fits_complete.json", {"identity": identity, "new_heads": 180, "adopted_heads": 45, "heads": 225})


def score() -> None:
    identity = registered()
    assert prior.prior.read(ROOT / "fits_complete.json") == {
        "identity": identity,
        "new_heads": 180,
        "adopted_heads": 45,
        "heads": 225,
    }
    data, folds, _ = source.features()
    rows = pd.read_csv(DATA / "rows.csv", keep_default_na=False, dtype=str)
    observed = pd.read_csv(DATA / "outcomes.csv", usecols=list(TASKS.values()), float_precision="round_trip")
    records, failures = [], []
    for outer in range(5):
        split = source.oracle.split_indices(data.rows, folds, outer)
        held = np.concatenate((split["test"], split["tied_test"]))
        expected_identity = prior.digest(smoke.ROOT / "registration.json") if outer == 4 else identity
        for task, target in TASKS.items():
            origin = smoke.ROOT / "cells" / task if outer == 4 else ROOT / "cells" / f"outer{outer}" / task
            destination = ROOT / "predictions" / f"outer{outer}" / task
            destination.mkdir(parents=True, exist_ok=True)
            receipt = prior.prior.read(origin / "complete.json")
            assert receipt["identity"] == expected_identity and len(receipt["files"]) == 9
            for name, expected in receipt["files"].items():
                assert prior.digest(origin / name) == expected
                saved = prior.prior.read(origin / name)
                base = {"outer_fold": outer, "task": task, "family": saved["family"]}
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
                frame["repeat"], frame["outer_fold"] = 0, outer
                frame["observed"], frame["predicted"] = observed[target].to_numpy(float)[held], predicted
                frame.to_csv(destination / f"{saved['family']}.csv", index=False)
                if not np.isfinite(predicted).all():
                    failures.append(
                        base | {"stage": "query", "nonfinite_predictions": int((~np.isfinite(predicted)).sum())}
                    )
                    continue
                records.append(frame)
    combined = pd.concat(records, ignore_index=True) if records else pd.DataFrame(columns=scoring.REQUIRED_COLUMNS)
    combined.to_csv(ROOT / "predictions_v1.csv", index=False)
    metrics = scoring.score_predictions(combined)
    metrics.to_csv(ROOT / "metrics_v1.csv", index=False)
    scoring.summarize_predictions(combined).to_csv(ROOT / "macro_metrics_v1.csv", index=False)
    references = pd.read_csv(
        BENCHMARK / "screen_calibration/predictions.csv", float_precision="round_trip", keep_default_na=False
    )
    references = references[
        (references.repeat == 0) & references.target.isin(TASKS.values()) & references.model.isin(CONTRACT["references"])
    ]
    assert len(references) == 2 * 5 * len(rows)
    ref = scoring.score_predictions(references)
    ref.to_csv(ROOT / "reference_metrics_v1.csv", index=False)
    scoring.summarize_predictions(references).to_csv(ROOT / "reference_macro_metrics_v1.csv", index=False)
    joined = metrics.merge(ref, on=scoring.CELL_COLUMNS, suffixes=("_candidate", "_reference"), validate="many_to_many")
    assert (joined.menu_fingerprint_candidate == joined.menu_fingerprint_reference).all()
    for metric in scoring.METRICS[1:]:
        joined[metric + "_difference"] = joined[metric + "_candidate"] - joined[metric + "_reference"]
    joined.to_csv(ROOT / "reference_comparison_v1.csv", index=False)
    prior.save(
        ROOT / "score_complete.json",
        {
            "identity": identity,
            "heads": 225,
            "finite_heads": len(records),
            "failures": failures,
            "scientific_promotion": False,
            "scope": (
                "Allfold quick-screen menus; missing cells remain failures; "
                "other certification evidence remains required"
            ),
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
