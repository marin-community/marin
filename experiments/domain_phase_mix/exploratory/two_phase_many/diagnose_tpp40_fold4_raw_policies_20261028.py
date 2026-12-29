# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl"]
# ///
"""TP054: unchanged raw policy search on all30 TP053 fold4 response heads."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

BASE = Path(__file__).resolve().parent
FROZEN_SOURCE = BASE / "diagnose_tpp40_ridge_raw_policies_20261015.py"
FROZEN_SHA = "49b777089b14325ae89751edacd12fbe70b85ae0862b7d8a1397046aa767960f"
sys.path.insert(0, str(BASE.parents[3]))


def private_runner() -> Any:
    if hashlib.sha256(FROZEN_SOURCE.read_bytes()).hexdigest() != FROZEN_SHA:
        raise ValueError("Frozen TP051 raw procedure changed")
    spec = importlib.util.spec_from_file_location("_tp054_private_raw_procedure", FROZEN_SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load the pinned raw procedure")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


backend = private_runner()
prior, oracle, models, optimizer = backend.prior, backend.oracle, backend.models, backend.optimizer
SEARCH, REPLAY, FittedPredictor = backend.SEARCH, backend.REPLAY, backend.FittedPredictor
specs = backend.specs
PARENT = BASE / "reference_outputs/tpp40_acquisition_retention_20261028"
OUTPUT = PARENT / "fold4_raw_policy_diagnostic"
UPSTREAM = PARENT / "whole_response_fold4_noise"
OUTER = 4
DEADLINE = "2026-10-28T17:59:30+00:00"
SCOPE = "tp054_all30_frozen_tp053_fold4_raw_policy_falsifier_no_refits"
CONTRACT = dict(backend.CONTRACT) | {
    "candidate_id": "TP40-054",
    "scope": SCOPE,
    "outer_fold": OUTER,
    "deadline_utc": DEADLINE,
    "paired_comparison": "TP052 outer3 is descriptive context; existing fold4 changes support, size and conditioning",
    "original_query_failures": "retain every TP053 query failure and all fit-status flags without filtering",
    "upstream_replay": "60480 unique conditional records plus selected-head independent arithmetic",
    "coverage_design": "existing frozen fold4; no new oracle-centered exclusion or gate",
}
_old_sources, _old_inputs = backend.source_paths, backend.input_paths


def cell(root: Path, spec: dict[str, Any]) -> Path:
    return root / f"cells/outer{OUTER}" / spec["noise"] / spec["world"] / spec["candidate"]


def source_paths() -> set[Path]:
    return _old_sources() | {Path(__file__), BASE / "test_tpp40_fold4_raw_policies_20261028.py"}


def input_paths() -> set[Path]:
    paths = {
        Path(str(path).replace("/response_profile/cells/outer3/", "/response_profile/cells/outer4/"))
        for path in _old_inputs()
    }
    return paths | {UPSTREAM / "audit/independent_selected_replay_report_v1.json"}


def verify_upstream() -> None:
    if (
        prior.digest(UPSTREAM / "result_manifest_v1.json")
        != prior.read(OUTPUT / "registration.json")["upstream_seal_sha256"]
    ):
        raise ValueError("The sealed TP053 archive changed")
    if prior.read(UPSTREAM / "complete.json")["completed_heads"] != 30:
        raise ValueError("All30 TP053 outcomes must be finalized")
    registration = prior.read(UPSTREAM / "registration.json")
    prior.verify_hashes(registration["source_hashes"])
    for spec in backend.specs():
        if spec["candidate"] == "aggregate_mariner":
            folder = prior.OUTPUT / f"cells/outer{OUTER}" / spec["noise"] / spec["world"] / "initialization"
            prior.verify_hashes(
                {
                    str(folder / name): registration["input_hashes"][str(folder / name)]
                    for name in ("starts.json", "complete.json")
                }
            )
    historical = prior.read(UPSTREAM / "execution_identity.json")
    if historical["source_hashes"] != registration["source_hashes"] or historical["registration_sha256"] != prior.digest(
        UPSTREAM / "registration.json"
    ):
        raise ValueError("TP053 source/registration identity changed")
    report = prior.read(UPSTREAM / "audit/author_replay_report_v1.json")
    if report["status"] != "author_saved_output_replay_passed" or report["unique_inner_conditional_records"] != 60480:
        raise ValueError("Require the sealed TP053 saved-head replay")
    population = [
        {key: row[key] for key in ("noise", "world", "candidate")} for row in report["rows"] + report["query_failures"]
    ]
    if sorted(population, key=prior.canonical_hash) != sorted(backend.specs(), key=prior.canonical_hash):
        raise ValueError("TP053 replay must account for exactly30 identities including failures")
    summary = prior.read(UPSTREAM / "summary.json")
    if report["query_failures"] != summary["query_failures"]:
        raise ValueError("Preserve every original TP053 query failure")
    replay = prior.read(UPSTREAM / "audit/independent_selected_replay_report_v1.json")
    if not replay["passed"] or len(replay["rows"]) != 30:
        raise ValueError("Require all30 independent selected-head replay records")
    seal = prior.read(UPSTREAM / "result_manifest_v1.json")
    frozen_identity = prior.digest(UPSTREAM / "execution_identity.json")
    for spec in backend.specs():
        folder = backend.cell(UPSTREAM, spec)
        receipt = prior.read(folder / "fit_complete.json")
        if receipt["identity_sha256"] != frozen_identity:
            raise ValueError("A frozen full-fit receipt has a foreign identity")
        prior.verify_hashes({str(folder / name): sha for name, sha in receipt["files"].items()})
        fit = prior.read(folder / "fit.json")
        checkpoint = Path(fit["full_checkpoint"])
        prior.verify_hashes({str(checkpoint): receipt["conditional_files"][str(checkpoint)]})
        for path in (folder / "fit.json", folder / "fit_complete.json", checkpoint):
            prior.verify_hashes({str(path): seal["files"][str(path.relative_to(UPSTREAM))]["sha256"]})


def optimize_cell(spec: dict[str, Any], frozen: dict[str, Any]) -> None:
    folder = cell(OUTPUT, spec)
    if prior.receipt(folder / "selection", spec | {"stage": "surrogate_selection"}, frozen):
        return
    if (folder / "selection/optimization.json").exists():
        raise ValueError("Preserve an unreceipted raw result before retry")
    folder.mkdir(parents=True, exist_ok=True)
    source = cell(UPSTREAM, spec)
    fitted = prior.read(source / "fit.json")
    inherited = {
        name: prior.read(source / name) for name in ("scores.json", "query_failure.json") if (source / name).exists()
    }
    result: dict[str, Any] = {
        "inherited": inherited,
        "fit_full_unresolved": fitted["full_unresolved"],
        "selected_candidate": fitted["selected_candidate"],
    }
    head = fitted["selected"]
    if head is None:
        result.update(status="upstream_fit_failed", optimization=None)
    else:
        data, folds = oracle.inputs()
        selected = fitted["selected_candidate"]
        cache = models.BenefitCache(folder / "features.sqlite")
        config = replace(oracle.feature_config(data.total_scales, selected["clock"]), **SEARCH)
        search = FittedPredictor(selected, head, data.alpha, config, cache, folder)
        replay = replace(search, config=replace(config, **REPLAY), diagnostics={})
        callbacks = optimizer.Predictors(
            search,
            replay,
            {
                "frozen_identity": frozen,
                "fit_sha256": prior.digest(source / "fit.json"),
                "spec": spec,
                "selected_candidate": selected,
                "head": head,
            },
            SEARCH,
            REPLAY,
        )
        train = oracle.split_indices(data.rows, folds, OUTER)["train"]
        weights = np.stack(
            (
                data.early[train] / (data.alpha * data.total_scales),
                data.late[train] / ((1 - data.alpha) * data.total_scales),
            ),
            axis=1,
        )
        optimized = optimizer.optimize_two_bucket(
            callbacks,
            alpha=data.alpha,
            scales=data.total_scales,
            restriction=optimizer.Restriction.AGGREGATE if selected["mu"] == 0 else optimizer.Restriction.TEMPORAL,
            observed_policies=weights,
        )
        result.update(
            status="resource_stopped" if search.stopped or replay.stopped else "raw_complete",
            optimization=optimized,
            prediction_numerics={
                "search_underflow_calls": search.underflows,
                "replay_underflow_calls": replay.underflows,
                "search": search.diagnostics,
                "replay": replay.diagnostics,
            },
        )
    target = folder / "selection"
    prior.write(target / "optimization.json", result)
    prior.finish(
        target,
        spec | {"stage": "surrogate_selection"},
        frozen,
        ("optimization.json",),
        (source / "fit.json", source / "fit_complete.json"),
    )


def select_observed_baselines(frozen: dict[str, Any]) -> None:
    data, folds = oracle.inputs()
    train = oracle.split_indices(data.rows, folds, OUTER)["train"]
    for spec in specs():
        if spec["candidate"] != "aggregate_mariner":
            continue
        folder = OUTPUT / "observed_baseline" / spec["noise"] / spec["world"] / "selection"
        stage = spec | {"stage": "training_observed_selection"}
        if prior.receipt(folder, stage, frozen):
            continue
        source = prior.OUTPUT / f"cells/outer{OUTER}" / spec["noise"] / spec["world"] / "initialization/starts.json"
        saved = prior.read(source)
        values = np.asarray(saved["observed"], float)
        if saved["train_indices"] != train.tolist() or values.shape != train.shape or not np.isfinite(values).all():
            raise ValueError("Observed baseline training identity differs")
        local = backend.observed_choice(values, train, data.rows.iloc[train].row_id.tolist())
        index = int(train[local])
        record = {
            "spec": spec,
            "source_index": index,
            "row_id": str(data.rows.iloc[index].row_id),
            "observed": float(values[local]),
            "train_count": len(train),
            "tie_rule": "observed,row_id,source_index",
            "phase0": (data.early[index] / (data.alpha * data.total_scales)).tolist(),
            "phase1": (data.late[index] / ((1 - data.alpha) * data.total_scales)).tolist(),
        }
        prior.write(folder / "selection.json", record)
        prior.finish(folder, stage, frozen, ("selection.json",), (source, source.parent / "complete.json"))


backend.OUTPUT, backend.UPSTREAM = OUTPUT, UPSTREAM
backend.SCOPE, backend.CONTRACT, backend.DEADLINE = SCOPE, CONTRACT, DEADLINE
backend.cell, backend.source_paths, backend.input_paths = cell, source_paths, input_paths
backend.verify_upstream = verify_upstream
backend.optimize_cell, backend.select_observed_baselines = optimize_cell, select_observed_baselines
approved = backend.approved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "optimize", "score", "summarize"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "freeze":
        frozen = backend.identity()
        path = OUTPUT / "execution_identity.json"
        if path.exists() and prior.read(path) != frozen:
            raise ValueError("Preserve changed frozen identity")
        prior.write(path, frozen)
        return
    frozen = approved()
    if args.command == "optimize":
        if not 1 <= args.workers <= 4:
            raise ValueError("Use one to four local workers")
        select_observed_baselines(frozen)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(optimize_cell, specs(), [frozen] * len(specs())))
    elif args.command == "score":
        backend.score_all(frozen)
        backend.summarize(frozen)
    else:
        backend.summarize(frozen)


if __name__ == "__main__":
    main()
