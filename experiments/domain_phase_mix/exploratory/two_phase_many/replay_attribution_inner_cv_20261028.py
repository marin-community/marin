# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP077: inner-CV diagnosis of frozen floor/feature attribution arms."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import attribute_floor_and_features_20261028 as previous

ROOT = previous.ROOT.parent / "attribution_inner_cv"
SCOPE = "tp077_360frozenarms_threeasymmetricinnerfolds_no_new_selection"
CONTRACT = {
    "candidate_id": "TP40-077",
    "scope": SCOPE,
    "nearest_routes": ["TP40-076", "TP40-067", "NG2-016", "NG2-017"],
    "novelty": "Evaluate the original training criterion on all frozen factorial arms; no new model",
    "fits": 1080,
    "inputs": "Same229asymmetricresponses andthreegroupedinnerfolds;all360armparametersalreadyfrozen",
    "falsifier": (
        "A lower static-floor CV score is a known feasible search witness; otherwise held improvement disagrees with CV"
    ),
    "no_selection": "Report every arm; no held winner, search extension or changed allfold procedure",
    "failure": "Preserve every conditional solver failure; no replacement or tuning",
    "verification": "Independent direct augmented NNLS; all45originalCVscores must reproduce to2e-8scaled",
    "deadline": "2026-10-28T17:59:30Z;oneworker;4GiBfree",
    "scientific_promotion": False,
}


def sources():
    return previous.sources() | {Path(__file__), ROOT / "proposal_v1.md"}


def inputs():
    return previous.inputs() | {previous.ROOT / "result_manifest_v1.json"}


def main():
    prior, smoke = previous.prior, previous.smoke
    registration = prior.prior.read(ROOT / "registration.json")
    assert registration["contract"] == CONTRACT and registration["status"] == "registered"
    assert registration["environment"] == smoke.source.oracle.benchmark.environment_identity()
    for key, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(registration[key]) == {str(p.resolve()) for p in paths}
        for name, expected in registration[key].items():
            assert prior.digest(Path(name)) == expected
    identity = prior.digest(ROOT / "registration.json")
    assert prior.prior.read(ROOT / "execution_approval.json") == {"scope": SCOPE, "registration_sha256": identity}
    for name, expected in prior.prior.read(previous.ROOT / "result_manifest_v1.json")["files"].items():
        assert prior.digest(previous.ROOT / name) == expected
    source_files = sorted((previous.ROOT / "cells").glob("*/*/*_ridge.json"))
    assert len(source_files) == 360
    files = {}
    for path in source_files:
        prior.resource_guard()
        relative = path.relative_to(previous.ROOT)
        output = ROOT / relative
        if output.exists():
            assert prior.prior.read(output)["identity"] == identity
            files[str(relative)] = prior.digest(output)
            continue
        saved = prior.prior.read(path)
        assert saved["status"] == "complete"
        item = saved["source"]
        original = prior.prior.read(Path(item["path"]))
        training = prior.prior.read(smoke.ROOT / "prepared" / f"{item['task']}.json")
        indices = np.asarray(training["train_indices"], int)
        response = np.asarray(training["observed"], float)
        labels = np.asarray(training["inner_labels"], int)
        matrix = smoke.source.matrix(original["clock"], original["shape"], tuple(saved["modes"]))[indices]
        penalty = smoke.model.amplitude_penalty(2, len(saved["modes"]))
        prediction = np.full(len(response), np.nan)
        failures = []
        for label in sorted(set(labels)):
            train, held = labels != label, labels == label
            try:
                system = smoke.joint.fixed_system(matrix[train], response[train], saved["ridge"], penalty)
                head = smoke.joint.fit_fixed_system(system, saved["floor"])
                prediction[held] = smoke.model.predict_unclipped(head, matrix[held])
            except (RuntimeError, np.linalg.LinAlgError) as error:
                failures.append({"inner_label": int(label), "error": repr(error)})
        finite = np.isfinite(prediction).all()
        result = {
            "identity": identity,
            "source_path": str(path.resolve()),
            "source_sha256": prior.digest(path),
            "status": "complete" if finite and not failures else "failed",
            "failures": failures,
            "inner_prediction": [float(x) if np.isfinite(x) else None for x in prediction],
            "inner_rmse": float(np.sqrt(np.mean((prediction - response) ** 2))) if finite else None,
        }
        prior.save(output, result)
        files[str(relative)] = prior.digest(output)
    prior.save(ROOT / "fits_complete.json", {"identity": identity, "arms": 360, "inner_heads": 1080, "files": files})
    print(json.dumps({"completed_arms": len(files), "identity": identity}))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
