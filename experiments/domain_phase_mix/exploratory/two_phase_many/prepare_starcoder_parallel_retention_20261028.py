# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP064: metadata-only donor/additive feature expansion to all StarCoder rows."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import diagnose_starcoder_donor_clock_20261028 as donor
from experiments.domain_phase_mix.exploratory.two_phase_many import tpp40_parallel_retention_20261028 as model

prior = donor.prior
DATA = prior.prior.h.DATA
ROOT = donor.ROOT.parent / "parallel_retention_features"
SCOPE = "tp064_metadata_only_346row_feature_bank_and_pure_estimator_checks"
CONTRACT = {
    "candidate_id": "TP40-064",
    "scope": SCOPE,
    "rows": 346,
    "reused_rows_per_context": 241,
    "new_rows_per_context": 105,
    "contexts": 336,
    "new_state_pairs": 35280,
    "clock_readout": "Frozen donor-hazard law with additive retained benefit",
    "states": "Reuse audited 241-row arrays; integrate remaining 105 covariates at unchanged precision",
    "outcome_access": False,
    "fitting": False,
    "scientific_promotion": False,
    "pure_estimator": (
        "MARINER-style two-stage log-head; training-median floor; ridge on summed per-bucket benefit amplitudes"
    ),
    "deadline": "17:59:30 UTC 28 October 2026; 4 GiB free space; at most four local workers",
}


def sources() -> set[Path]:
    return donor.sources() | {
        Path(__file__),
        Path(model.__file__),
        Path(model.temporal.__file__),
        Path(model.mariner.__file__),
        Path(model.__file__).with_name("test_tpp40_parallel_retention_20261028.py"),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    return {DATA / name for name in ("policies.npz", "metadata.json", "rows.csv", "folds.csv")} | {
        donor.ROOT / "registration.json",
        donor.ROOT / "audit_report_v1.json",
        donor.ROOT / "prepared/features.npz",
        donor.ROOT / "prepared/specifications.json",
        donor.ROOT / "prepared/complete.json",
        prior.ROOT / "prepared/rows.json",
    }


def registered() -> str:
    value = prior.prior.read(ROOT / "registration.json")
    assert value["status"] == "registered" and value["contract"] == CONTRACT
    for field, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(value[field]) == {str(p.resolve()) for p in paths}
        for filename, expected in value[field].items():
            assert prior.digest(Path(filename)) == expected
    identity = prior.digest(ROOT / "registration.json")
    assert prior.prior.read(ROOT / "execution_approval.json") == {
        "scope": SCOPE,
        "registration_sha256": identity,
    }
    return identity


@lru_cache(maxsize=1)
def arrays() -> tuple[dict, dict, np.ndarray, np.ndarray, np.ndarray, dict]:
    _, metadata, configs, _, _ = donor.backend.frozen_inputs()
    with np.load(DATA / "policies.npz", allow_pickle=False) as archive:
        first, last = archive["phase0_epochs"], archive["phase1_epochs"]
    indices = np.asarray(prior.prior.read(prior.ROOT / "prepared/rows.json")["indices"], int)
    specs = prior.prior.read(donor.ROOT / "prepared/specifications.json")
    reused = {}
    with np.load(donor.ROOT / "prepared/features.npz", allow_pickle=False) as archive:
        for key, spec in specs.items():
            if spec["family"] not in ("full_additive_equal_group", "full_additive_global_pool"):
                continue
            shape = spec["shape"]
            if shape["threshold"] != 1.0:
                continue
            clock = spec["family"].removeprefix("full_additive_")
            reused[clock, shape["rate"], shape["power"], spec["mu"]] = -archive[key][:, :2]
    assert len(reused) == 336 and len(first) == 346 and len(indices) == 241
    return metadata, configs, first, last, indices, reused


def context_features(job: tuple[dict, str]) -> None:
    spec, identity = job
    folder = ROOT / "contexts" / spec["key"]
    receipt = folder / "complete.json"
    if receipt.exists():
        value = prior.prior.read(receipt)
        assert value["identity"] == identity and value["spec"] == spec
        assert prior.digest(folder / "features.npz") == value["features_sha256"]
        return
    prior.resource_guard()
    metadata, configs, first, last, indices, reused = arrays()
    benefit = np.full_like(first, np.nan)
    benefit[indices] = reused[spec["clock"], spec["rate"], spec["power"], spec["mu"]]
    missing = np.setdiff1d(np.arange(len(first)), indices)
    collected, failures, successes = [], [], []
    for index in missing:
        prior.resource_guard()
        try:
            state = donor.backend.state_readout(
                first[index], last[index], metadata["alpha"], spec, configs[spec["clock"]]
            )
            benefit[index] = state["additive_benefit"]
            collected.append(state)
            successes.append(int(index))
        except (ArithmeticError, ValueError, AssertionError) as error:
            failures.append({"index": int(index), "exception": type(error).__name__, "message": str(error)})
    folder.mkdir(parents=True, exist_ok=True)
    saved = {name: np.stack([record[name] for record in collected]) for name in collected[0]} if collected else {}
    saved |= {"all_benefit": benefit, "new_indices": np.asarray(successes, int), "reused_indices": indices}
    path = folder / "features.npz"
    np.savez_compressed(path, **saved)
    prior.save(
        receipt,
        {
            "identity": identity,
            "spec": spec,
            "reused": len(indices),
            "new_successes": len(successes),
            "failures": failures,
            "features_sha256": prior.digest(path),
        },
    )


def prepare(workers: int) -> None:
    identity = registered()
    if (ROOT / "complete.json").exists():
        complete = prior.prior.read(ROOT / "complete.json")
        assert complete["identity"] == identity
        for name, expected in complete["files"].items():
            assert prior.digest(ROOT / name) == expected
        return
    contexts = donor.backend.contexts()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(context_features, [(spec, identity) for spec in contexts]):
            pass
    receipts = [prior.prior.read(ROOT / "contexts" / spec["key"] / "complete.json") for spec in contexts]
    assert sum(record["new_successes"] for record in receipts) == 35280
    assert not any(record["failures"] for record in receipts)
    matrices = {}
    for spec, record in zip(contexts, receipts, strict=True):
        path = ROOT / "contexts" / spec["key"] / "features.npz"
        assert prior.digest(path) == record["features_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            matrices[spec["key"]] = archive["all_benefit"]
            assert np.isfinite(matrices[spec["key"]]).all()
    np.savez_compressed(ROOT / "features.npz", **matrices)
    prior.save(ROOT / "contexts.json", contexts)
    prior.save(
        ROOT / "complete.json",
        {
            "identity": identity,
            "contexts": len(contexts),
            "new_state_pairs": 35280,
            "files": {name: prior.digest(ROOT / name) for name in ("features.npz", "contexts.json")},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.workers not in range(1, 5):
        raise ValueError("Use one to four local workers")
    prepare(arguments.workers)
