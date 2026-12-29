# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP069: fewer amplitude coefficients in already positive ordering contexts."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import benchmark_two_phase_20260921 as benchmark
from experiments.domain_phase_mix.exploratory.two_phase_many import diagnose_starcoder_minimal_modes_20261028 as old

prior, eq, states = old.prior, old.eq, old.states
ROOT = old.ROOT.parent / "shared_memory_mix"
SCOPE = "tp069_fixed_positive_contexts_shared_mixture_or_bucket_assignment_4230LPs"
SHARES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
STRENGTHS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-069",
    "scope": SCOPE,
    "question": "Do the large-gap witnesses still exist when the component mixture weight is shared across buckets?",
    "nearest_routes": ["TP40-062", "TP40-063", "TP40-064", "WSD80-SUR-089", "WSD80-SUR-095"],
    "context": "Only the two already positive rate 4, power 1 donor/additive contexts, one per mass scheme",
    "shared_mix": "Delta_i=pi*Delta_i(mu0)+(1-pi)*Delta_i(mu1); one pi shared across buckets; separate nonnegative A_i",
    "shared_grid": "All 15 pairs of six positive strengths and pi in 0, .1, .25, .5, .75, .9, 1",
    "assignment_control": "One independently selected strength for each of the two buckets; all 36 ordered assignments",
    "amplitudes": "Two temporal coefficients per candidate, one per bucket; explicit native and harm variation removed",
    "future_parameter_scaling": (
        "Shared mix would use 2B benefit/harm amplitudes plus 3 temporal scalars, versus 3B amplitudes plus 2 strengths"
    ),
    "rows": "Same 241 asymmetric rows and 15 observed-order pair sets; all development evidence",
    "matrices": 282,
    "lp_cells": 4230,
    "mixing_order": "Combine raw physical features before column equilibration",
    "positive_meaning": "Existence of a smaller sufficient family on the tested contexts; not response prediction",
    "negative_meaning": "Only these fixed contexts and this pi grid; cannot reject every shape or continuous pi",
    "new_state_integration": False,
    "new_response_fit": False,
    "scientific_promotion": False,
    "deadline": "17:59:30 UTC 28 October 2026; 4 GiB free; one local worker; run after current four-worker fit",
}


def shared_features(raw: np.ndarray, first: int, second: int, share: float) -> np.ndarray:
    """Mix physical temporal features with a common component weight."""
    return share * raw[:, 2 * first : 2 * first + 2] + (1 - share) * raw[:, 2 * second : 2 * second + 2]


def assigned_features(raw: np.ndarray, web: int, code: int) -> np.ndarray:
    """Give each bucket one retained-memory strength."""
    return raw[:, [2 * web, 2 * code + 1]]


def sources() -> set[Path]:
    return old.sources() | {
        Path(__file__),
        Path(benchmark.__file__),
        Path(__file__).with_name("test_starcoder_shared_memory_mix_20261028.py"),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    return old.inputs() | {
        old.ROOT / "registration.json",
        old.ROOT / "audit_report_v1.json",
        old.ROOT / "result_manifest_v1.json",
    }


def registered() -> str:
    registration = prior.prior.read(ROOT / "registration.json")
    assert registration["status"] == "registered" and registration["contract"] == CONTRACT
    assert registration["environment"] == benchmark.environment_identity()
    for field, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(registration[field]) == {str(p.resolve()) for p in paths}
        for filename, expected in registration[field].items():
            assert prior.digest(Path(filename)) == expected
    identity = prior.digest(ROOT / "registration.json")
    assert prior.prior.read(ROOT / "execution_approval.json") == {"scope": SCOPE, "registration_sha256": identity}
    return identity


def prepare() -> None:
    identity = registered()
    if (ROOT / "prepared/complete.json").exists():
        receipt = prior.prior.read(ROOT / "prepared/complete.json")
        assert receipt["identity"] == identity
        for name, expected in receipt["files"].items():
            assert prior.digest(ROOT / "prepared" / name) == expected
        return
    previous = prior.prior.read(states.ROOT / "prepared/specifications.json")
    complete = prior.prior.read(states.ROOT / "prepared/complete.json")
    for name, expected in complete["files"].items():
        assert prior.digest(states.ROOT / "prepared" / name) == expected
    matrices, specs = {}, {}
    with np.load(states.ROOT / "prepared/features.npz", allow_pickle=False) as archive:
        for base, spec in previous.items():
            if spec["family"] not in ("phase_additive_equal_group_cone", "phase_additive_global_pool_cone"):
                continue
            if spec["rate"] != 4 or spec["power"] != 1:
                continue
            clock = "equal_group" if "equal_group" in spec["family"] else "global_pool"
            raw = archive[base]
            for first, second in itertools.combinations(range(6), 2):
                for share_index, share in enumerate(SHARES):
                    key = f"{clock}_shared_m{first}{second}_q{share_index}"
                    matrices[key] = shared_features(raw, first, second, share)
                    specs[key] = {
                        "family": "shared_mix_" + clock,
                        "base_matrix": base,
                        "modes": [first, second],
                        "strengths": [STRENGTHS[first], STRENGTHS[second]],
                        "share": share,
                    }
            for web, code in itertools.product(range(6), repeat=2):
                key = f"{clock}_assigned_m{web}{code}"
                matrices[key] = assigned_features(raw, web, code)
                specs[key] = {
                    "family": "bucket_assignment_" + clock,
                    "base_matrix": base,
                    "modes": [web, code],
                    "strengths": [STRENGTHS[web], STRENGTHS[code]],
                    "share": None,
                }
    assert len(matrices) == CONTRACT["matrices"]
    output = ROOT / "prepared"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "features.npz", **matrices)
    prior.save(output / "specifications.json", specs)
    prior.save(
        output / "complete.json",
        {
            "identity": identity,
            "files": {name: prior.digest(output / name) for name in ("features.npz", "specifications.json")},
        },
    )


def solve() -> None:
    identity = registered()
    receipt = prior.prior.read(ROOT / "prepared/complete.json")
    assert receipt["identity"] == identity
    for name, expected in receipt["files"].items():
        assert prior.digest(ROOT / "prepared" / name) == expected
    with np.load(ROOT / "prepared/features.npz", allow_pickle=False) as archive:
        features = {key: archive[key] for key in archive.files}
    with np.load(prior.ROOT / "prepared/pairs.npz", allow_pickle=False) as archive:
        pairs = {key: archive[key] for key in archive.files}
    count = 0
    with threadpool_limits(limits=1):
        for key, raw in features.items():
            matrix, transform = eq.equilibrate(raw)
            for pair_key, pair in pairs.items():
                prior.resource_guard()
                count += 1
                output = ROOT / "cells" / pair_key / f"{key}.json"
                if output.exists():
                    saved = prior.prior.read(output)
                    assert (saved["identity"], saved["matrix"], saved["pair_set"]) == (identity, key, pair_key)
                    continue
                result: dict[str, Any] = (
                    prior.margin_certificate(prior.feature_differences(matrix, pair))
                    if matrix.shape[1]
                    else {"status": "all_features_constant", "pairs": len(pair)}
                )
                if "coefficients" in result:
                    weights = np.asarray(result["coefficients"])
                    weak = np.isin(transform["active_columns"], transform["floating_resolution_columns"])
                    result["weak_column_weight"] = float(weights[weak].sum())
                    result["raw_amplitudes_on_active_columns"] = (weights / np.asarray(transform["spans"])).tolist()
                prior.save(
                    output,
                    {"identity": identity, "matrix": key, "pair_set": pair_key, "transformation": transform} | result,
                )
    assert count == CONTRACT["lp_cells"]
    prior.save(ROOT / "complete.json", {"identity": identity, "cells": count, "scientific_promotion": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "solve"))
    arguments = parser.parse_args()
    if arguments.stage == "prepare":
        prepare()
    else:
        solve()
