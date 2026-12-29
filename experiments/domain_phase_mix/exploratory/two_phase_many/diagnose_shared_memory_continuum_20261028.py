# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP070: certify continuous shared-mixture exclusions from existing LP duals."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_starcoder_shared_memory_mix_20261028 as source,
)

prior = source.prior
ROOT = source.ROOT.parent / "shared_memory_continuum"
PAIR_SET = "github_cpp_g0.1"
SCOPE = "tp070_existing_cpp_duals_continuous_pi_exclusion_fixed_two_contexts"
Interval = tuple[Fraction, Fraction]
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-070",
    "scope": SCOPE,
    "question": "Can existing duals exclude every continuous common mixture weight, rather than just the TP069 pi grid?",
    "context": "Only C++ observed gap .1 BPB, rate 4 and power 1, equal-group and global-pool donor weights",
    "families": "All 15 pairs of the six positive strengths; continuous pi in [0,1]; 30 families",
    "source_duals": "The seven already saved TP069 pi-grid duals per family; 210 certificates, no additional LPs",
    "proof": "Positive sums of pair inequalities are affine in pi. Both bucket sums nonpositive excludes strict order.",
    "arithmetic": "Exact rational arithmetic on the fixed IEEE feature values and positive certificate weights",
    "normalization": "Undo each saved pair row norm in its dual; positive column scales do not affect signs",
    "coverage": "Union the closed pi intervals certified by existing duals; uncovered intervals remain unresolved",
    "model_change": False,
    "parameter_scaling": "Unchanged shared-mixture class; no fitted parameters or response head",
    "nearest_routes": ["TP40-069", "TP40-063", "TP40-062"],
    "novelty": "Analytic exclusion across the full pi interval distinguishes coarse-grid failure from this restriction",
    "falsifier": "A gap in certificate coverage prevents a claim of full continuous-pi exclusion",
    "limitations": "Finite feature arrays and two fixed acquisition contexts; no exact ODE or causal-gain claim",
    "scientific_promotion": False,
    "deadline": "17:59:30 UTC 28 October 2026; one local worker; 4 GiB free disk space",
}


def as_fraction(value: float) -> Fraction:
    return Fraction.from_float(float(value))


def interval_for_nonpositive_columns(at_zero: tuple[Fraction, ...], at_one: tuple[Fraction, ...]) -> Interval | None:
    """Return the closed interval on which all affine certificate columns are nonpositive."""
    lower, upper = Fraction(0), Fraction(1)
    for zero, one in zip(at_zero, at_one, strict=True):
        slope = one - zero
        if slope == 0:
            if zero > 0:
                return None
        elif slope > 0:
            upper = min(upper, -zero / slope)
        else:
            lower = max(lower, -zero / slope)
    return (lower, upper) if lower <= upper else None


def merged_intervals(intervals: list[Interval]) -> list[Interval]:
    """Merge closed intervals without treating an uncovered gap as covered."""
    merged: list[Interval] = []
    for lower, upper in sorted(intervals):
        if not merged or lower > merged[-1][1]:
            merged.append((lower, upper))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], upper))
    return merged


def rational(value: Fraction) -> list[int]:
    return [value.numerator, value.denominator]


def sources() -> set[Path]:
    return source.sources() | {
        Path(__file__),
        Path(__file__).with_name("test_shared_memory_continuum_20261028.py"),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    paths = source.inputs() | {
        source.ROOT / name
        for name in (
            "registration.json",
            "complete.json",
            "audit_report_v1.json",
            "result_manifest_v1.json",
            "prepared/features.npz",
            "prepared/specifications.json",
            "prepared/complete.json",
        )
    }
    paths.update((source.ROOT / "cells" / PAIR_SET).glob("*_shared_*.json"))
    return paths


def registered() -> str:
    record = prior.prior.read(ROOT / "registration.json")
    assert record["status"] == "registered" and record["contract"] == CONTRACT
    assert record["environment"] == source.benchmark.environment_identity()
    for field, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(record[field]) == {str(p.resolve()) for p in paths}
        for name, expected in record[field].items():
            assert prior.digest(Path(name)) == expected
    identity = prior.digest(ROOT / "registration.json")
    assert prior.prior.read(ROOT / "execution_approval.json") == {"scope": SCOPE, "registration_sha256": identity}
    return identity


def certificate(raw: np.ndarray, mixed: np.ndarray, modes: list[int], pairs: np.ndarray, saved: dict) -> dict:
    """Lift one numerical LP dual into an exact affine sign certificate."""
    transform = saved["transformation"]
    active = np.asarray(transform["active_columns"], int)
    z = (mixed[:, active] - np.asarray(transform["offsets"])) / np.asarray(transform["spans"])
    selected_pairs = pairs[np.asarray(saved["dual_pair_indices"], int)]
    differences = z[selected_pairs[:, 1]] - z[selected_pairs[:, 0]]
    norms = np.maximum(1, np.linalg.norm(differences, axis=1))
    weights = tuple(
        as_fraction(weight) / as_fraction(norm) for weight, norm in zip(saved["dual_weights"], norms, strict=True)
    )
    assert weights and all(weight > 0 for weight in weights)
    endpoints = []
    for mode in (modes[1], modes[0]):
        endpoints.append(
            tuple(
                sum(
                    (
                        weight * (as_fraction(raw[bad, 2 * mode + bucket]) - as_fraction(raw[good, 2 * mode + bucket]))
                        for weight, (good, bad) in zip(weights, selected_pairs, strict=True)
                    ),
                    Fraction(0),
                )
                for bucket in (0, 1)
            )
        )
    interval = interval_for_nonpositive_columns(*endpoints)
    if interval is not None:
        for pi in interval:
            assert all((1 - pi) * zero + pi * one <= 0 for zero, one in zip(*endpoints, strict=True))
    return {
        "pair_indices": saved["dual_pair_indices"],
        "positive_raw_weights": [rational(weight) for weight in weights],
        "raw_columns_at_zero": [rational(value) for value in endpoints[0]],
        "raw_columns_at_one": [rational(value) for value in endpoints[1]],
        "certified_interval": None if interval is None else [rational(value) for value in interval],
    }


def main() -> None:
    identity = registered()
    specs = prior.prior.read(source.ROOT / "prepared/specifications.json")
    with np.load(source.ROOT / "prepared/features.npz", allow_pickle=False) as archive:
        mixed = {key: archive[key] for key in archive.files if "_shared_" in key}
    with np.load(source.states.ROOT / "prepared/features.npz", allow_pickle=False) as archive:
        raw = {base: archive[base] for base in {specs[key]["base_matrix"] for key in mixed}}
    with np.load(prior.ROOT / "prepared/pairs.npz", allow_pickle=False) as archive:
        pairs = archive[PAIR_SET]
    records, grouped = [], {}
    for key, matrix in sorted(mixed.items()):
        prior.resource_guard()
        spec = specs[key]
        saved = prior.prior.read(source.ROOT / "cells" / PAIR_SET / f"{key}.json")
        assert saved["status"] == "certified_arithmetic" and saved["upper_margin"] < 0
        result = certificate(raw[spec["base_matrix"]], matrix, spec["modes"], pairs, saved)
        group = spec["family"] + "_m" + "".join(str(index) for index in spec["modes"])
        records.append({"matrix": key, "family": group, "origin_pi": spec["share"], **result})
        grouped.setdefault(group, []).append(result)
    assert len(records) == 210 and len(grouped) == 30
    summaries = []
    for group, items in sorted(grouped.items()):
        assert len(items) == 7
        intervals = [
            tuple(Fraction(*value) for value in item["certified_interval"])
            for item in items
            if item["certified_interval"] is not None
        ]
        union = merged_intervals(intervals)
        summaries.append(
            {
                "family": group,
                "intervals": [[rational(a), rational(b)] for a, b in union],
                "intervals_approximate": [[float(a), float(b)] for a, b in union],
                "all_pi_excluded": union == [(Fraction(0), Fraction(1))],
            }
        )
    prior.save(ROOT / "certificates_v1.json", {"identity": identity, "certificates": records})
    prior.save(
        ROOT / "summary_v1.json",
        {
            "identity": identity,
            "families": summaries,
            "fully_excluded_families": sum(x["all_pi_excluded"] for x in summaries),
            "scientific_promotion": False,
        },
    )
    print(
        {
            "certificates": len(records),
            "families": len(summaries),
            "fully_excluded": sum(x["all_pi_excluded"] for x in summaries),
        }
    )


if __name__ == "__main__":
    main()
