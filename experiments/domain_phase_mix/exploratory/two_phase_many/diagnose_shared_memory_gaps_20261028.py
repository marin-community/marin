# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP071: resolve only the remaining shared-weight certificate gaps."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import diagnose_shared_memory_continuum_20261028 as old

source, prior = old.source, old.prior
ROOT = old.ROOT.parent / "shared_memory_gaps"
SCOPE = "tp071_adaptive_exact_certificates_only_three_unresolved_common_mixes"
LIMIT = 32
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-071",
    "scope": SCOPE,
    "nearest_routes": ["TP40-069", "TP40-070"],
    "question": "Do the four uncovered pi intervals contain feasible orders or need new exclusion certificates?",
    "novelty": "Query existing fixed features only inside TP070 certificate gaps, with exact primal or dual checks",
    "contexts": "Only TP070 unresolved pool-proportional families m04, m14 and m25; C++ gap .1",
    "query_rule": "Midpoint of largest uncovered interval; leftmost tie; at most32 LPs per family",
    "stopping": "Stop each family on full exclusion, an exact positive primal witness, invalid progress, or budget",
    "primal": "Convert LP amplitudes divided by positive column scales to rational values; check every raw pair",
    "dual": "Use TP070 normalization and exact affine certificate interval; require midpoint containment",
    "exactness": "Exact rational arithmetic on stored IEEE feature values; no ODE-error or causal-gain certificate",
    "parameter_scaling": "No estimator or parameter change; existing common-pi two-amplitude ordering class",
    "falsifier": "Any exact positive witness refutes full exclusion for that family; unresolved gaps stay unresolved",
    "model_change": False,
    "scientific_promotion": False,
    "deadline": "17:59:30UTC28October2026; one local worker; 4GiB free disk guard",
}


def uncovered(intervals: list[old.Interval]) -> list[old.Interval]:
    """Return gaps between closed excluded intervals in the unit domain."""
    gaps = []
    end = Fraction(0)
    for lower, upper in old.merged_intervals(intervals):
        if lower > end:
            gaps.append((end, lower))
        end = max(end, upper)
    if end < 1:
        gaps.append((end, Fraction(1)))
    return gaps


def exact_primal_margin(
    raw: np.ndarray, modes: list[int], pairs: np.ndarray, pi: Fraction, amplitudes: tuple[Fraction, ...]
) -> Fraction:
    """Return the smallest exact raw score difference for a proposed nonnegative witness."""
    assert len(amplitudes) == 2 and min(amplitudes) >= 0 and max(amplitudes) > 0
    differences = []
    for good, bad in pairs:
        value = Fraction(0)
        for bucket, amplitude in enumerate(amplitudes):
            first = old.as_fraction(raw[bad, 2 * modes[0] + bucket]) - old.as_fraction(raw[good, 2 * modes[0] + bucket])
            second = old.as_fraction(raw[bad, 2 * modes[1] + bucket]) - old.as_fraction(raw[good, 2 * modes[1] + bucket])
            value += amplitude * (pi * first + (1 - pi) * second)
        differences.append(value)
    return min(differences)


def sources() -> set[Path]:
    return old.sources() | {
        Path(__file__),
        Path(__file__).with_name("test_shared_memory_gaps_20261028.py"),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    return old.inputs() | {
        old.ROOT / name
        for name in (
            "registration.json",
            "summary_v1.json",
            "certificates_v1.json",
            "audit_report_v1.json",
            "result_manifest_v1.json",
        )
    }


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


def main() -> None:
    identity = registered()
    families = [
        item for item in prior.prior.read(old.ROOT / "summary_v1.json")["families"] if not item["all_pi_excluded"]
    ]
    assert {item["family"] for item in families} == {
        "shared_mix_global_pool_m04",
        "shared_mix_global_pool_m14",
        "shared_mix_global_pool_m25",
    }
    specs = prior.prior.read(source.ROOT / "prepared/specifications.json")
    with np.load(source.states.ROOT / "prepared/features.npz", allow_pickle=False) as archive:
        raw = archive["phase_cone055"]
    with np.load(prior.ROOT / "prepared/pairs.npz", allow_pickle=False) as archive:
        pairs = archive[old.PAIR_SET]
    summaries = []
    for family in families:
        name = family["family"]
        modes = [int(char) for char in name[-2:]]
        assert specs[f"global_pool_shared_m{''.join(map(str, modes))}_q0"]["base_matrix"] == "phase_cone055"
        intervals = [tuple(Fraction(*v) for v in item) for item in family["intervals"]]
        status, queries = "budget_exhausted", 0
        for index in range(LIMIT):
            prior.resource_guard()
            gaps = uncovered(intervals)
            if not gaps:
                status = "all_pi_excluded"
                break
            lower, upper = min(gaps, key=lambda gap: (-(gap[1] - gap[0]), gap[0]))
            pi = (lower + upper) / 2
            destination = ROOT / "cells" / name / f"query{index:02d}.json"
            if destination.exists():
                record = prior.prior.read(destination)
                assert (record["identity"], record["family"], record["pi"]) == (identity, name, old.rational(pi))
            else:
                mixed = source.shared_features(raw, modes[0], modes[1], float(pi))
                matrix, transform = source.eq.equilibrate(mixed)
                assert transform["active_columns"] == [0, 1]
                result = prior.margin_certificate(prior.feature_differences(matrix, pairs))
                result["transformation"] = transform
                record = {
                    "identity": identity,
                    "family": name,
                    "pi": old.rational(pi),
                    "pi_approximate": float(pi),
                    "gap": [old.rational(lower), old.rational(upper)],
                    "numerical_lp": result,
                }
                if "coefficients" in result:
                    amplitudes = tuple(
                        old.as_fraction(a) / old.as_fraction(b)
                        for a, b in zip(result["coefficients"], transform["spans"], strict=True)
                    )
                    margin = exact_primal_margin(raw, modes, pairs, pi, amplitudes)
                    record["primal"] = {
                        "raw_amplitudes": [old.rational(a) for a in amplitudes],
                        "minimum_raw_difference": old.rational(margin),
                        "positive": margin > 0,
                    }
                if "dual_pair_indices" in result:
                    record["dual"] = old.certificate(raw, mixed, modes, pairs, result)
                prior.save(destination, record)
            queries += 1
            if record.get("primal", {}).get("positive", False):
                status = "positive_exact_witness"
                break
            interval = record.get("dual", {}).get("certified_interval")
            if interval is None:
                status = "unresolved_no_certificate"
                break
            lo, hi = (Fraction(*v) for v in interval)
            if not lo <= pi <= hi or lo == hi:
                status = "unresolved_no_interval_progress"
                break
            intervals = old.merged_intervals([*intervals, (lo, hi)])
        if not uncovered(intervals):
            status = "all_pi_excluded"
        summaries.append(
            {
                "family": name,
                "status": status,
                "queries": queries,
                "excluded_intervals": [[old.rational(a), old.rational(b)] for a, b in intervals],
                "unresolved_intervals": [[old.rational(a), old.rational(b)] for a, b in uncovered(intervals)],
            }
        )
    prior.save(ROOT / "summary_v1.json", {"identity": identity, "families": summaries, "scientific_promotion": False})
    print([{k: item[k] for k in ("family", "status", "queries")} for item in summaries])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
