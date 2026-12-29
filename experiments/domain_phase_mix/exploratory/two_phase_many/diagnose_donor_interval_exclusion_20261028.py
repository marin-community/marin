# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP073: transfer existing exclusions to an outward-bounded closed-form donor ODE."""

from __future__ import annotations

import argparse
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import diagnose_shared_memory_gaps_20261028 as previous
from experiments.domain_phase_mix.exploratory.two_phase_many import two_bucket_donor_interval_20261028 as arithmetic

old, source, prior = previous.old, previous.source, previous.prior
ROOT = previous.ROOT.parent / "donor_interval_exclusion"
SCOPE = "tp073_existing216certificates_closedform_p1_decimal80_ode_bounds"
STRENGTHS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-073",
    "scope": SCOPE,
    "nearest_routes": ["TP40-070", "TP40-071", "TP40-062", "TP40-044"],
    "question": "Do the same216positive pair certificates exclude continuouspi for closed-form p1 dynamics?",
    "novelty": "Outward80digitdecimal state enclosures replace quadrature arrays in the fixed-context exclusions",
    "equation": "dm_i=(1-m_i)dH_i-mu*m_i*v_other*dH_other; H_i=4E_i; two constant-mixture segments",
    "one_segment": "k=h+mu*j; q=h/k; m_out=m_in*exp(-k)+q*(1-exp(-k)); identity when k=0",
    "input_semantics": "Saved IEEE epoch increments and donor masses are exact real inputs; total is their exact sum",
    "arithmetic": "80decimaldigits; directed elementary rounding; correctly-rounded exp enlarged by one neighbor",
    "certificates": "All210TP070 and6TP071 saved positive raw weights, no newLP or changed strength/rate grid",
    "bound_logic": "Affine interpolation of upper endpoint column bounds is an upper bound at every pi in[0,1]",
    "falsifier": "Any uncovered interval prevents full ODE exclusion for its configuration; no precision or LP rescue",
    "parameter_scaling": "No new model parameters; numerical proof check only",
    "scope_limits": "Only rate4power1,30existingcontexts,921Cpporders. No full-head, causal or prediction claim",
    "scientific_promotion": False,
    "deadline": "17:59:30UTC28October2026;one local worker;4GiB free disk guard",
}


def prepare() -> None:
    _, metadata, configs, first, last = source.states.frozen.frozen_inputs()
    prior.save(
        ROOT / "prepared_inputs.json",
        {
            "alpha": metadata["alpha"],
            "first": first.tolist(),
            "last": last.tolist(),
            "masses": {clock: config["masses"] for clock, config in configs.items()},
            "rows": 241,
            "rate": 4.0,
            "power": 1.0,
            "strengths": STRENGTHS,
            "semantics": CONTRACT["input_semantics"],
        },
    )


def sources() -> set[Path]:
    return previous.sources() | {
        Path(__file__),
        Path(arithmetic.__file__),
        Path(__file__).with_name("test_two_bucket_donor_interval_20261028.py"),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    return (
        previous.inputs()
        | {
            previous.ROOT / name
            for name in ("registration.json", "summary_v1.json", "audit_report_v1.json", "result_manifest_v1.json")
        }
        | set((previous.ROOT / "cells").glob("*/*.json"))
        | {ROOT / "prepared_inputs.json"}
    )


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


def endpoints(value: arithmetic.Interval) -> list[str]:
    return [str(value.lower), str(value.upper)]


def main() -> None:
    identity = registered()
    metadata = prior.prior.read(ROOT / "prepared_inputs.json")
    first, last = metadata["first"], metadata["last"]
    rate = arithmetic.binary(4.0)
    features, serialized = {}, {}
    maximum_width = Decimal(0)
    maximum_quadrature_difference = 0.0
    with np.load(source.states.ROOT / "prepared/features.npz", allow_pickle=False) as archive:
        original = {"equal_group": archive["phase_cone027"], "global_pool": archive["phase_cone055"]}
    for clock, values in metadata["masses"].items():
        masses = (arithmetic.binary(values[0]), arithmetic.binary(values[1]))
        for mode, strength in enumerate(STRENGTHS):
            prior.resource_guard()
            rows = []
            for index, (early, late) in enumerate(zip(first, last, strict=True)):
                record = arithmetic.temporal_features(
                    (arithmetic.binary(early[0]), arithmetic.binary(early[1])),
                    (arithmetic.binary(late[0]), arithmetic.binary(late[1])),
                    masses,
                    rate,
                    arithmetic.binary(strength),
                )
                rows.append(record)
                for bucket, value in enumerate(record):
                    maximum_width = max(maximum_width, arithmetic.UPPER.subtract(value.upper, value.lower))
                    midpoint = arithmetic.NEAREST.divide(arithmetic.NEAREST.add(value.lower, value.upper), Decimal(2))
                    maximum_quadrature_difference = max(
                        maximum_quadrature_difference, abs(float(midpoint) - original[clock][index, 2 * mode + bucket])
                    )
            features[clock, mode] = rows
            serialized[f"{clock}_m{mode}"] = [[endpoints(value) for value in row] for row in rows]
    prior.save(
        ROOT / "features_v1.json", {"identity": identity, "precision": arithmetic.PRECISION, "features": serialized}
    )
    certificates = list(prior.prior.read(old.ROOT / "certificates_v1.json")["certificates"])
    for path in sorted((previous.ROOT / "cells").glob("*/*.json")):
        item = prior.prior.read(path)
        certificates.append({"family": item["family"], "origin": str(path.resolve()), **item["dual"]})
    assert len(certificates) == 216
    with np.load(prior.ROOT / "prepared/pairs.npz", allow_pickle=False) as archive:
        pairs = archive[old.PAIR_SET]
    results, grouped = [], {}
    for index, certificate in enumerate(certificates):
        prior.resource_guard()
        family = certificate["family"]
        clock = "equal_group" if "equal_group" in family else "global_pool"
        modes = [int(char) for char in family[-2:]]
        weights = [arithmetic.rational(Fraction(*value)) for value in certificate["positive_raw_weights"]]
        assert weights and all(weight.lower > 0 for weight in weights)
        selected = pairs[certificate["pair_indices"]]
        sums = []
        for mode in (modes[1], modes[0]):
            columns = []
            for bucket in (0, 1):
                value = arithmetic.ZERO
                for weight, (good, bad) in zip(weights, selected, strict=True):
                    value = value + weight * (features[clock, mode][bad][bucket] - features[clock, mode][good][bucket])
                columns.append(value)
            sums.append(columns)
        upper = [tuple(Fraction(value.upper) for value in columns) for columns in sums]
        interval = old.interval_for_nonpositive_columns(upper[0], upper[1])
        record = {
            "family": family,
            "source_index": index,
            "pair_indices": certificate["pair_indices"],
            "raw_weights": certificate["positive_raw_weights"],
            "bounded_columns_at_zero": [endpoints(v) for v in sums[0]],
            "bounded_columns_at_one": [endpoints(v) for v in sums[1]],
            "certified_interval": None if interval is None else [old.rational(v) for v in interval],
        }
        results.append(record)
        if interval is not None:
            grouped.setdefault(family, []).append(interval)
    summaries = []
    for family in sorted({item["family"] for item in certificates}):
        merged = old.merged_intervals(grouped.get(family, []))
        summaries.append(
            {
                "family": family,
                "all_pi_excluded": merged == [(Fraction(0), Fraction(1))],
                "intervals": [[old.rational(a), old.rational(b)] for a, b in merged],
            }
        )
    prior.save(ROOT / "certificates_v1.json", {"identity": identity, "certificates": results})
    summary = {
        "identity": identity,
        "families": summaries,
        "fully_excluded_families": sum(x["all_pi_excluded"] for x in summaries),
        "feature_values": 5784,
        "maximum_feature_interval_width": str(maximum_width),
        "maximum_stored_quadrature_difference": maximum_quadrature_difference,
        "scientific_promotion": False,
    }
    prior.save(ROOT / "summary_v1.json", summary)
    print({key: value for key, value in summary.items() if key != "families"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "solve"))
    arguments = parser.parse_args()
    if arguments.stage == "prepare":
        prepare()
    else:
        main()
