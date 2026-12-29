# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP075: exact dual bounds at frozen head geometries and stored objective budgets."""

import argparse
import gzip
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_conditional_head_sensitivity_20261028 as previous,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import exact_quadratic_dual_20261028 as exact
from experiments.domain_phase_mix.exploratory.two_phase_many import two_bucket_donor_interval_20261028 as enclosure

ROOT = previous.ROOT.parent / "conditional_head_outer_bounds"
prior = previous.prior
SCOPE = "tp075_exact_quadratic_dual_bounds_all45heads_three_tied_queries_fourbudgets"
CONTRACT: dict[str, Any] = {
    "candidate_id": "TP40-075",
    "scope": SCOPE,
    "nearest_routes": ["TP40-074", "TP40-068", "TP40-073"],
    "novelty": "Dual outer bounds replace feasible-span inference; same fixed heads and objective budgets",
    "inputs": "Storeddesign/response/query/floor/budgetasexactrealbinaryinputs;all45heads/3ties/4budgets",
    "equation": "Upper(q)=(q+nu)'Ginv*h+(q+nu)'Ginv*(q+nu)/(4t)+t*(B-C+h'Ginv*h)",
    "constraints": "t>0;nu_intercept=0;nu_coefficients>=0;allnormal-equationanddualalgebraexactrational",
    "proposal": "t=q0/(2g0)ifpositivefiniteelse1;nu=max(2tg-q,0),nu0=0;g= D'(Dtheta_witness-z)",
    "bounds": "Applyqandminusq;80digitoutwarddecimalexpplusfixedfloor;no post-resultdual tuning",
    "parameter_scaling": "No model parameters or new empirical fits",
    "falsifier": "If observed tied loss is outside outer range, coefficients cannot reach it within fixed stored budget",
    "failure_policy": "Exactsingularmatrixornonfiniteproposalsunresolved;preserveallheadsandbudgets",
    "held_barrier": "All45heads complete before joining any held label",
    "interpretation": "Conditional mathematical bounds only; neither statistical confidence nor floor-only attribution",
    "scientific_promotion": False,
    "deadline": "17:59:30UTC28October2026;one local worker;4GiB guard",
}


def sources() -> set[Path]:
    return previous.sources() | {
        Path(__file__),
        Path(exact.__file__),
        Path(enclosure.__file__),
        Path(__file__).with_name("test_exact_quadratic_dual_20261028.py"),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    return previous.inputs() | {previous.ROOT / "result_manifest_v1.json"}


def registered() -> str:
    record = prior.prior.read(ROOT / "registration.json")
    assert record["status"] == "registered" and record["contract"] == CONTRACT
    assert record["environment"] == previous.smoke.source.oracle.benchmark.environment_identity()
    for field, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(record[field]) == {str(path.resolve()) for path in paths}
        for name, expected in record[field].items():
            assert prior.digest(Path(name)) == expected
    for name, expected in prior.prior.read(previous.ROOT / "result_manifest_v1.json")["files"].items():
        assert prior.digest(previous.ROOT / name) == expected
    identity = prior.digest(ROOT / "registration.json")
    assert prior.prior.read(ROOT / "execution_approval.json") == {"scope": SCOPE, "registration_sha256": identity}
    return identity


def rational(value: Fraction) -> list[int]:
    return [value.numerator, value.denominator]


def solve() -> None:
    identity = registered()
    prepared = prior.prior.read(previous.ROOT / "prepared.json")
    query_indices = [index for index, row in enumerate(prepared["queries"]) if row["role"] == "tied_test"]
    assert len(query_indices) == 3
    for item in prepared["heads"]:
        prior.resource_guard()
        folder = ROOT / "cells" / item["task"] / item["family"]
        receipt_path = folder / "complete.json"
        if receipt_path.exists():
            receipt = prior.prior.read(receipt_path)
            assert receipt["identity"] == identity
            if receipt["status"] == "unresolved_singular":
                continue
            assert prior.digest(folder / "certificates.json.gz") == receipt["archive_sha256"]
            continue
        origin = previous.ROOT / "cells" / item["task"] / item["family"]
        source_receipt = prior.prior.read(origin / "complete.json")
        with np.load(origin / "witnesses.npz", allow_pickle=False) as archive:
            design, response = archive["design"], archive["response"]
            raw_design = [[Fraction(float(value)) for value in row] for row in design]
            raw_response = [Fraction(float(value)) for value in response]
            gram, linear, constant = exact.normal_equations(raw_design, raw_response)
            raw_baseline = [Fraction(float(value)) for value in archive["baseline"]]
            baseline_objective = sum(
                (exact.dot(row, raw_baseline) - target) ** 2
                for row, target in zip(raw_design, raw_response, strict=True)
            )
            try:
                inverse = exact.inverse(gram)
            except ArithmeticError as error:
                prior.save(receipt_path, {"identity": identity, "status": "unresolved_singular", "reason": str(error)})
                continue
            center = exact.matvec(inverse, linear)
            minimum = constant - exact.dot(linear, center)
            assert minimum >= 0
            records, fallbacks = [], 0
            for number, relative in enumerate(previous.BUDGETS):
                budget = Fraction(float(source_receipt["diagnostics"][number]["budget"]))
                assert baseline_objective <= budget
                for query_index in query_indices:
                    q = archive["query"][query_index]
                    endpoints, certificates = [], []
                    for sign, side in ((-1, "lower"), (1, "upper")):
                        parameters = archive[f"{side}{number}"][query_index]
                        direction = sign * q
                        gradient = design.T @ (design @ parameters - response)
                        multiplier = float(direction[0] / (2 * gradient[0])) if gradient[0] != 0 else float("nan")
                        fallback = not (np.isfinite(multiplier) and multiplier > 0)
                        if fallback:
                            multiplier = 1.0
                            fallbacks += 1
                        dual = np.maximum(2 * multiplier * gradient - direction, 0)
                        dual[0] = 0
                        if not np.isfinite(dual).all():
                            certificates.append({"status": "unresolved_nonfinite_dual", "side": side})
                            continue
                        bound = exact.upper_bound(
                            inverse,
                            linear,
                            constant,
                            budget,
                            [Fraction(float(value)) for value in direction],
                            Fraction(multiplier),
                            [Fraction(float(value)) for value in dual],
                        )
                        endpoint = sign * bound
                        transformed = enclosure.binary(float(archive["floor"])) + enclosure.rational(endpoint).exp()
                        endpoints.append(str(transformed.lower if sign == -1 else transformed.upper))
                        certificates.append(
                            {
                                "status": "complete",
                                "side": side,
                                "multiplier": multiplier,
                                "nonnegative_dual": dual.tolist(),
                                "fallback": fallback,
                                "log_bound": rational(endpoint),
                            }
                        )
                    records.append(
                        {
                            "query_index": query_index,
                            "relative_budget": relative,
                            "budget": rational(budget),
                            "status": "complete" if len(endpoints) == 2 else "unresolved",
                            "bpb_endpoints": endpoints,
                            "certificates": certificates,
                        }
                    )
            result = {
                "identity": identity,
                "head": item,
                "inverse_gram": [[rational(value) for value in row] for row in inverse],
                "records": records,
            }
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "certificates.json.gz"
            temporary = folder / "certificates.tmp"
            temporary.write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
            temporary.replace(path)
            prior.save(
                receipt_path,
                {
                    "identity": identity,
                    "status": "complete",
                    "archive_sha256": prior.digest(path),
                    "records": len(records),
                    "unresolved_records": sum(record["status"] != "complete" for record in records),
                    "multiplier_fallbacks": fallbacks,
                },
            )
    prior.save(ROOT / "solve_complete.json", {"identity": identity, "heads": 45})


def score() -> None:
    identity = registered()
    assert prior.prior.read(ROOT / "solve_complete.json") == {"identity": identity, "heads": 45}
    prepared = prior.prior.read(previous.ROOT / "prepared.json")
    outcomes = pd.read_csv(previous.smoke.DATA / "outcomes.csv", float_precision="round_trip")
    records, failures = [], []
    for item in prepared["heads"]:
        prior.resource_guard()
        folder = ROOT / "cells" / item["task"] / item["family"]
        receipt = prior.prior.read(folder / "complete.json")
        if receipt["status"] != "complete":
            failures.append({**item, "reason": receipt["status"]})
            continue
        assert prior.digest(folder / "certificates.json.gz") == receipt["archive_sha256"]
        saved = json.loads(gzip.decompress((folder / "certificates.json.gz").read_bytes()))
        for record in saved["records"]:
            if record["status"] != "complete":
                failures.append({**item, "query": record["query_index"], "budget": record["relative_budget"]})
                continue
            index = record["query_index"]
            observed = float(outcomes[previous.smoke.TASKS[item["task"]]].iloc[prepared["query_indices"][index]])
            lower, upper = [Decimal(value) for value in record["bpb_endpoints"]]
            assert lower <= upper
            records.append(
                {
                    "task": item["task"],
                    "family": item["family"],
                    **prepared["queries"][index],
                    "relative_budget": record["relative_budget"],
                    "observed": observed,
                    "lower_bound": float(lower),
                    "upper_bound": float(upper),
                    "observed_outside": not lower <= Decimal.from_float(observed) <= upper,
                    "observed_above_upper": Decimal.from_float(observed) > upper,
                    "observed_below_lower": Decimal.from_float(observed) < lower,
                }
            )
    frame = pd.DataFrame(records)
    frame.to_csv(ROOT / "outer_bounds_v1.csv", index=False)
    prior.save(
        ROOT / "score_complete.json",
        {"identity": identity, "rows": len(frame), "failures": failures, "scientific_promotion": False},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("solve", "score"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {"solve": solve, "score": score}[args.stage]()
