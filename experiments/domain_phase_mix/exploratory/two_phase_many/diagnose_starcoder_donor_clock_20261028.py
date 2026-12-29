# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "scipy", "threadpoolctl"]
# ///
"""TP062: paired donor-hazard clock and readout capacity on measured covariates."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_starcoder_additive_readout_20261028 as frozen,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    tpp40_competitive_hazard_clock_20261015 as competitive,
)

prior, eq = frozen.prior, frozen.eq
ROOT = frozen.ROOT.parent / "donor_clock_ordering"
SCOPE = "tp062_donor_hazard_clock_80976states_82320ordinal_cells"
CONTRACT = {
    "candidate_id": "TP40-062",
    "scope": SCOPE,
    "nearest_routes": ["TP40-044", "TP40-055", "TP40-060", "TP40-061", "NG2-005", "ATOM-012", "ATOM-014"],
    "question": (
        "Does persistent donor-hazard interference improve temporal order capacity beyond bounded donor novelty?"
    ),
    "law": "dm_i=(1-m_i)dH_i-mu*m_i*dJ_i; J_i=sum_outside_group v_j H_j; H_i=(r E_i)^p",
    "change": "Only donor interference clock changes from sum v_j(1-exp(-H_j)) to sum v_j H_j",
    "overlap": "p1 global-pool singleton case equals NG2-005 at fixed budget after mu rescaling; no novelty claim there",
    "readouts": ["hazard", "additive"],
    "state_contexts": 336,
    "policy_state_pairs": 80976,
    "parameter_grid": "Unchanged28rate/power pairs,6positive strengths,6harm thresholds and2fixedmass clocks",
    "population": "Identical241asymmetricrows and15observedpairsets, all development evidence",
    "full_features": "Both readouts, single strength or nonnegative seven-rate cone, same physical harm",
    "phase_features": (
        "Both signed temporal departures, single strength or six-positive-strength cone; aggregate ablation"
    ),
    "feature_matrices": 5488,
    "new_lp_cells": 82320,
    "reused_controls": "TP059/060/061 stored novelty-clock outputs, each separately identified and audited",
    "numerical_control": (
        "Same frozen positive quadrature and precision; any failed state blocks all feature preparation"
    ),
    "interpretation": (
        "Finite-grid representational diagnostic; not a new fitted surrogate or proof of physical forgetting"
    ),
    "new_response_fits": False,
    "raw_optimization": False,
    "scientific_promotion": False,
    "deadline": "17:59:30UTC28October2026,4GiB free space,4local workers maximum",
}


def private_backend() -> ModuleType:
    name = "_tp062_frozen_state_and_ordinal_runner"
    spec = importlib.util.spec_from_file_location(name, Path(frozen.__file__))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.ROOT, module.SCOPE, module.CONTRACT, module.law = ROOT, SCOPE, CONTRACT, competitive
    return module


backend = private_backend()


def sources() -> set[Path]:
    return {
        Path(__file__),
        Path(__file__).with_name("test_starcoder_donor_clock_20261028.py"),
        Path(frozen.__file__),
        Path(frozen.law.__file__),
        Path(frozen.readout.__file__),
        Path(frozen.adapter.__file__),
        Path(competitive.__file__),
        Path(prior.__file__),
        Path(eq.__file__),
        Path(prior.prior.__file__),
        ROOT / "proposal_v1.md",
    }


def inputs() -> set[Path]:
    return frozen.inputs() | {
        frozen.ROOT / "registration.json",
        frozen.ROOT / "audit_report_v1.json",
        frozen.ROOT.parent / "phase_only_ordering/registration.json",
        frozen.ROOT.parent / "phase_only_ordering/audit_report_v1.json",
        frozen.ROOT.parents[1]
        / "tpp40_acquisition_retention_20261015/competitive_clock_isolation/result_manifest_v1.json",
    }


def registered() -> str:
    registration = prior.prior.read(ROOT / "registration.json")
    assert registration["status"] == "registered" and registration["contract"] == CONTRACT
    for field, paths in (("source_hashes", sources()), ("input_hashes", inputs())):
        assert set(registration[field]) == {str(p.resolve()) for p in paths}
        for filename, expected in registration[field].items():
            assert prior.digest(Path(filename)) == expected
    identity = prior.digest(ROOT / "registration.json")
    approval = prior.prior.read(ROOT / "execution_approval.json")
    assert approval["scope"] == SCOPE and approval["registration_sha256"] == identity
    return identity


backend.registered = registered


def prepare() -> None:
    identity = registered()
    completion = prior.prior.read(ROOT / "states_complete.json")
    assert completion["identity"] == identity and completion["failures"] == 0 and completion["successes"] == 80976
    old_specs = prior.prior.read(prior.ROOT / "prepared/specifications.json")
    old_matrices, _ = prior.prepared_arrays()
    state_features = {}
    for context in backend.contexts():
        parts = {name: [] for name in ("hazard_benefit", "additive_benefit", "hazard_departure", "state_contrast")}
        for start in range(0, 241, frozen.BLOCK_SIZE):
            folder = ROOT / "states" / context["key"] / f"block{start:03d}"
            receipt = prior.prior.read(folder / "complete.json")
            assert receipt["identity"] == identity and receipt["spec"] == context and not receipt["failures"]
            assert prior.digest(folder / "states.npz") == receipt["states_sha256"]
            with np.load(folder / "states.npz", allow_pickle=False) as archive:
                for name in parts:
                    parts[name].append(-archive[name])
        key = (context["clock"], context["rate"], context["power"], context["mu"])
        state_features[key] = {name: np.concatenate(values) for name, values in parts.items()}
    matrices, specs, phase_groups = {}, {}, {}
    for key, spec in old_specs.items():
        if spec["family"] not in ("equal_group", "global_pool"):
            continue
        shape = spec["shape"]
        context = (spec["family"], shape["rate"], shape["power"], spec["mu"])
        for readout in ("hazard", "additive"):
            new_key = f"full_{readout}_{key}"
            matrices[new_key] = np.column_stack(
                (state_features[context][f"{readout}_benefit"], old_matrices[key][:, -2:])
            )
            specs[new_key] = spec | {"family": f"full_{readout}_{spec['family']}", "readout": readout, "role": "full"}
    for key, spec in old_specs.items():
        if spec["family"] != "native":
            continue
        suffix = key.rsplit("_s", 1)[1]
        for clock in ("equal_group", "global_pool"):
            for readout in ("hazard", "additive"):
                new_key = f"full_{readout}_{clock}_cone_s{suffix}"
                parts = [old_matrices[key][:, :2]]
                parts.extend(matrices[f"full_{readout}_{clock}_m{m}_s{suffix}"][:, :2] for m in range(1, 7))
                matrices[new_key] = np.column_stack([*parts, old_matrices[key][:, -2:]])
                specs[new_key] = {
                    "family": f"full_{readout}_{clock}_cone",
                    "shape": spec["shape"],
                    "mu": None,
                    "role": "full",
                }
    for context in backend.contexts():
        state_key = (context["clock"], context["rate"], context["power"], context["mu"])
        for readout, field in (("hazard", "hazard_departure"), ("additive", "state_contrast")):
            key = f"phase_{readout}_{context['key']}"
            matrix = state_features[state_key][field]
            matrices[key] = matrix
            specs[key] = context | {"family": f"phase_{readout}_{context['clock']}", "readout": readout, "role": "phase"}
            group_key = (readout, context["clock"], context["rate"], context["power"])
            phase_groups.setdefault(group_key, {})[context["mu"]] = matrix
    for index, (key, values) in enumerate(sorted(phase_groups.items())):
        readout, clock, rate, power = key
        new_key = f"phase_cone{index:03d}"
        assert sorted(values) == [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
        matrices[new_key] = np.column_stack([values[mu] for mu in sorted(values)])
        specs[new_key] = {
            "family": f"phase_{readout}_{clock}_cone",
            "readout": readout,
            "rate": rate,
            "power": power,
            "mu": None,
            "role": "phase",
        }
    assert len(matrices) == 5488
    folder = ROOT / "prepared"
    folder.mkdir(exist_ok=True)
    destination = folder / "features.npz"
    if destination.exists():
        with np.load(destination, allow_pickle=False) as archive:
            assert set(archive.files) == set(matrices)
            for key, matrix in matrices.items():
                np.testing.assert_array_equal(archive[key], matrix)
    else:
        np.savez_compressed(destination, **matrices)
    prior.save(folder / "specifications.json", specs)
    prior.save(
        folder / "complete.json",
        {
            "identity": identity,
            "feature_matrices": len(matrices),
            "files": {name: prior.digest(folder / name) for name in ("features.npz", "specifications.json")},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("states", "prepare", "solve"))
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.workers not in range(1, 5):
        raise ValueError("Use one to four local workers")
    if arguments.stage == "states":
        backend.integrate_states(arguments.workers)
    elif arguments.stage == "prepare":
        prepare()
    else:
        backend.solve(arguments.workers)
