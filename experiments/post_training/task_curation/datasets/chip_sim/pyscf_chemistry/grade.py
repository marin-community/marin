#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recompute a PySCF observable for one task and score the submitted number.

``/tests/config.json`` holds the molecule, its geometry in Angstrom, the basis set and the
observable: the RHF ground-state energy, the dipole-moment magnitude, or the HOMO-LUMO gap. The
grader runs the restricted Hartree-Fock calculation with the PySCF build this environment pins and
awards one when the reply's number is within the contract's tolerance. The expected value is never
stored, so only a number that a real calculation produces can pass.
"""

import contextlib
import json
import sys
from pathlib import Path

from pyscf import gto, scf

sys.path.insert(0, "/tests")

from submission import observable_reward, submitted_value

CONFIG = Path("/tests/config.json")
ANSWER = Path("/app/answer.txt")
HARTREE_TO_EV = 27.211386245988
"""CODATA Hartree energy in electronvolts, the conversion this contract publishes."""
CONVERGED_TOLERANCE = 1e-10


def mean_field(contract: dict):
    """The converged restricted Hartree-Fock solution for the contract's molecule."""
    molecule = gto.M(
        atom=[(symbol, tuple(coordinates)) for symbol, *coordinates in contract["atoms"]],
        basis=str(contract["basis"]),
        unit="Angstrom",
        charge=int(contract["charge"]),
        spin=int(contract["spin"]),
        verbose=0,
    )
    solution = scf.RHF(molecule)
    solution.conv_tol = CONVERGED_TOLERANCE
    solution.kernel()
    if not solution.converged:
        raise RuntimeError("The restricted Hartree-Fock calculation did not converge")
    return molecule, solution


def observable(contract: dict) -> float:
    """The contract's electronic-structure observable, recomputed from the pinned calculation."""
    molecule, solution = mean_field(contract)
    kind = contract["observable"]
    if kind == "rhf_energy":
        return float(solution.e_tot)
    if kind == "dipole_moment":
        moment = solution.dip_moment(molecule, unit="Debye")
        return float(sum(component * component for component in moment) ** 0.5)
    if kind == "homo_lumo_gap":
        occupied = solution.mo_occ > 0
        highest = max(solution.mo_energy[occupied])
        lowest = min(solution.mo_energy[~occupied])
        return float((lowest - highest) * HARTREE_TO_EV)
    raise ValueError(f"Unknown observable {kind!r}")


def main() -> int:
    out = sys.stdout
    contract = json.loads(CONFIG.read_text())["contract"]
    reply = ANSWER.read_text(errors="replace") if ANSWER.is_file() else ""
    with contextlib.redirect_stdout(sys.stderr):
        expected = observable(contract)
        submitted = submitted_value(reply)
    print(observable_reward(submitted, expected, float(contract["tolerance"])), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
