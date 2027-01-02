#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Solve one PySCF task the way a solver would and write its reply.

The golden control runs this in the task's own environment: it builds the published molecule,
runs the published Hartree-Fock calculation, and writes the observable to the answer path. It
shares no code with the grader, so agreement between the two shows the published contract
reproduces the observable rather than one implementation agreeing with itself.
"""

import json
import sys
from pathlib import Path

import numpy as np
from pyscf import gto, scf

HARTREE_TO_EV = 27.211386245988


def solve(contract: dict) -> float:
    molecule = gto.M(
        atom=[(symbol, tuple(position)) for symbol, *position in contract["atoms"]],
        basis=contract["basis"],
        unit="Angstrom",
        charge=contract["charge"],
        spin=contract["spin"],
        verbose=0,
    )
    solution = scf.RHF(molecule)
    solution.conv_tol = 1e-10
    solution.kernel()
    if not solution.converged:
        raise SystemExit("RHF did not converge")
    kind = contract["observable"]
    if kind == "rhf_energy":
        return float(solution.e_tot)
    if kind == "dipole_moment":
        moment = np.asarray(solution.dip_moment(molecule, unit="Debye"), dtype=float)
        return float(np.sqrt(np.dot(moment, moment)))
    if kind == "homo_lumo_gap":
        energies, occupations = solution.mo_energy, solution.mo_occ
        homo = max(energy for energy, occupation in zip(energies, occupations, strict=True) if occupation > 0)
        lumo = min(energy for energy, occupation in zip(energies, occupations, strict=True) if occupation == 0)
        return float((lumo - homo) * HARTREE_TO_EV)
    raise SystemExit(f"Unknown observable {kind!r}")


def main(argv: list[str]) -> int:
    contract = json.loads(Path(argv[1]).read_text())["contract"]
    value = solve(contract)
    Path(argv[2]).write_text(json.dumps({"value": value}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
