#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recompute an OpenMM observable for one task and score the submitted number.

``/tests/config.json`` holds the task's public contract: the particles (charge, Lennard-Jones
sigma and epsilon, starting position), the integrator protocol and the observable. The grader
builds that system with OpenMM on the Reference platform (single-threaded, portable arithmetic),
runs the published protocol, and awards one when the reply's number is within the contract's
tolerance. The expected value is never stored, so only a number a real simulation produces can
pass.
"""

import contextlib
import json
import sys
from pathlib import Path

import openmm
from openmm import unit

sys.path.insert(0, "/tests")

from submission import observable_reward, submitted_value

CONFIG = Path("/tests/config.json")
ANSWER = Path("/app/answer.txt")
PLATFORM = "Reference"
PARTICLE_MASS_AMU = 12.0
"""Every particle has the same mass, published in the contract; it matters only to the dynamics."""
MINIMIZER_TOLERANCE = 10.0
"""Kilojoule per mole per nanometre, OpenMM's own minimizer tolerance."""
MINIMIZER_ITERATIONS = 10000


def build_system(contract: dict) -> openmm.System:
    """The contract's system: one Lennard-Jones particle per entry, with no cutoff."""
    system = openmm.System()
    force = openmm.NonbondedForce()
    force.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    for particle in contract["particles"]:
        system.addParticle(PARTICLE_MASS_AMU)
        force.addParticle(float(particle["charge"]), float(particle["sigma"]), float(particle["epsilon"]))
    system.addForce(force)
    return system


def observable(contract: dict) -> float:
    """The contract's potential energy in kilojoule per mole, after its protocol has run."""
    protocol = contract["protocol"]
    integrator = openmm.VerletIntegrator(float(protocol["dt_ps"]))
    platform = openmm.Platform.getPlatformByName(PLATFORM)
    context = openmm.Context(build_system(contract), integrator, platform)
    context.setPositions(
        unit.Quantity([openmm.Vec3(*particle["position"]) for particle in contract["particles"]], unit.nanometer)
    )
    if "velocities" in protocol:
        context.setVelocities(
            unit.Quantity(
                [openmm.Vec3(*velocity) for velocity in protocol["velocities"]], unit.nanometer / unit.picosecond
            )
        )
    kind = protocol["kind"]
    if kind == "minimized_energy":
        openmm.LocalEnergyMinimizer.minimize(context, MINIMIZER_TOLERANCE, MINIMIZER_ITERATIONS)
    elif kind == "nve_energy":
        integrator.step(int(protocol["steps"]))
    elif kind != "potential_energy":
        raise ValueError(f"Unknown protocol {kind!r}")
    state = context.getState(getEnergy=True)
    return float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))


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
