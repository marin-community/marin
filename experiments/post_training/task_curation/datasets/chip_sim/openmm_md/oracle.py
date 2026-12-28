#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Solve one OpenMM task the way a solver would and write its reply.

The golden control runs this in the task's own environment: it builds the published system, runs
the published protocol on the Reference platform, and writes the observable to the answer path. It
shares no code with the grader, so agreement between the two shows the published contract
reproduces the observable rather than one implementation agreeing with itself.
"""

import json
import sys
from pathlib import Path

from openmm import LocalEnergyMinimizer, NonbondedForce, Platform, System, Vec3, VerletIntegrator, Context
from openmm import unit

PARTICLE_MASS_AMU = 12.0
MINIMIZER_TOLERANCE = 10.0
MINIMIZER_ITERATIONS = 10000


def solve(contract: dict) -> float:
    system = System()
    force = NonbondedForce()
    force.setNonbondedMethod(NonbondedForce.NoCutoff)
    for particle in contract["particles"]:
        system.addParticle(PARTICLE_MASS_AMU)
        force.addParticle(particle["charge"], particle["sigma"], particle["epsilon"])
    system.addForce(force)
    protocol = contract["protocol"]
    integrator = VerletIntegrator(protocol["dt_ps"])
    context = Context(system, integrator, Platform.getPlatformByName("Reference"))
    context.setPositions(unit.Quantity([Vec3(*particle["position"]) for particle in contract["particles"]], unit.nanometer))
    if "velocities" in protocol:
        context.setVelocities(
            unit.Quantity([Vec3(*velocity) for velocity in protocol["velocities"]], unit.nanometer / unit.picosecond)
        )
    if protocol["kind"] == "minimized_energy":
        LocalEnergyMinimizer.minimize(context, MINIMIZER_TOLERANCE, MINIMIZER_ITERATIONS)
    elif protocol["kind"] == "nve_energy":
        integrator.step(protocol["steps"])
    elif protocol["kind"] != "potential_energy":
        raise SystemExit(f"Unknown protocol {protocol['kind']!r}")
    energy = context.getState(getEnergy=True).getPotentialEnergy()
    return float(energy.value_in_unit(unit.kilojoule_per_mole))


def main(argv: list[str]) -> int:
    contract = json.loads(Path(argv[1]).read_text())["contract"]
    Path(argv[2]).write_text(json.dumps({"value": solve(contract)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
