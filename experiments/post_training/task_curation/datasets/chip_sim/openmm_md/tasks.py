# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Marin's OpenMM molecular-dynamics tasks, graded by re-running the published protocol.

Each task publishes a particle system (charge, Lennard-Jones sigma and epsilon, starting position),
an integrator protocol and one potential-energy observable: the energy of the published
configuration, its energy after energy minimization, or its energy after a fixed number of
velocity-Verlet steps. The reply is one number; the grader rebuilds the system with the OpenMM
build this environment pins, runs the protocol on the single-threaded Reference platform, and
scores the reply against its own result, so a guessed or hardcoded number cannot pass.

The task population is Marin's own registry. The pinned staged input is the exact OpenMM wheel the
grader environment installs; conversion reads its ``METADATA`` to confirm the distribution and
version the contracts were written against.
"""

import json
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import CommandSemantics
from taskcompendium.convert.script_grader import grade_script, script_package, shipped_files
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ResourceGroups,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, IntendedUse, OracleCommand, RawRow, Reply
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.environments import PHYSICS_SIMULATOR_ENVIRONMENT
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).resolve().parent
DATASET = "openmm-md-observables"
DISTRIBUTION = "openmm"
SIMULATOR_VERSION = "8.1.1"
SOURCE_ID = source_identifier(SourceOrigin.MARIN, DATASET, "train", None)
VERSION = "2026.12.28.1"
WHEEL = "OpenMM-8.1.1-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
WHEEL_URL = (
    "https://files.pythonhosted.org/packages/76/26/"
    "ad9aaccd9a7fead6469241963cf10f4d90ec681ebef639766ee645398c79/" + WHEEL
)
WHEEL_SHA256 = "0b47ec2cfd0a06af675e4630cca352944b70a69f5700faa5b98d2bf10373371d"
LICENSE_URL = "https://raw.githubusercontent.com/openmm/openmm/8.1.1/docs-source/licenses/Licenses.txt"
LICENSE_SHA256 = "3a06b4167d3c1397a7500dbed1d302fb800ec26313ff2a5eeccd6493393bb4dd"
LICENSE_LINES = (
    "1. API, Reference Platform, CPU Platform",
    "The OpenMM API, the Reference Platform, and the CPU platform may be used under",
    "the terms of the MIT License:",
)
PLATFORM = "Reference"
PARTICLE_MASS_AMU = 12.0
MINIMIZER_TOLERANCE = 10.0
MINIMIZER_ITERATIONS = 10000
TIMESTEP_PS = 0.001
NVE_STEPS = 500
TOLERANCES = {"potential_energy": 1e-3, "minimized_energy": 1e-2, "nve_energy": 1e-2}
"""Absolute tolerance on a reported energy in kilojoule per mole, per protocol."""
GRADER_TIMEOUT = 180.0
AGENT_CPUS = 2
AGENT_MEMORY_MB = 4096
GRADE_SCRIPT = grade_script(HERE / "grade.py", *shipped_files(HERE.parent, "submission.py"))
ORACLE_PROGRAM = (HERE / "oracle.py").read_bytes()
ANSWER_FILE = "answer.txt"

TETRAHEDRON = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 0.8660254, 0.0), (0.5, 0.2886751, 0.8164966))
CUBE = tuple((x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0))
CHAIN = tuple((index, 0.0, 0.0) for index in range(6))
RING = tuple(
    (dx, dy, 0.0)
    for dx, dy in ((1.0, 0.0), (0.5, 0.8660254), (-0.5, 0.8660254), (-1.0, 0.0), (-0.5, -0.8660254), (0.5, -0.8660254))
)
"""A hexagon whose side equals the lattice spacing, so neighbours sit at the published distance."""
PAIR = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
VELOCITIES = (
    (0.10, -0.05, 0.02),
    (-0.07, 0.09, -0.03),
    (0.04, 0.06, 0.08),
    (-0.09, -0.02, 0.05),
    (0.03, -0.08, -0.06),
    (-0.05, 0.04, 0.07),
    (0.08, 0.01, -0.04),
    (-0.02, -0.07, 0.09),
)


def license_receipt() -> LicenseReceipt:
    """The MIT terms of the OpenMM API, Reference platform and CPU platform the contracts use."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=WHEEL,
        revision=WHEEL_SHA256,
        resolved_at="2026-12-28T12:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=LICENSE_URL,
                kind="license_file",
                sha256=LICENSE_SHA256,
                license_ids=["mit"],
                quoted_lines=list(LICENSE_LINES),
            )
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def _particles(
    offsets: tuple[tuple[float, float, float], ...],
    *,
    spacing: float,
    scale: float,
    sigma: float,
    epsilon: float,
    charges: tuple[float, ...] | None = None,
) -> list[dict[str, Any]]:
    """One particle per offset, positioned on the scaled lattice in nanometres."""
    return [
        {
            "charge": 0.0 if charges is None else charges[index],
            "sigma": sigma,
            "epsilon": epsilon,
            "position": [round(scale * spacing * axis, 6) for axis in offset],
        }
        for index, offset in enumerate(offsets)
    ]


def contract(*, particles: list[dict[str, Any]], observable: str) -> dict[str, Any]:
    """One task's public simulation contract, with the protocol for its observable."""
    protocol: dict[str, Any] = {"kind": observable, "dt_ps": TIMESTEP_PS}
    if observable == "nve_energy":
        protocol["steps"] = NVE_STEPS
        protocol["velocities"] = [list(VELOCITIES[index % len(VELOCITIES)]) for index in range(len(particles))]
    return {
        "simulator": f"OpenMM {SIMULATOR_VERSION}",
        "platform": PLATFORM,
        "particle_mass_amu": PARTICLE_MASS_AMU,
        "particles": particles,
        "protocol": protocol,
        "quantity": {
            "potential_energy": "potential energy of the published configuration",
            "minimized_energy": "potential energy after energy minimization",
            "nve_energy": f"potential energy after {NVE_STEPS} velocity-Verlet steps",
        }[observable],
        "units": "kilojoule per mole",
        "minimizer_tolerance": MINIMIZER_TOLERANCE,
        "minimizer_iterations": MINIMIZER_ITERATIONS,
        "tolerance": TOLERANCES[observable],
    }


TASKS = (
    ("openmm-pair-potential", PAIR, 0.4, 1.0, 0.34, 0.6, None, "potential_energy"),
    ("openmm-tetrahedron-potential", TETRAHEDRON, 0.4, 1.0, 0.34, 0.6, None, "potential_energy"),
    ("openmm-tetrahedron-compressed-potential", TETRAHEDRON, 0.4, 0.9, 0.34, 0.6, None, "potential_energy"),
    ("openmm-tetrahedron-minimized", TETRAHEDRON, 0.4, 1.0, 0.34, 0.6, None, "minimized_energy"),
    (
        "openmm-tetrahedron-charged-minimized",
        TETRAHEDRON,
        0.4,
        1.0,
        0.34,
        0.6,
        (0.3, -0.3, 0.3, -0.3),
        "minimized_energy",
    ),
    ("openmm-cube-potential", CUBE, 0.4, 1.0, 0.34, 0.6, None, "potential_energy"),
    ("openmm-cube-minimized", CUBE, 0.4, 1.0, 0.34, 0.6, None, "minimized_energy"),
    ("openmm-cube-nve", CUBE, 0.4, 1.0, 0.34, 0.6, None, "nve_energy"),
    (
        "openmm-cube-charged-potential",
        CUBE,
        0.4,
        1.0,
        0.34,
        0.6,
        (0.3, -0.3, 0.3, -0.3, -0.3, 0.3, -0.3, 0.3),
        "potential_energy",
    ),
    ("openmm-chain-potential", CHAIN, 0.4, 1.0, 0.34, 0.6, None, "potential_energy"),
    ("openmm-chain-stretched-potential", CHAIN, 0.4, 1.1, 0.34, 0.6, None, "potential_energy"),
    ("openmm-chain-minimized", CHAIN, 0.4, 1.0, 0.34, 0.6, None, "minimized_energy"),
    ("openmm-chain-nve", CHAIN, 0.4, 1.0, 0.34, 0.6, None, "nve_energy"),
    ("openmm-ring-minimized", RING, 0.4, 1.0, 0.34, 0.6, None, "minimized_energy"),
    ("openmm-ring-nve", RING, 0.4, 1.0, 0.34, 0.6, None, "nve_energy"),
    ("openmm-ring-charged-minimized", RING, 0.4, 1.0, 0.34, 0.6, (0.3, -0.3, 0.3, -0.3, 0.3, -0.3), "minimized_energy"),
    ("openmm-tetrahedron-soft-minimized", TETRAHEDRON, 0.4, 1.05, 0.4, 0.9, None, "minimized_energy"),
    ("openmm-cube-soft-nve", CUBE, 0.4, 1.0, 0.4, 0.9, None, "nve_energy"),
)
"""Task identifier, lattice, spacing (nanometres), scale, sigma (nanometres), epsilon, charges, observable."""


def registry() -> tuple[tuple[str, dict[str, Any]], ...]:
    """Every task in the population, in a fixed order with a stable identifier."""
    return tuple(
        (
            task_id,
            contract(
                particles=_particles(
                    offsets, spacing=spacing, scale=scale, sigma=sigma, epsilon=epsilon, charges=charges
                ),
                observable=observable,
            ),
        )
        for task_id, offsets, spacing, scale, sigma, epsilon, charges, observable in TASKS
    )


def prompt(contract_data: dict[str, Any]) -> str:
    """The public task text: the whole contract, and the reply format the grader reads."""
    particles = "\n".join(
        f"{index}: charge {particle['charge']:.4f} e, sigma {particle['sigma']:.4f} nm, "
        f"epsilon {particle['epsilon']:.4f} kJ/mol, position "
        f"({particle['position'][0]:.6f}, {particle['position'][1]:.6f}, {particle['position'][2]:.6f}) nm"
        for index, particle in enumerate(contract_data["particles"])
    )
    protocol = contract_data["protocol"]
    if protocol["kind"] == "minimized_energy":
        step = (
            f"3. Minimize with `openmm.LocalEnergyMinimizer.minimize(context, {MINIMIZER_TOLERANCE}, "
            f"{MINIMIZER_ITERATIONS})`.\n"
        )
    elif protocol["kind"] == "nve_energy":
        velocities = ", ".join(
            f"({velocity[0]:.4f}, {velocity[1]:.4f}, {velocity[2]:.4f})" for velocity in protocol["velocities"]
        )
        step = (
            f"3. Set the initial velocities in nanometres per picosecond, in particle order: {velocities}.\n"
            f"4. Call `integrator.step({protocol['steps']})` with a `{protocol['dt_ps']:g}` ps velocity-Verlet "
            "timestep.\n"
        )
    else:
        step = "3. Run no integrator steps and no minimization.\n"
    return (
        f"Simulate the OpenMM system below with {contract_data['simulator']} and report its "
        f"{contract_data['quantity']}.\n\n"
        f"System: {len(contract_data['particles'])} particles, each of mass "
        f"{contract_data['particle_mass_amu']:g} amu, interacting through a single `openmm.NonbondedForce` with "
        "`setNonbondedMethod(openmm.NonbondedForce.NoCutoff)` and no other forces, bonds or constraints.\n\n"
        f"```\n{particles}\n```\n\n"
        "Protocol:\n\n"
        "1. Add every particle to an `openmm.System`, then a `NonbondedForce` carrying its charge, sigma and "
        "epsilon exactly as published.\n"
        f"2. Create a `Context` on the `{contract_data['platform']}` platform with a "
        f"`VerletIntegrator({protocol['dt_ps']:g})`, and set the positions in nanometres.\n"
        f"{step}"
        "5. Read the potential energy with `context.getState(getEnergy=True).getPotentialEnergy()`.\n\n"
        f"Report the potential energy in {contract_data['units']} to at least eight significant digits; a value "
        f"within {contract_data['tolerance']:g} of the recomputed observable is accepted. Reply with one fenced "
        'json block containing only {"value": <number>}.'
    )


def read_registry(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Confirm the staged wheel is the pinned OpenMM build, then yield the task registry."""
    with path.open("rb") as stream, zipfile.ZipFile(stream) as wheel:
        name = next(member for member in wheel.namelist() if member.endswith(".dist-info/METADATA"))
        header = wheel.read(name).decode("utf-8").split("\n\n", 1)[0].splitlines()
    fields = dict(line.split(": ", 1) for line in header if ": " in line)
    if (fields.get("Name", "").lower(), fields.get("Version")) != (DISTRIBUTION, SIMULATOR_VERSION):
        raise ValueError(f"Staged wheel is {fields.get('Name')} {fields.get('Version')}, not {DISTRIBUTION}")
    for task_id, contract_data in registry():
        yield {"id": task_id, "contract": contract_data}


def convert(row: RawRow, context: ConversionContext) -> TaskSpec:
    contract_data = row.data["contract"]
    package = script_package(
        GRADE_SCRIPT,
        {"contract": contract_data},
        environment=required_grader_environment(context),
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        packages_lock=required_grader_environment(context).packages_lock,
        cpus=AGENT_CPUS,
        memory_mb=AGENT_MEMORY_MB,
    )
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=prompt(contract_data)),)),
        environment_requirements=environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=package.grader,
        resources=ResourceGroups(
            oracle=(
                inline_resource("oracle.py", ORACLE_PROGRAM),
                inline_resource("oracle.json", json.dumps({"contract": contract_data}, sort_keys=True).encode()),
            ),
            verifier=package.resources,
        ),
        tags=("rlvr", "single-turn", "simulation", "molecular-dynamics", "openmm"),
        labels={
            "simulator": DISTRIBUTION,
            "simulator_version": SIMULATOR_VERSION,
            "protocol": contract_data["protocol"]["kind"],
        },
    )


ORACLE_COMMAND = f"python3 /oracle.py /oracle.json {ANSWER_FILE}"


def golden(_task: TaskSpec) -> OracleCommand:
    """Run the reference simulation in the task's environment; its answer file is the submission."""
    return OracleCommand(ORACLE_COMMAND, answer_file=ANSWER_FILE)


def negative(_task: TaskSpec) -> Reply:
    """A well-formed reply that states a number no simulation in this population produces."""
    return Reply(TextMessage(role="assistant", content='```json\n{"value": 0.0}\n```'))


CONTROLS = Controls(golden=golden, negative=negative, memory_mb=AGENT_MEMORY_MB)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.MARIN,
                upstream_dataset=DATASET,
                upstream_name="Marin OpenMM molecular-dynamics observables",
                subset="train",
                build_path="Marin physics-simulator task generator",
                family="scientific-simulator",
                tags=("rlvr", "single-turn", "simulation", "molecular-dynamics", "openmm", "license:mit"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "Marin's own molecular-dynamics tasks: each row publishes a Lennard-Jones particle system and "
                    "an integrator protocol and asks for one potential energy, which the grader recomputes with "
                    "the pinned OpenMM build on the Reference platform instead of trusting a stored value. The "
                    "staged input is that build's wheel."
                ),
            ),
            config=CurationRecipe(
                name="openmm-md-observables-train",
                source=UrlSource(WHEEL_URL, WHEEL_SHA256, WHEEL, SourceFormat.GENERATED, read=read_registry),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                controls=CONTROLS,
                grader=PHYSICS_SIMULATOR_ENVIRONMENT,
            ),
        )
    ]
