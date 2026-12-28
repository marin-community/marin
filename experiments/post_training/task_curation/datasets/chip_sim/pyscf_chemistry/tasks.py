# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Marin's PySCF electronic-structure tasks, graded by re-running the published calculation.

Each task publishes a molecule, its geometry in Angstrom, the basis set, the restricted
Hartree-Fock protocol and one observable: the ground-state total energy, the dipole-moment
magnitude or the HOMO-LUMO gap. The reply is one number; the grader runs the same calculation with
the PySCF build this environment pins and scores the reply against its own result, so a guessed or
memorized table value cannot pass. The geometries are deliberately stretched off their equilibrium
values so that no published reference number answers a task.

The task population is Marin's own registry. The pinned staged input is the exact PySCF wheel the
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
DATASET = "pyscf-chemistry-observables"
DISTRIBUTION = "pyscf"
SIMULATOR_VERSION = "2.6.2"
SOURCE_ID = source_identifier(SourceOrigin.MARIN, DATASET, "train", None)
VERSION = "2026.12.28.1"
WHEEL = "pyscf-2.6.2-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
WHEEL_URL = (
    "https://files.pythonhosted.org/packages/02/c7/"
    "829dad1a17b2879bed353fb7eb45350cb8ae55fa3a9637bc4025ac9c3bb1/" + WHEEL
)
WHEEL_SHA256 = "bb86aec02b3dc78d263176f2e8498a2e1d4f73191c2d90e7954e0c3cf748576c"
LICENSE_URL = "https://raw.githubusercontent.com/pyscf/pyscf/v2.6.2/LICENSE"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
LICENSE_LINES = ("Apache License", "Version 2.0, January 2004")
HARTREE_TO_EV = 27.211386245988
"""CODATA Hartree energy in electronvolts, published in every gap task."""
CONVERGED_TOLERANCE = 1e-10
TOLERANCE = 1e-4
"""Absolute tolerance per observable: Hartree, Debye or electronvolt depending on the task."""
GRADER_TIMEOUT = 300.0
AGENT_CPUS = 2
AGENT_MEMORY_MB = 8192
GRADE_SCRIPT = grade_script(HERE / "grade.py", *shipped_files(HERE.parent, "submission.py"))
ORACLE_PROGRAM = (HERE / "oracle.py").read_bytes()
ANSWER_FILE = "answer.txt"

MOLECULES: dict[str, tuple[tuple[str, tuple[float, float, float]], ...]] = {
    "water": (("O", (0.0, 0.0, 0.117)), ("H", (0.0, 0.757, -0.468)), ("H", (0.0, -0.757, -0.468))),
    "hydrogen-fluoride": (("H", (0.0, 0.0, 0.0)), ("F", (0.0, 0.0, 0.917))),
    "ammonia": (
        ("N", (0.0, 0.0, 0.117)),
        ("H", (0.0, 0.939, -0.273)),
        ("H", (0.814, -0.469, -0.273)),
        ("H", (-0.814, -0.469, -0.273)),
    ),
    "methane": (
        ("C", (0.0, 0.0, 0.0)),
        ("H", (0.629, 0.629, 0.629)),
        ("H", (-0.629, -0.629, 0.629)),
        ("H", (-0.629, 0.629, -0.629)),
        ("H", (0.629, -0.629, -0.629)),
    ),
    "carbon-monoxide": (("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.128))),
    "dinitrogen": (("N", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, 1.098))),
    "methanal": (
        ("C", (0.0, 0.0, 0.0)),
        ("O", (0.0, 0.0, 1.205)),
        ("H", (0.0, 0.943, -0.588)),
        ("H", (0.0, -0.943, -0.588)),
    ),
    "acetylene": (
        ("C", (0.0, 0.0, 0.6)),
        ("C", (0.0, 0.0, -0.6)),
        ("H", (0.0, 0.0, 1.66)),
        ("H", (0.0, 0.0, -1.66)),
    ),
}
"""Closed-shell neutral molecules in Angstrom at their experimental geometries."""

OBSERVABLES = {
    "rhf_energy": ("restricted Hartree-Fock total energy", "hartree"),
    "dipole_moment": ("dipole-moment magnitude", "debye"),
    "homo_lumo_gap": ("HOMO-LUMO gap", "electronvolt"),
}


def license_receipt() -> LicenseReceipt:
    """The Apache-2.0 terms of the pinned PySCF build the contracts are written against."""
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
                license_ids=["apache-2.0"],
                quoted_lines=list(LICENSE_LINES),
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _stretched(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...], factor: float
) -> tuple[tuple[str, list[float]], ...]:
    """Scale every interatomic distance from the first atom, rounding to the published precision."""
    origin = atoms[0][1]
    return tuple(
        (symbol, [round(origin[axis] + factor * (position[axis] - origin[axis]), 6) for axis in range(3)])
        for symbol, position in atoms
    )


def contract(
    *, molecule: str, factor: float, basis: str, observable: str, charge: int = 0, spin: int = 0
) -> dict[str, Any]:
    """One task's public calculation contract."""
    if factor == 1.0:
        raise ValueError("Every task stretches the molecule off equilibrium so no published table answers it")
    quantity, units = OBSERVABLES[observable]
    return {
        "simulator": f"PySCF {SIMULATOR_VERSION}",
        "formula": molecule,
        "atoms": [[symbol, *position] for symbol, position in _stretched(MOLECULES[molecule], factor)],
        "basis": basis,
        "charge": charge,
        "spin": spin,
        "method": "RHF",
        "observable": observable,
        "quantity": quantity,
        "units": units,
        "hartree_to_ev": HARTREE_TO_EV,
        "tolerance": TOLERANCE,
    }


TASKS = (
    ("pyscf-water-sto3g-energy", "water", 1.013, "STO-3G", "rhf_energy"),
    ("pyscf-water-stretched-dipole", "water", 1.06, "STO-3G", "dipole_moment"),
    ("pyscf-water-631g-star-energy", "water", 1.027, "6-31G*", "rhf_energy"),
    ("pyscf-water-631g-gap", "water", 1.04, "6-31G", "homo_lumo_gap"),
    ("pyscf-hydrogen-fluoride-energy", "hydrogen-fluoride", 1.021, "STO-3G", "rhf_energy"),
    ("pyscf-hydrogen-fluoride-stretched-dipole", "hydrogen-fluoride", 1.08, "STO-3G", "dipole_moment"),
    ("pyscf-hydrogen-fluoride-631g-star-energy", "hydrogen-fluoride", 1.033, "6-31G*", "rhf_energy"),
    ("pyscf-ammonia-energy", "ammonia", 1.017, "STO-3G", "rhf_energy"),
    ("pyscf-ammonia-631g-gap", "ammonia", 1.028, "6-31G", "homo_lumo_gap"),
    ("pyscf-ammonia-stretched-energy", "ammonia", 1.05, "STO-3G", "rhf_energy"),
    ("pyscf-methane-energy", "methane", 1.019, "STO-3G", "rhf_energy"),
    ("pyscf-methane-631g-star-energy", "methane", 1.041, "6-31G*", "rhf_energy"),
    ("pyscf-methane-stretched-gap", "methane", 1.12, "STO-3G", "homo_lumo_gap"),
    ("pyscf-carbon-monoxide-energy", "carbon-monoxide", 1.024, "STO-3G", "rhf_energy"),
    ("pyscf-carbon-monoxide-631g-gap", "carbon-monoxide", 1.029, "6-31G", "homo_lumo_gap"),
    ("pyscf-carbon-monoxide-dipole", "carbon-monoxide", 1.02, "STO-3G", "dipole_moment"),
    ("pyscf-dinitrogen-energy", "dinitrogen", 1.018, "STO-3G", "rhf_energy"),
    ("pyscf-dinitrogen-631g-star-energy", "dinitrogen", 1.036, "6-31G*", "rhf_energy"),
    ("pyscf-methanal-energy", "methanal", 1.022, "STO-3G", "rhf_energy"),
    ("pyscf-methanal-stretched-gap", "methanal", 1.06, "STO-3G", "homo_lumo_gap"),
    ("pyscf-methanal-631g-dipole", "methanal", 1.031, "6-31G", "dipole_moment"),
    ("pyscf-acetylene-energy", "acetylene", 1.015, "STO-3G", "rhf_energy"),
    ("pyscf-acetylene-631g-gap", "acetylene", 1.026, "6-31G", "homo_lumo_gap"),
    ("pyscf-acetylene-stretched-energy", "acetylene", 1.04, "STO-3G", "rhf_energy"),
)
"""Task identifier, molecule, distance scale, basis set and observable."""


def registry() -> tuple[tuple[str, dict[str, Any]], ...]:
    """Every task in the population, in a fixed order with a stable identifier."""
    return tuple(
        (task_id, contract(molecule=molecule, factor=factor, basis=basis, observable=observable))
        for task_id, molecule, factor, basis, observable in TASKS
    )


def prompt(contract_data: dict[str, Any]) -> str:
    """The public task text: the whole contract, and the reply format the grader reads."""
    geometry = "\n".join(
        f"{symbol} {position[0]:.6f} {position[1]:.6f} {position[2]:.6f}"
        for symbol, *position in contract_data["atoms"]
    )
    if contract_data["observable"] == "dipole_moment":
        measurement = (
            "`mf.dip_moment(mol, unit=\"Debye\")`, whose magnitude in Debye is the observable; the answer is"
            " independent of molecular orientation"
        )
    elif contract_data["observable"] == "homo_lumo_gap":
        measurement = (
            "the gap in electronvolts between the highest occupied and lowest unoccupied molecular orbital, "
            f"taken as `(min(mf.mo_energy[unoccupied]) - max(mf.mo_energy[occupied])) * {HARTREE_TO_EV}`"
        )
    else:
        measurement = "`mf.e_tot` in Hartree"
    return (
        f"Compute with {contract_data['simulator']} the {contract_data['method']} solution of the neutral "
        f"molecule below in the {contract_data['basis']} basis and report its "
        f"{contract_data['quantity']}.\n\n"
        f"Geometry in Angstrom, one atom per line as `element x y z` ({contract_data['formula']}):\n\n"
        f"```\n{geometry}\n```\n\n"
        "Protocol:\n\n"
        "1. Build the molecule with `pyscf.gto.M(atom=<the geometry above>, basis="
        f'"{contract_data["basis"]}", unit="Angstrom", charge={contract_data["charge"]}, '
        f"spin={contract_data['spin']}).\n"
        "2. Run `pyscf.scf.RHF`, set `conv_tol = 1e-10`, and call `kernel()` until the calculation reports "
        "convergence.\n"
        f"3. The observable is {measurement}.\n\n"
        f"Report the {contract_data['quantity']} in {contract_data['units']} to at least eight significant "
        f"digits; a value within {contract_data['tolerance']:g} of the recomputed observable is accepted. "
        'Reply with one fenced json block containing only {"value": <number>}.'
    )


def read_registry(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Confirm the staged wheel is the pinned PySCF build, then yield the task registry."""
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
        tags=("rlvr", "single-turn", "simulation", "chemistry", "pyscf"),
        labels={
            "simulator": DISTRIBUTION,
            "simulator_version": SIMULATOR_VERSION,
            "observable": contract_data["observable"],
        },
    )


ORACLE_COMMAND = f"python3 /oracle.py /oracle.json {ANSWER_FILE}"


def golden(_task: TaskSpec) -> OracleCommand:
    """Run the reference calculation in the task's environment; its answer file is the submission."""
    return OracleCommand(ORACLE_COMMAND, answer_file=ANSWER_FILE)


def negative(_task: TaskSpec) -> Reply:
    """A well-formed reply that states a number no calculation in this population produces."""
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
                upstream_name="Marin PySCF chemistry observables",
                subset="train",
                build_path="Marin physics-simulator task generator",
                family="scientific-simulator",
                tags=("rlvr", "single-turn", "simulation", "chemistry", "pyscf", "license:apache-2.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "Marin's own electronic-structure tasks: each row publishes a molecule, basis set and RHF "
                    "protocol and asks for one observable, which the grader recomputes with the pinned PySCF "
                    "build instead of trusting a stored value. Geometries are stretched off equilibrium so no "
                    "published table answers a row. The staged input is that build's wheel."
                ),
            ),
            config=CurationRecipe(
                name="pyscf-chemistry-observables-train",
                source=UrlSource(WHEEL_URL, WHEEL_SHA256, WHEEL, SourceFormat.GENERATED, read=read_registry),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                controls=CONTROLS,
                grader=PHYSICS_SIMULATOR_ENVIRONMENT,
            ),
        )
    ]
