# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Qiskit Textbook exercises graded by simulating the submitted circuit on Qiskit Aer.

The pinned ``qiskit-community/qiskit-textbook`` checkout supplies the exercise text: each row is one
marked exercise cell from a chapter notebook, quoted verbatim. A row's target is derived from the
exercise's own mathematical statement — a classical truth table, a statevector, or a unitary — and
the grader rebuilds the submitted circuit program on Qiskit Aer and compares the two. Reference
programs ship beside the catalog and are what the recipe's golden control submits.
"""

import json
import math
import tarfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script, script_package, shipped_files
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.models import StatedFormat, TaskSpec, TextMessage
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow, Reply
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.chip_sim.quantum_circuit import PROGRAM_CONTRACT
from experiments.post_training.task_curation.datasets.environments import QUANTUM_SIMULATOR_ENVIRONMENT
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

HERE = Path(__file__).parent
DATASET = "qiskit-textbook"
REPO = "qiskit-community/qiskit-textbook"
REVISION = "0ae905083ec3872d7ddc6bb4001d5468f476d93f"
ARCHIVE_URL = f"https://codeload.github.com/{REPO}/tar.gz/{REVISION}"
ARCHIVE_FILENAME = f"qiskit-textbook-{REVISION}.tar.gz"
ARCHIVE_SHA256 = "4c00b6de65f0dac73c6bd555bee3e595125a98eabe8cc2855f5ab93f4931ee57"
"""The codeload archive digest, recorded by the in-region validation run."""
LICENSE_URL = f"https://raw.githubusercontent.com/{REPO}/{REVISION}/LICENSE.txt"
LICENSE_SHA256 = "902d75776b0e95451cfffcea5eb12653b9de1f72ba91476bafdd393ac007e478"
SOURCE_ID = source_identifier(SourceOrigin.QISKIT_COMMUNITY, DATASET, "exercises", None)
VERSION = "2026.12.28.1"
GRADER_TIMEOUT = 120.0
TAGS = ("rlvr", "single-turn", "quantum", "license:apache-2.0")
GRADE_FILES = grade_script(HERE / "grade.py", *shipped_files(HERE.parent, "quantum_circuit.py"))


class TargetKind(StrEnum):
    """What a submitted circuit program is checked against."""

    GATE = "gate"
    STATE = "state"
    UNITARY = "unitary"


@dataclass(frozen=True)
class Exercise:
    """One textbook exercise, its catalogued target and the reference program that meets it."""

    task_id: str
    notebook: str
    cell: int
    anchor: str
    statement: str
    target: Mapping[str, object]
    reference: str

    @property
    def n_qubits(self) -> int:
        return int(self.target["n_qubits"])


def _pairs(values: np.ndarray) -> list[list[float]]:
    flat = np.asarray(values, dtype=complex).reshape(-1)
    return [[float(value.real), float(value.imag)] for value in flat]


def _truth_table(outputs: Sequence[str]) -> dict[str, object]:
    """A two-input, one-output truth table keyed by the input bits in wire order."""
    return {
        "kind": TargetKind.GATE.value,
        "n_qubits": 3,
        "inputs": 2,
        "outputs": 1,
        "table": {bits: output for bits, output in zip(("00", "01", "10", "11"), outputs, strict=True)},
    }


def _state(vector: Sequence[complex], n_qubits: int) -> dict[str, object]:
    return {"kind": TargetKind.STATE.value, "n_qubits": n_qubits, "vector": _pairs(np.asarray(vector))}


def _unitary(matrix: np.ndarray, n_qubits: int) -> dict[str, object]:
    return {"kind": TargetKind.UNITARY.value, "n_qubits": n_qubits, "matrix": _pairs(matrix)}


X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
SQRT_HALF = 1.0 / math.sqrt(2.0)

GATE_WIRES = (
    "The two input bits arrive on wires 0 and 1 and must be left unchanged; write the single output "
    "bit to wire 2."
)

EXERCISES: tuple[Exercise, ...] = (
    Exercise(
        task_id="qiskit-textbook-xor-gate",
        notebook="content/ch-ex/ex1.ipynb",
        cell=7,
        anchor="Takes two binary strings as input and gives one as output.",
        statement=(
            "Build the XOR gate the exercise describes with the NOT, CNOT and Toffoli gates. "
            f"{GATE_WIRES} The output is '1' exactly when the inputs differ."
        ),
        target=_truth_table(("0", "1", "1", "0")),
        reference='def build():\n    return [["cx", 0, 2], ["cx", 1, 2]]\n',
    ),
    Exercise(
        task_id="qiskit-textbook-and-gate",
        notebook="content/ch-ex/ex1.ipynb",
        cell=10,
        anchor="The output is `'1'` only when both the inputs are `'1'`.",
        statement=(
            "Build the AND gate the exercise describes with the NOT, CNOT and Toffoli gates. "
            f"{GATE_WIRES} The output is '1' exactly when both inputs are '1'."
        ),
        target=_truth_table(("0", "0", "0", "1")),
        reference='def build():\n    return [["ccx", 0, 1, 2]]\n',
    ),
    Exercise(
        task_id="qiskit-textbook-nand-gate",
        notebook="content/ch-ex/ex1.ipynb",
        cell=13,
        anchor="The output is `'0'` only when both the inputs are `'1'`.",
        statement=(
            "Build the NAND gate the exercise describes with the NOT, CNOT and Toffoli gates. "
            f"{GATE_WIRES} The output is '0' exactly when both inputs are '1'."
        ),
        target=_truth_table(("1", "1", "1", "0")),
        reference='def build():\n    return [["ccx", 0, 1, 2], ["x", 2]]\n',
    ),
    Exercise(
        task_id="qiskit-textbook-or-gate",
        notebook="content/ch-ex/ex1.ipynb",
        cell=16,
        anchor="The output is `'1'` if either input is `'1'`.",
        statement=(
            "Build the OR gate the exercise describes with the NOT, CNOT and Toffoli gates. "
            f"{GATE_WIRES} The output is '1' if either input is '1'."
        ),
        target=_truth_table(("0", "1", "1", "1")),
        reference='def build():\n    return [["cx", 0, 2], ["cx", 1, 2], ["ccx", 0, 1, 2]]\n',
    ),
    Exercise(
        task_id="qiskit-textbook-bell-01-10",
        notebook="content/ch-gates/multiple-qubits-entangled-states.ipynb",
        cell=35,
        anchor="Create a quantum circuit that produces the Bell state",
        statement=(
            "Prepare the state the exercise names, (|01> + |10>)/sqrt(2), on exactly two wires starting "
            "from |00>, leaving the amplitudes in phase. Wire 0 is the most significant bit."
        ),
        target=_state([0, SQRT_HALF, SQRT_HALF, 0], 2),
        reference='def build():\n    return [["x", 1], ["h", 0], ["cx", 0, 1]]\n',
    ),
    Exercise(
        task_id="qiskit-textbook-hzh-is-x",
        notebook="content/ch-states/single-qubit-gates.ipynb",
        cell=17,
        anchor="HZH",
        statement=(
            "Show that HZH is equivalent to the X gate by returning a one-wire program whose unitary "
            "equals X. Global phase is ignored."
        ),
        target=_unitary(X, 1),
        reference='def build():\n    return [["h", 0], ["z", 0], ["h", 0]]\n',
    ),
    Exercise(
        task_id="qiskit-textbook-xz-is-y",
        notebook="content/ch-states/single-qubit-gates.ipynb",
        cell=17,
        anchor="equivalent to a Y-gate",
        statement=(
            "Find a combination of X, Z and H gates equivalent to the Y gate, ignoring global phase, "
            "and return it as a one-wire program."
        ),
        target=_unitary(Y, 1),
        reference='def build():\n    return [["x", 0], ["z", 0]]\n',
    ),
    Exercise(
        task_id="qiskit-textbook-density-pure-y",
        notebook="content/ch-quantum-hardware/density-matrix.ipynb",
        cell=13,
        anchor="Find the corresponding density matrix for the following pure states",
        statement=(
            "Prepare the first pure state the exercise names, (|0> - i|1>)/sqrt(2), on one wire "
            "starting from |0>. The exercise asks for its density matrix; the grader compares the "
            "prepared statevector up to global phase."
        ),
        target=_state([SQRT_HALF, -1j * SQRT_HALF], 1),
        reference='def build():\n    return [["h", 0], ["sdg", 0]]\n',
    ),
    Exercise(
        task_id="qiskit-textbook-uniform-two-qubits",
        notebook="content/ch-quantum-hardware/density-matrix.ipynb",
        cell=13,
        anchor="Use Qiskit to prepare the states",
        statement=(
            "Prepare the second pure state the exercise names, (|00> + |01> + |10> + |11>)/2, on two "
            "wires starting from |00>. Wire 0 is the most significant bit."
        ),
        target=_state([0.5, 0.5, 0.5, 0.5], 2),
        reference='def build():\n    return [["h", 0], ["h", 1]]\n',
    ),
    Exercise(
        task_id="qiskit-textbook-one-third-probability",
        notebook="content/ch-states/representing-qubit-states.ipynb",
        cell=25,
        anchor="Create a state vector that will give a",
        statement=(
            "Prepare a one-wire state whose probability of measuring |0> is exactly 1/3, starting from "
            "|0>. Any phase is accepted; the grader compares the statevector up to global phase."
        ),
        target=_state([1.0 / math.sqrt(3.0), math.sqrt(2.0 / 3.0)], 1),
        reference=f'def build():\n    return [["ry", {2.0 * math.acos(1.0 / math.sqrt(3.0))!r}, 0]]\n',
    ),
)
EXERCISES_BY_ID = {exercise.task_id: exercise for exercise in EXERCISES}
REFERENCES = {exercise.task_id: exercise.reference for exercise in EXERCISES}


def license_receipt() -> LicenseReceipt:
    """The repository's Apache-2.0 LICENSE at the pinned commit."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-28T00:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=LICENSE_URL,
                kind="license_file",
                sha256=LICENSE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=[
                    "Copyright 2019 IBM and its contributors",
                    "Apache License",
                    "Version 2.0, January 2004",
                ],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _relative_member(name: str) -> str:
    """A tarball member's path below the archive's single top-level directory."""
    _, _, relative = name.partition("/")
    return relative


def _notebook_cells(path: StoragePath) -> dict[str, bytes]:
    """Read only the catalogued notebooks from the archive, in one streaming pass."""
    wanted = {exercise.notebook for exercise in EXERCISES}
    notebooks: dict[str, bytes] = {}
    with path.open("rb") as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            relative = _relative_member(member.name)
            if not member.isfile() or relative not in wanted or relative in notebooks:
                continue
            extracted = archive.extractfile(member)
            if extracted is not None:
                notebooks[relative] = extracted.read()
    missing = wanted - notebooks.keys()
    if missing:
        raise ValueError(f"Notebooks missing from {ARCHIVE_FILENAME}: {sorted(missing)}")
    return notebooks


def read_exercises(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Yield one row per catalogued exercise, quoting its notebook cell verbatim."""
    notebooks = _notebook_cells(path)
    parsed: dict[str, list[dict[str, Any]]] = {}
    for exercise in EXERCISES:
        cells = parsed.get(exercise.notebook)
        if cells is None:
            cells = json.loads(notebooks[exercise.notebook])["cells"]
            parsed[exercise.notebook] = cells
        text = "".join(cells[exercise.cell]["source"]).strip()
        if exercise.anchor not in text:
            raise ValueError(f"{exercise.notebook} cell {exercise.cell} does not hold {exercise.anchor!r}")
        yield {"id": exercise.task_id, "notebook": exercise.notebook, "cell": exercise.cell, "excerpt": text}


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    exercise = EXERCISES_BY_ID.get(str(row.data.get("id")))
    if exercise is None:
        return source_defect("unknown_exercise", str(row.data.get("id")))
    package = script_package(
        GRADE_FILES,
        dict(exercise.target),
        environment=required_grader_environment(context),
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    prompt = "\n\n".join((str(row.data["excerpt"]), exercise.statement.strip(), PROGRAM_CONTRACT.strip()))
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=prompt),),
        package=package,
        evidence={"notebook": row.data["notebook"], "cell": row.data["cell"]},
        answer_format=StatedFormat(),
    )
    return task.model_copy(
        update={
            "id": exercise.task_id,
            "tags": TAGS,
            "labels": {"notebook": exercise.notebook, "kind": str(exercise.target["kind"])},
        }
    )


def reference_submission(task: TaskSpec) -> Reply | None:
    """The catalogued reference program, submitted as the recipe's golden control."""
    code = REFERENCES.get(task.id)
    return answer_reply(task, code) if code else None


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.QISKIT_COMMUNITY,
                upstream_dataset=DATASET,
                upstream_name="Qiskit Textbook",
                subset="exercises",
                build_path="Qiskit Textbook exercise intake",
                family="quantum-simulation",
                tags=TAGS,
                license_receipt=license_receipt(),
                notes=(
                    "Exercises from the pinned Qiskit Textbook checkout, quoted verbatim: the chapter-1 "
                    "classical logic gates, the textbook's state-preparation, density-matrix and unitary "
                    "exercises. Each task asks for a circuit program and is graded by rebuilding it on "
                    "Qiskit Aer and comparing the simulated statevector, unitary or truth table against the "
                    "exercise's own mathematical target. Notebooks are read from the commit archive; the "
                    "repository's Apache-2.0 LICENSE covers the text."
                ),
            ),
            config=CurationRecipe(
                name="qiskit-textbook-exercises",
                source=UrlSource(
                    url=ARCHIVE_URL,
                    sha256=ARCHIVE_SHA256,
                    filename=ARCHIVE_FILENAME,
                    format=SourceFormat.GENERATED,
                    read=read_exercises,
                ),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                controls=Controls(golden=reference_submission),
                grader=QUANTUM_SIMULATOR_ENVIRONMENT,
            ),
        )
    ]
