# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""PennyLane demonstration exercises graded by simulating the submitted circuit on ``default.qubit``.

Each row is one pinned ``PennyLaneAI/demos`` demonstration. The demonstration's title and search
description are quoted verbatim from its ``metadata.json``; the task restates the circuit the demo
builds as a precise, self-contained target (a statevector, a unitary, or a ground-state energy).
The grader rebuilds the submitted circuit program on PennyLane's ``default.qubit`` and compares the
simulated result with the target. Reference programs ship beside the catalog for the golden control.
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
DATASET = "demos"
REPO = "PennyLaneAI/demos"
REVISION = "2662aa0ebf754dc9718f3c105902b09b7d92586c"
ARCHIVE_URL = f"https://codeload.github.com/{REPO}/tar.gz/{REVISION}"
ARCHIVE_FILENAME = f"pennylane-demos-{REVISION}.tar.gz"
ARCHIVE_SHA256 = "7612cb33e8e7af29825b24301e30f7aa77c596cecddb783b9406b32371a73fdd"
"""The codeload archive digest, recorded by the in-region validation run."""
LICENSE_URL = f"https://raw.githubusercontent.com/{REPO}/{REVISION}/LICENSE"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
SOURCE_ID = source_identifier(SourceOrigin.PENNYLANE_AI, DATASET, None, None)
VERSION = "2026.12.28.1"
GRADER_TIMEOUT = 120.0
TAGS = ("rlvr", "single-turn", "quantum", "license:apache-2.0")
GRADE_FILES = grade_script(HERE / "grade.py", *shipped_files(HERE.parent, "quantum_circuit.py"))
DEMO_ROOT = "demonstrations_v2"
SQRT_HALF = 1.0 / math.sqrt(2.0)


class TargetKind(StrEnum):
    """What a submitted circuit program is checked against."""

    STATE = "state"
    UNITARY = "unitary"
    EXPECTATION = "expectation"


@dataclass(frozen=True)
class Demo:
    """One demonstration, its title as pinned upstream and the exercise derived from it."""

    task_id: str
    demo: str
    title: str
    statement: str
    target: Mapping[str, object]
    reference: str

    @property
    def n_qubits(self) -> int:
        return int(self.target["n_qubits"])


def _pairs(values: np.ndarray) -> list[list[float]]:
    flat = np.asarray(values, dtype=complex).reshape(-1)
    return [[float(value.real), float(value.imag)] for value in flat]


def _state(vector: Sequence[complex], n_qubits: int) -> dict[str, object]:
    return {"kind": TargetKind.STATE.value, "n_qubits": n_qubits, "vector": _pairs(np.asarray(vector))}


def _unitary(matrix: np.ndarray, n_qubits: int) -> dict[str, object]:
    return {"kind": TargetKind.UNITARY.value, "n_qubits": n_qubits, "matrix": _pairs(matrix)}


def _dft(n_qubits: int) -> np.ndarray:
    """The quantum Fourier transform on ``n_qubits``, wire zero the most significant bit."""
    size = 2**n_qubits
    return np.array(
        [[math.e ** (2j * math.pi * row * column / size) for column in range(size)] for row in range(size)],
        dtype=complex,
    ) / math.sqrt(size)


def _adder_permutation(n_qubits: int = 6) -> np.ndarray:
    """``|a>|b>|c> -> |a>|b>|c XOR ((a + b) mod 4)>`` on wires a0, a1, b0, b1, c0, c1."""
    matrix = np.zeros((2**n_qubits, 2**n_qubits))
    for index in range(2**n_qubits):
        bits = [(index >> (n_qubits - 1 - wire)) & 1 for wire in range(n_qubits)]
        a, b, c = bits[0] + 2 * bits[1], bits[2] + 2 * bits[3], bits[4] + 2 * bits[5]
        total = c ^ ((a + b) % 4)
        updated = [*bits[:4], total & 1, (total >> 1) & 1]
        target = 0
        for bit in updated:
            target = (target << 1) | bit
        matrix[target, index] = 1.0
    return matrix


QFT_THREE = (
    "def build():\n"
    '    return [["h", 0], ["cp", 1.5707963267948966, 0, 1], ["cp", 0.7853981633974483, 0, 2],\n'
    '            ["h", 1], ["cp", 1.5707963267948966, 1, 2], ["h", 2], ["swap", 0, 2]]\n'
)

DEMOS: tuple[Demo, ...] = (
    Demo(
        task_id="pennylane-single-qubit-state-preparation",
        demo="tutorial_state_preparation",
        title="Training a quantum circuit with PyTorch",
        statement=(
            "Prepare the one-wire state sqrt(3/10) |0> + sqrt(7/10) |1> starting from |0>. Any global phase "
            "is accepted; the grader compares the statevector up to global phase."
        ),
        target=_state([math.sqrt(0.3), math.sqrt(0.7)], 1),
        reference=f'def build():\n    return [["ry", {2.0 * math.acos(math.sqrt(0.3))!r}, 0]]\n',
    ),
    Demo(
        task_id="pennylane-qft-three",
        demo="tutorial_qft",
        title="Intro to quantum Fourier transform",
        statement=(
            "Implement the quantum Fourier transform on three wires: the unitary that maps |j> to "
            "(1/sqrt(8)) * sum_k exp(2*pi*i*j*k/8) |k>, with wire 0 the most significant bit. The sum over k "
            "runs over the computational basis. Global phase is ignored."
        ),
        target=_unitary(_dft(3), 3),
        reference=QFT_THREE,
    ),
    Demo(
        task_id="pennylane-qpe-t-gate",
        demo="tutorial_qpe",
        title="Intro to quantum phase estimation",
        statement=(
            "Run three-bit quantum phase estimation on the T gate. Wires 0, 1 and 2 are the estimation "
            "register with wire 0 the most significant bit; the target wire 3 is prepared in the |1> "
            "eigenstate of T = diag(1, exp(i*pi/4)). Return the state after the inverse QFT, which encodes "
            "the phase exactly."
        ),
        target=_state(
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            4,
        ),
        reference=(
            "def build():\n"
            '    return [["x", 3], ["h", 0], ["h", 1], ["h", 2],\n'
            '            ["cp", 3.141592653589793, 0, 3], ["cp", 1.5707963267948966, 1, 3],\n'
            '            ["cp", 0.7853981633974483, 2, 3],\n'
            '            ["swap", 0, 2], ["h", 2], ["cp", -1.5707963267948966, 1, 2], ["h", 1],\n'
            '            ["cp", -0.7853981633974483, 0, 2], ["cp", -1.5707963267948966, 0, 1], ["h", 0]]\n'
        ),
    ),
    Demo(
        task_id="pennylane-grover-two-qubits",
        demo="tutorial_grovers_algorithm",
        title="Grover's algorithm",
        statement=(
            "Implement one full Grover iteration for two wires with the marked state |11>: the phase oracle "
            "flips the sign of |11> and the diffusion operator reflects about the uniform superposition. "
            "Starting from |00>, the final state must be |11>. Wire 0 is the most significant bit."
        ),
        target=_state([0, 0, 0, 1], 2),
        reference=(
            "def build():\n"
            '    return [["h", 0], ["h", 1], ["cz", 0, 1],\n'
            '            ["h", 0], ["h", 1], ["x", 0], ["x", 1], ["cz", 0, 1], ["x", 0], ["x", 1],\n'
            '            ["h", 0], ["h", 1]]\n'
        ),
    ),
    Demo(
        task_id="pennylane-two-bit-adder",
        demo="tutorial_how_to_use_quantum_arithmetic_operators",
        title="How to use quantum arithmetic operators",
        statement=(
            "Implement a two-bit ripple-carry adder on six wires: wires 0-1 hold a (wire 0 the low bit), "
            "wires 2-3 hold b (wire 2 the low bit), and wires 4-5 hold the output register c (wire 4 the low "
            "bit). The circuit must map |a>|b>|c> to |a>|b>|c XOR ((a + b) mod 4)> for every input, leaving "
            "a and b unchanged."
        ),
        target=_unitary(_adder_permutation(), 6),
        reference=(
            'def build():\n    return [["cx", 0, 4], ["cx", 2, 4], ["ccx", 0, 2, 5], ["cx", 1, 5], ["cx", 3, 5]]\n'
        ),
    ),
    Demo(
        task_id="pennylane-qubit-rotation-imaginary",
        demo="tutorial_qubit_rotation",
        title="Basic tutorial: qubit rotation",
        statement=(
            "Prepare the one-wire state (|0> + i|1>)/sqrt(2) from |0> using a rotation and a phase gate. "
            "The grader compares the statevector up to global phase."
        ),
        target=_state([SQRT_HALF, 1j * SQRT_HALF], 1),
        reference='def build():\n    return [["h", 0], ["s", 0]]\n',
    ),
    Demo(
        task_id="pennylane-phase-kickback",
        demo="tutorial_phase_kickback",
        title="Building a quantum lock using phase kickback",
        statement=(
            "Reproduce the phase-kickback circuit: the control wire 0 starts in |+>, the target wire 1 "
            "starts in |1>, and a controlled phase of pi/4 is applied. Return the final two-wire state, "
            "with wire 0 the most significant bit."
        ),
        target=_state([0, SQRT_HALF, 0, (SQRT_HALF * (math.cos(math.pi / 4) + 1j * math.sin(math.pi / 4)))], 2),
        reference='def build():\n    return [["x", 1], ["h", 0], ["cp", 0.7853981633974483, 0, 1]]\n',
    ),
    Demo(
        task_id="pennylane-heisenberg-ground-state",
        demo="tutorial_vqe",
        title="A brief overview of VQE",
        statement=(
            "Prepare the ground state of the two-wire Heisenberg Hamiltonian H = X0 X1 + Y0 Y1 + Z0 Z1, "
            "whose ground energy is -3. The grader computes <H> on the prepared state and requires it to "
            "equal the ground energy."
        ),
        target={
            "kind": TargetKind.EXPECTATION.value,
            "n_qubits": 2,
            "terms": [["XX", 1.0], ["YY", 1.0], ["ZZ", 1.0]],
            "value": -3.0,
        },
        reference='def build():\n    return [["x", 1], ["h", 0], ["cx", 0, 1], ["z", 0]]\n',
    ),
)
DEMOS_BY_ID = {demo.task_id: demo for demo in DEMOS}
REFERENCES = {demo.task_id: demo.reference for demo in DEMOS}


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
                quoted_lines=["Apache License", "Version 2.0, January 2004"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _relative_member(name: str) -> str:
    """A tarball member's path below the archive's single top-level directory."""
    _, _, relative = name.partition("/")
    return relative


def _demo_files(path: StoragePath) -> dict[str, bytes]:
    """Read the catalogued demonstrations' metadata and source in one streaming pass."""
    wanted = {f"{DEMO_ROOT}/{demo.demo}/{name}" for demo in DEMOS for name in ("metadata.json", "demo.py")}
    files: dict[str, bytes] = {}
    with path.open("rb") as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            relative = _relative_member(member.name)
            if not member.isfile() or relative not in wanted or relative in files:
                continue
            extracted = archive.extractfile(member)
            if extracted is not None:
                files[relative] = extracted.read()
    missing = wanted - files.keys()
    if missing:
        raise ValueError(f"Demonstrations missing from {ARCHIVE_FILENAME}: {sorted(missing)}")
    return files


def read_demos(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Yield one row per catalogued demonstration, quoting its pinned metadata verbatim."""
    files = _demo_files(path)
    for demo in DEMOS:
        metadata = json.loads(files[f"{DEMO_ROOT}/{demo.demo}/metadata.json"])
        title = str(metadata["title"])
        if title != demo.title:
            raise ValueError(f"{demo.demo} is titled {title!r}, not {demo.title!r}")
        yield {
            "id": demo.task_id,
            "demo": demo.demo,
            "title": title,
            "summary": str(metadata.get("seoDescription") or ""),
            "source": files[f"{DEMO_ROOT}/{demo.demo}/demo.py"].decode("utf-8", errors="replace"),
        }


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    demo = DEMOS_BY_ID.get(str(row.data.get("id")))
    if demo is None:
        return source_defect("unknown_demo", str(row.data.get("id")))
    package = script_package(
        GRADE_FILES,
        dict(demo.target),
        environment=required_grader_environment(context),
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    excerpt = f"{row.data['title']}\n\n{row.data['summary']}".strip()
    prompt = "\n\n".join((excerpt, demo.statement.strip(), PROGRAM_CONTRACT.strip()))
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=prompt),),
        package=package,
        evidence={"demo": row.data["demo"], "source": row.data["source"]},
        answer_format=StatedFormat(),
    )
    return task.model_copy(
        update={"id": demo.task_id, "tags": TAGS, "labels": {"demo": demo.demo, "kind": str(demo.target["kind"])}}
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
                origin=SourceOrigin.PENNYLANE_AI,
                upstream_dataset=DATASET,
                upstream_name="PennyLane demos",
                build_path="PennyLane demonstration intake",
                family="quantum-simulation",
                tags=TAGS,
                license_receipt=license_receipt(),
                notes=(
                    "Circuit exercises derived from pinned PennyLane demonstrations, with each demo's title "
                    "and search description quoted verbatim from its metadata. The tasks restate the circuit "
                    "a demonstration builds as a statevector, unitary or ground-state-energy target and are "
                    "graded by rebuilding the submitted circuit program on PennyLane's default.qubit. The "
                    "repository's Apache-2.0 LICENSE covers the demonstration text."
                ),
            ),
            config=CurationRecipe(
                name="pennylane-demos",
                source=UrlSource(
                    url=ARCHIVE_URL,
                    sha256=ARCHIVE_SHA256,
                    filename=ARCHIVE_FILENAME,
                    format=SourceFormat.GENERATED,
                    read=read_demos,
                ),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                controls=Controls(golden=reference_submission),
                grader=QUANTUM_SIMULATOR_ENVIRONMENT,
            ),
        )
    ]
