# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Qiskit Textbook exercise source: catalogued targets, converter output and notebook reads."""

import io
import json
import tarfile
from pathlib import Path

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.grader import grader_config
from taskcompendium.models import EnvironmentRequirements, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow, Source

from experiments.post_training.task_curation.datasets.chip_sim.qiskit_textbook import tasks as qiskit_textbook
from experiments.post_training.task_curation.datasets.chip_sim.quantum_circuit import (
    as_complex,
    basis_state,
    extract_python_block,
    from_little_endian_state,
    run_build,
    state_fidelity,
    unitary_fidelity,
    validate_program,
)
from experiments.post_training.task_curation.datasets.chip_sim.quantum_reference import (
    basis_vector,
    program_matrix,
    run_program,
)
from experiments.post_training.task_curation.datasets.environments import QUANTUM_SIMULATOR_ENVIRONMENT

CONTEXT = ConversionContext(
    inputs={},
    grader_environment=EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="gs://bucket/lock.txt"
    ),
)
REPO_PREFIX = f"qiskit-textbook-{qiskit_textbook.REVISION}"


def _row(task_id: str, excerpt: str = "Takes two binary strings as input and gives one as output.") -> RawRow:
    return RawRow(
        task_id,
        Source(dataset="fixture", revision="pin", row="0", importer_revision="1"),
        {"id": task_id, "notebook": "content/ch-ex/ex1.ipynb", "cell": 7, "excerpt": excerpt},
    )


def _reference_program(exercise: qiskit_textbook.Exercise) -> list[list[object]]:
    program = run_build(exercise.reference)
    assert program is not None
    return validate_program(program, exercise.n_qubits)


@pytest.mark.parametrize("exercise", qiskit_textbook.EXERCISES, ids=lambda exercise: exercise.task_id)
def test_every_reference_program_reproduces_its_declared_target(exercise):
    """The reference program meets the exercise's own target, so the golden control can score one."""
    program = _reference_program(exercise)
    target = exercise.target
    if target["kind"] == "state":
        assert state_fidelity(as_complex(target["vector"]), run_program(program, exercise.n_qubits)) >= 1 - 1e-9
    elif target["kind"] == "unitary":
        expected = as_complex(target["matrix"]).reshape(2**exercise.n_qubits, 2**exercise.n_qubits)
        assert unitary_fidelity(expected, program_matrix(program, exercise.n_qubits)) >= 1 - 1e-9
    else:
        for bits, output in target["table"].items():
            prepared = [["x", wire] for wire, bit in enumerate(bits) if bit == "1"] + program
            expected = basis_vector(int(f"{bits}{output}", 2), exercise.n_qubits)
            assert state_fidelity(expected, run_program(prepared, exercise.n_qubits)) >= 1 - 1e-9


def test_a_little_endian_library_state_is_read_with_wire_zero_first():
    """Qiskit's amplitude index adds wire 0 at 2**0, so |10> there is wire 0 set, not wire 1."""
    little = [0j, 1 + 0j, 0j, 0j]
    assert state_fidelity(basis_state("10"), from_little_endian_state(little, 2)) == 1.0
    assert state_fidelity(basis_state("01"), from_little_endian_state(little, 2)) == 0.0


def test_a_gate_target_writes_its_output_after_the_input_wires():
    """The truth-table task's output lives on the wire after the two input wires."""
    target = qiskit_textbook.EXERCISES_BY_ID["qiskit-textbook-and-gate"].target
    assert (target["inputs"], target["outputs"], target["n_qubits"]) == (2, 1, 3)
    assert sorted(target["table"]) == ["00", "01", "10", "11"]


def test_a_wrong_circuit_does_not_reach_the_target():
    """A different gate on the same wires misses the declared truth table."""
    program = validate_program([["cx", 0, 1]], 3)
    prepared = [["x", 0], ["x", 1], *program]
    expected = basis_vector(int("111", 2), 3)
    assert state_fidelity(expected, run_program(prepared, 3)) < 0.5


def test_the_converter_ships_the_target_and_withholds_the_reference():
    exercise = qiskit_textbook.EXERCISES_BY_ID["qiskit-textbook-and-gate"]
    task = qiskit_textbook.convert(_row(exercise.task_id, excerpt=exercise.anchor), CONTEXT)
    assert task.id == exercise.task_id
    config = grader_config(task)
    assert config == dict(exercise.target)
    assert exercise.reference.strip() not in json.dumps(config)
    prompt = task.context.events[0].content
    assert exercise.anchor in prompt
    assert "def build()" in prompt, "the answer contract must be stated in the prompt"


def test_an_unknown_row_is_a_source_defect():
    rejection = qiskit_textbook.convert(_row("qiskit-textbook-not-a-task"), CONTEXT)
    assert rejection.kind == "source_defect"


def test_an_empty_reply_yields_no_program():
    assert extract_python_block("") is None
    assert extract_python_block("I cannot answer.") is None


def test_the_golden_control_submits_the_catalogued_reference():
    exercise = qiskit_textbook.EXERCISES_BY_ID["qiskit-textbook-and-gate"]
    task = qiskit_textbook.convert(_row(exercise.task_id), CONTEXT)
    reply = qiskit_textbook.reference_submission(task)
    assert isinstance(reply.event, TextMessage)
    assert reply.event.content == exercise.reference


def _archive(tmp_path: Path, cells: dict[str, list[str]]) -> Path:
    path = tmp_path / "archive.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for notebook, sources in cells.items():
            payload = json.dumps({"cells": [{"cell_type": "markdown", "source": [source]} for source in sources]})
            data = payload.encode()
            info = tarfile.TarInfo(f"{REPO_PREFIX}/{notebook}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


def _notebooks(anchor: str) -> dict[str, list[str]]:
    cells = {exercise.notebook: [""] * 40 for exercise in qiskit_textbook.EXERCISES}
    for exercise in qiskit_textbook.EXERCISES:
        cells[exercise.notebook][exercise.cell] += f" {anchor} {exercise.anchor}"
    return cells


def test_the_reader_quotes_each_catalogued_cell_verbatim(tmp_path):
    """The staged notebook text, not a copy of it, is what a row carries."""
    rows = list(qiskit_textbook.read_exercises(_archive(tmp_path, _notebooks("quoted")), CONTEXT))
    assert [row["id"] for row in rows] == [exercise.task_id for exercise in qiskit_textbook.EXERCISES]
    assert all(row["excerpt"].startswith("quoted ") for row in rows)


def test_a_moved_exercise_cell_fails_the_read(tmp_path):
    cells = {notebook: ["the text moved"] * 40 for notebook in _notebooks("")}
    with pytest.raises(ValueError, match="does not hold"):
        list(qiskit_textbook.read_exercises(_archive(tmp_path, cells), CONTEXT))


def test_the_source_runs_its_grader_in_the_quantum_simulator_and_trains():
    source = qiskit_textbook.sources()[0]
    assert source.intended_use.value == "train"
    assert source.config.grader == QUANTUM_SIMULATOR_ENVIRONMENT
    assert source.config.source.sha256 == qiskit_textbook.ARCHIVE_SHA256
    assert qiskit_textbook.REVISION in source.config.source.url
    assert "license:apache-2.0" in source.info.tags
    assert source.info.license_receipt.revision == qiskit_textbook.REVISION
