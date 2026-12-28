# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The PennyLane demonstration source: catalogued targets, converter output and archive reads."""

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

from experiments.post_training.task_curation.datasets.chip_sim.pennylane_demos import tasks as pennylane_demos
from experiments.post_training.task_curation.datasets.chip_sim.quantum_circuit import (
    as_complex,
    expectation_value,
    run_build,
    state_fidelity,
    unitary_fidelity,
    validate_program,
)
from experiments.post_training.task_curation.datasets.chip_sim.quantum_reference import (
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
REPO_PREFIX = f"demos-{pennylane_demos.REVISION}"


def _row(task_id: str) -> RawRow:
    demo = pennylane_demos.DEMOS_BY_ID[task_id]
    return RawRow(
        task_id,
        Source(dataset="fixture", revision="pin", row="0", importer_revision="1"),
        {"id": task_id, "demo": demo.demo, "title": demo.title, "summary": "summary", "source": "r'''demo'''"},
    )


@pytest.mark.parametrize("demo", pennylane_demos.DEMOS, ids=lambda demo: demo.task_id)
def test_every_reference_program_reproduces_its_declared_target(demo):
    """The reference program meets the demonstration's own target, so the golden control can score one."""
    program = run_build(demo.reference)
    assert program is not None
    program = validate_program(program, demo.n_qubits)
    target = demo.target
    if target["kind"] == "state":
        assert state_fidelity(as_complex(target["vector"]), run_program(program, demo.n_qubits)) >= 1 - 1e-9
    elif target["kind"] == "unitary":
        expected = as_complex(target["matrix"]).reshape(2**demo.n_qubits, 2**demo.n_qubits)
        assert unitary_fidelity(expected, program_matrix(program, demo.n_qubits)) >= 1 - 1e-9
    else:
        energy = expectation_value(target["terms"], run_program(program, demo.n_qubits), demo.n_qubits)
        assert abs(energy - float(target["value"])) <= 1e-9


def test_the_adder_target_permutes_every_basis_state():
    """The adder unitary maps |a>|b>|c> to |a>|b>|c XOR ((a + b) mod 4)> for all 64 inputs."""
    expected = pennylane_demos._adder_permutation().astype(complex)
    program = validate_program(
        [["cx", 0, 4], ["cx", 2, 4], ["ccx", 0, 2, 5], ["cx", 1, 5], ["cx", 3, 5]], 6
    )
    assert unitary_fidelity(expected, program_matrix(program, 6)) >= 1 - 1e-9
    assert sorted(set(expected.reshape(-1).real)) == [0.0, 1.0]


def test_the_converter_quotes_the_pinned_metadata_and_withholds_the_reference():
    demo = pennylane_demos.DEMOS_BY_ID["pennylane-qft-three"]
    task = pennylane_demos.convert(_row(demo.task_id), CONTEXT)
    assert task.id == demo.task_id
    config = grader_config(task)
    assert config == dict(demo.target)
    assert demo.reference.strip() not in json.dumps(config)
    prompt = task.context.events[0].content
    assert demo.title in prompt
    assert "def build()" in prompt


def test_an_unknown_row_is_a_source_defect():
    row = RawRow(
        "pennylane-not-a-demo",
        Source(dataset="fixture", revision="pin", row="0", importer_revision="1"),
        {"id": "pennylane-not-a-demo", "demo": "x", "title": "x", "summary": "", "source": ""},
    )
    rejection = pennylane_demos.convert(row, CONTEXT)
    assert rejection.kind == "source_defect"


def test_the_golden_control_submits_the_catalogued_reference():
    demo = pennylane_demos.DEMOS_BY_ID["pennylane-qft-three"]
    task = pennylane_demos.convert(_row(demo.task_id), CONTEXT)
    reply = pennylane_demos.reference_submission(task)
    assert isinstance(reply.event, TextMessage)
    assert reply.event.content == demo.reference


def _archive(tmp_path: Path, titles: dict[str, str]) -> Path:
    path = tmp_path / "archive.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for demo_dir, title in titles.items():
            members = {
                f"{demo_dir}/metadata.json": json.dumps({"title": title, "seoDescription": "summary"}).encode(),
                f"{demo_dir}/demo.py": b'r"""' + title.encode() + b'"""\n',
            }
            for member, data in members.items():
                info = tarfile.TarInfo(f"{REPO_PREFIX}/{pennylane_demos.DEMO_ROOT}/{member}")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    return path


def test_the_reader_quotes_each_demonstrations_pinned_metadata(tmp_path):
    titles = {demo.demo: demo.title for demo in pennylane_demos.DEMOS}
    rows = list(pennylane_demos.read_demos(_archive(tmp_path, titles), CONTEXT))
    assert [row["id"] for row in rows] == [demo.task_id for demo in pennylane_demos.DEMOS]
    assert [row["title"] for row in rows] == [demo.title for demo in pennylane_demos.DEMOS]


def test_a_demonstration_retitled_upstream_fails_the_read(tmp_path):
    titles = {demo.demo: "something else" for demo in pennylane_demos.DEMOS}
    with pytest.raises(ValueError, match="is titled"):
        list(pennylane_demos.read_demos(_archive(tmp_path, titles), CONTEXT))


def test_a_missing_demonstration_fails_the_read(tmp_path):
    titles = {demo.demo: demo.title for demo in pennylane_demos.DEMOS[:-1]}
    with pytest.raises(ValueError, match="missing"):
        list(pennylane_demos.read_demos(_archive(tmp_path, titles), CONTEXT))


def test_the_source_runs_its_grader_in_the_quantum_simulator_and_trains():
    source = pennylane_demos.sources()[0]
    assert source.intended_use.value == "train"
    assert source.config.grader == QUANTUM_SIMULATOR_ENVIRONMENT
    assert source.config.source.sha256 == pennylane_demos.ARCHIVE_SHA256
    assert pennylane_demos.REVISION in source.config.source.url
    assert "license:apache-2.0" in source.info.tags
    assert source.info.license_receipt.revision == pennylane_demos.REVISION
