# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The physics-simulator task families publish their contract and grade only the recomputed value.

These tests need no simulator: they check the declarations, the converted task shape, the registry
identity and the numeric submission contract the graders share. Running a simulator happens in the
graders themselves, which are validated in the worker environment by
``datasets/chip_sim/validate.py``.
"""

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements, ScriptGrader, Source, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import IntendedUse, OracleCommand, RawRow

from experiments.post_training.task_curation.datasets.chip_sim import submission
from experiments.post_training.task_curation.datasets.chip_sim.mujoco_control import tasks as mujoco_control
from experiments.post_training.task_curation.datasets.chip_sim.openmm_md import tasks as openmm_md
from experiments.post_training.task_curation.datasets.chip_sim.pyscf_chemistry import tasks as pyscf_chemistry
from experiments.post_training.task_curation.datasets.environments import PHYSICS_SIMULATOR_ENVIRONMENT
from experiments.post_training.task_curation.environment import Placement, placement
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

FAMILIES = (mujoco_control, pyscf_chemistry, openmm_md)
LOCK = "requirements.lock"


def converted(module, index: int = 0):
    environment = EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock=LOCK)
    task_id, contract = module.registry()[index]
    row = RawRow(
        task_id,
        Source(dataset=module.DATASET, revision=module.WHEEL_SHA256, row=task_id, importer_revision="1"),
        {"id": task_id, "contract": contract},
    )
    return module.convert(row, ConversionContext(inputs={}, grader_environment=environment))


def test_each_physics_source_runs_its_grader_in_the_shared_worker_environment():
    """Every family declares Apache-2.0 training data and the one physics environment, graded natively."""
    assert placement(PHYSICS_SIMULATOR_ENVIRONMENT) is Placement.WORKER
    sources = all_sources()
    for module in FAMILIES:
        source = sources[f"Marin:{module.DATASET}/train"]
        assert source.info.family == "scientific-simulator"
        assert any(tag.startswith("license:apache-2.0") or tag.startswith("license:mit") for tag in source.info.tags)
        assert source.config is not None
        assert source.config.intended_use is IntendedUse.TRAIN
        assert source.config.grader is PHYSICS_SIMULATOR_ENVIRONMENT
        assert source.config.controls is not None
        assert source.name in runnable_sources()


def test_a_task_hands_the_grader_the_contract_its_prompt_publishes():
    """The prompt carries every input the grader's config holds, so a solver needs no hidden data."""
    for module in FAMILIES:
        task = converted(module)
        instruction = task.context.events[0]
        assert isinstance(instruction, TextMessage)
        verifier = {resource.path for resource in task.resources.verifier}
        assert verifier == {"grade.py", "submission.py", "config.json"}
        assert isinstance(task.grader, ScriptGrader)
        placement_environment = task.grader.placement.environment
        assert placement_environment is not None
        assert placement_environment.packages_lock == LOCK
        contract = module.registry()[0][1]
        if module is mujoco_control:
            assert contract["model_xml"] in instruction.content
        elif module is pyscf_chemistry:
            for _symbol, *position in contract["atoms"]:
                assert f"{position[0]:.6f} {position[1]:.6f} {position[2]:.6f}" in instruction.content
        else:
            assert f"{len(contract['particles'])} particles" in instruction.content


def test_no_task_publishes_the_value_it_grades():
    """Neither the contract nor the grader config carries the expected observable."""
    for module in FAMILIES:
        task = converted(module)
        contract = module.registry()[0][1]
        assert not {"expected", "answer", "value"} & set(contract)
        assert not {"expected", "answer", "value"} & set(task.labels)
        instruction = task.context.events[0]
        assert isinstance(instruction, TextMessage)
        assert "expected" not in instruction.content.lower()


def test_each_registry_is_a_stable_distinct_population():
    """Rows are identified by their registry position, so the order and ids are the artifact identity."""
    for module in FAMILIES:
        first, second = module.registry(), module.registry()
        assert [task_id for task_id, _ in first] == [task_id for task_id, _ in second]
        assert [contract for _, contract in first] == [contract for _, contract in second]
        assert len({task_id for task_id, _ in first}) == len(first)
        assert len(first) >= 16


def test_every_chemistry_task_stretches_the_molecule_off_its_tabulated_geometry():
    """No row restates a published equilibrium geometry, whose energy or dipole a model may recall."""
    for task_id, contract in pyscf_chemistry.registry():
        equilibrium = pyscf_chemistry._stretched(pyscf_chemistry.MOLECULES[contract["formula"]], 1.0)
        published = [[symbol, *position] for symbol, position in equilibrium]
        assert published != contract["atoms"], task_id
    with pytest.raises(ValueError, match="off equilibrium"):
        pyscf_chemistry.contract(molecule="water", factor=1.0, basis="STO-3G", observable="rhf_energy")


def test_the_oracle_control_executes_the_shipped_solver_and_writes_the_answer_file():
    """The golden control is a program in the task's own environment, not a recorded number."""
    for module in FAMILIES:
        task = converted(module)
        control = module.CONTROLS.golden
        assert control is not None
        submission_control = control(task)
        assert isinstance(submission_control, OracleCommand)
        assert submission_control.answer_file == "answer.txt"
        assert "/oracle.py /oracle.json" in submission_control.command
        oracle = {resource.path for resource in task.resources.oracle}
        assert oracle == {"oracle.py", "oracle.json"}


def test_the_negative_control_parses_as_a_number_and_is_still_wrong():
    """The negative control fails on its value, so it exercises the comparison rather than the parser."""
    for module in FAMILIES:
        task = converted(module)
        assert module.CONTROLS.negative is not None
        negative = module.CONTROLS.negative(task)
        text = negative.event.content
        assert isinstance(text, str)
        assert submission.submitted_value(text) == 0.0


@pytest.mark.parametrize(
    "reply,expected",
    [
        ('```json\n{"value": -117.2}\n```', -117.2),
        ('{"value": 3}\n', 3.0),
        ("12.5", 12.5),
        ('The energy is:\n```json\n{"value": 1e-3}\n```\nDone.', 0.001),
        ('```json\n{"value": 1.0}\n```\nrevised:\n```json\n{"value": 2.0}\n```', 2.0),
        ('```json\n{"value": NaN}\n```', None),
        ('```json\n{"value": true}\n```', None),
        ('```json\n{"value": "12.5"}\n```', None),
        # A JSON integer can exceed the float range; the conversion raises OverflowError, and an
        # out-of-range answer must score zero rather than fault the grader.
        ('```json\n{"value": ' + "9" * 400 + "}\n```", None),
        ('```json\n{"value": 1.0, "value": 2.0}\n```', None),
        ('```text\n{"value": 1.0}\n```', None),
        ("two numbers 1.0 and 2.0", None),
        ("", None),
    ],
)
def test_the_submission_contract_reads_one_finite_number(reply, expected):
    assert submission.submitted_value(reply) == expected


def test_the_reward_is_inclusive_at_the_tolerance_boundary():
    """A rounded observable at exactly the published tolerance passes; beyond it fails."""
    assert submission.observable_reward(1.0001, 1.0, 1e-4) == 1.0
    assert submission.observable_reward(1.0002, 1.0, 1e-4) == 0.0
    assert submission.observable_reward(None, 1.0, 1e-4) == 0.0
