# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A seed-pool task's mode is decided per task, and a shard refuses a row that runs the other way."""

import importlib.util
import sys
from pathlib import Path

import pytest
from marin.rollouts.task_modes import (
    LEGACY_POOL_REVISIONS,
    ModeBasis,
    TaskMode,
    is_held_row,
    require_task_mode,
    task_mode_of_row,
)

MODES_MODULE = Path(__file__).resolve().parents[2] / "experiments" / "seed_rollouts" / "modes.py"


def load_modes():
    spec = importlib.util.spec_from_file_location("seed_rollout_modes", MODES_MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


modes = load_modes()


def test_every_source_rule_names_its_environment():
    assert modes.SOURCE_MODES
    for source, decision in modes.SOURCE_MODES.items():
        assert decision.note, f"{source} has no evidence"
        if decision.mode is TaskMode.CHAT:
            assert decision.basis is ModeBasis.NO_EXECUTOR
            assert decision.blueprint is None and decision.hosted is None
            continue
        assert decision.basis is not ModeBasis.NO_EXECUTOR
        if decision.basis in (ModeBasis.BLUEPRINT_READY, ModeBasis.BLUEPRINT_PROPOSED):
            assert decision.blueprint in modes.BLUEPRINTS, f"{source} names an unknown blueprint"
        if decision.basis is ModeBasis.IMAGE_INPUT_CORDON and decision.blueprint is not None:
            assert decision.blueprint in modes.BLUEPRINTS, f"{source} names an unknown blueprint"
        if decision.basis is ModeBasis.BLUEPRINT_READY:
            assert modes.BLUEPRINTS[decision.blueprint].proven, f"{source} claims a ready build that was never proven"
        if decision.basis is ModeBasis.HOSTED_ENVIRONMENT and decision.hosted is None:
            assert source == modes.RICARDO_SOURCE, f"{source} needs a hosted environment name"


def test_an_image_input_source_is_held_with_its_cordon_reason():
    for source in (
        "vinod-anbalagan/chart-reasoning-verified",
        "FineEnvs/geoguesser-tasks",
        "dattasid/draftforge-cad-engineering-drawings",
    ):
        decision = modes.mode_for(source)
        assert decision.basis is ModeBasis.IMAGE_INPUT_CORDON
        assert modes.is_held(decision), f"{source} must be held while cordoned"
        assert decision.note
    assert modes.environment_document(modes.mode_for("vinod-anbalagan/chart-reasoning-verified")) is not None
    assert modes.environment_document(modes.mode_for("FineEnvs/geoguesser-tasks")) is None


def test_the_mixed_source_has_a_decision_for_each_split():
    assert modes.RICARDO_SPLIT_MODES, "the mixed source needs its split table"
    assert {decision.mode for decision in modes.RICARDO_SPLIT_MODES.values()} == {TaskMode.CHAT, TaskMode.AGENTIC}
    assert any(modes.is_held(decision) for decision in modes.RICARDO_SPLIT_MODES.values())
    for split, decision in modes.RICARDO_SPLIT_MODES.items():
        assert split and split.strip() == split
        assert decision.note


def test_mode_for_refuses_to_guess():
    with pytest.raises(KeyError):
        modes.mode_for("no such source")
    with pytest.raises(ValueError):
        modes.mode_for(modes.RICARDO_SOURCE)
    with pytest.raises(KeyError):
        modes.mode_for(modes.RICARDO_SOURCE, "no_such_split")


def test_environment_document_carries_the_blueprint_build():
    decision = modes.mode_for("TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2")
    assert modes.environment_document(decision) == {
        "type": "dockerfile",
        "image": "python:3.12-slim",
        "dockerfile": modes.BLUEPRINTS["python-plain"].dockerfile,
    }
    assert modes.environment_document(modes.mode_for("MBZUAI/medix-rl-data")) is None


def test_every_blueprint_carries_the_toolcheck_that_proves_it():
    assert modes.BLUEPRINTS
    for key, blueprint in modes.BLUEPRINTS.items():
        assert blueprint.key == key
        assert blueprint.image, f"{key} names no base image"
        assert blueprint.dockerfile.startswith(f"FROM {blueprint.image}\n"), f"{key} builds from another base"
        assert blueprint.check.strip(), f"{key} has no toolcheck"
        assert blueprint.note, f"{key} has no evidence"


def test_a_pool_without_the_mode_column_is_only_accepted_on_a_frozen_revision():
    row = {"POOL_TASK_KEY": "k", "SOURCE": "math_tir"}
    with pytest.raises(ValueError, match="no MODE"):
        task_mode_of_row(row, pool_revision="some-new-revision")
    assert task_mode_of_row(row, pool_revision=next(iter(LEGACY_POOL_REVISIONS))) is None


def test_a_row_with_an_unknown_mode_is_refused():
    row = {"POOL_TASK_KEY": "k", "MODE": "semi"}
    with pytest.raises(ValueError, match="not a task mode"):
        task_mode_of_row(row, pool_revision="mode-revision")


@pytest.mark.parametrize(
    ("row", "mode", "match"),
    [
        ({"POOL_TASK_KEY": "k", "MODE": "agentic"}, TaskMode.CHAT, "runs as chat"),
        ({"POOL_TASK_KEY": "k", "MODE": "chat"}, TaskMode.AGENTIC, "runs as agentic"),
        (
            {"POOL_TASK_KEY": "k", "MODE": "agentic", "MODE_BASIS": "blueprint_proposed"},
            TaskMode.AGENTIC,
            "held until its environment exists",
        ),
    ],
)
def test_require_task_mode_refuses_a_row_that_runs_the_other_way(row, mode, match):
    with pytest.raises(ValueError, match=match):
        require_task_mode(row, mode=mode, pool_revision="mode-revision")


def test_require_task_mode_accepts_a_ready_row_of_its_own_mode():
    chat = {"POOL_TASK_KEY": "k", "MODE": "chat", "MODE_BASIS": "no_executor"}
    agentic = {"POOL_TASK_KEY": "k", "MODE": "agentic", "MODE_BASIS": "blueprint_ready"}
    assert require_task_mode(chat, mode=TaskMode.CHAT, pool_revision="mode-revision") is TaskMode.CHAT
    assert require_task_mode(agentic, mode=TaskMode.AGENTIC, pool_revision="mode-revision") is TaskMode.AGENTIC


def test_is_held_row_needs_a_basis_for_an_agentic_row():
    with pytest.raises(ValueError, match="without MODE_BASIS"):
        is_held_row({"POOL_TASK_KEY": "k", "MODE": "agentic"})
    assert is_held_row({"POOL_TASK_KEY": "k", "MODE": "agentic", "MODE_BASIS": "blueprint_proposed"})
    assert not is_held_row({"POOL_TASK_KEY": "k", "MODE": "agentic", "MODE_BASIS": "row_environment"})
