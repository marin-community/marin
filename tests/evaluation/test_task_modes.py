# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The per-task mode table decides chat versus agentic for one task, not for its source."""

import pytest
from marin.rollouts.task_modes import (
    BLUEPRINTS,
    LEGACY_POOL_REVISIONS,
    RICARDO_SOURCE,
    RICARDO_SPLIT_MODES,
    SOURCE_MODES,
    ModeBasis,
    TaskMode,
    environment_document,
    is_held,
    mode_for,
    require_task_mode,
)


def test_every_source_rule_is_complete():
    assert SOURCE_MODES
    for source, decision in SOURCE_MODES.items():
        assert decision.note, f"{source} has no evidence note"
        if decision.mode is TaskMode.CHAT:
            assert decision.basis is ModeBasis.NO_EXECUTOR
            assert decision.blueprint is None and decision.hosted is None
            continue
        assert decision.basis is not ModeBasis.NO_EXECUTOR
        if decision.basis in (ModeBasis.BLUEPRINT_READY, ModeBasis.BLUEPRINT_PROPOSED):
            assert decision.blueprint in BLUEPRINTS, f"{source} names an unknown blueprint"
        if decision.basis is ModeBasis.BLUEPRINT_READY:
            assert BLUEPRINTS[decision.blueprint].proven, f"{source} claims a ready build that was never proven"
        if decision.basis is ModeBasis.HOSTED_ENVIRONMENT and decision.hosted is None:
            assert source == RICARDO_SOURCE, f"{source} needs a hosted environment name"


def test_ricardo_splits_cover_both_modes_and_name_their_environment():
    assert RICARDO_SPLIT_MODES, "the mixed source needs its split table"
    for split, decision in RICARDO_SPLIT_MODES.items():
        assert split and split.strip() == split
        assert decision.note
        if decision.mode is TaskMode.AGENTIC:
            assert decision.basis in (
                ModeBasis.HOSTED_ENVIRONMENT,
                ModeBasis.BLUEPRINT_READY,
                ModeBasis.BLUEPRINT_PROPOSED,
            )
    assert {decision.mode for decision in RICARDO_SPLIT_MODES.values()} == {TaskMode.CHAT, TaskMode.AGENTIC}


def test_mode_for_refuses_to_guess():
    with pytest.raises(KeyError):
        mode_for("no such source")
    with pytest.raises(ValueError):
        mode_for(RICARDO_SOURCE)
    with pytest.raises(KeyError):
        mode_for(RICARDO_SOURCE, "no_such_split")


def test_mode_for_returns_the_row_rule_for_a_homogeneous_source():
    decision = mode_for("math_tir")
    assert decision.mode is TaskMode.AGENTIC
    assert decision.basis is ModeBasis.ROW_ENVIRONMENT


def test_require_task_mode_refuses_a_row_that_disagrees_with_its_source():
    row = {"POOL_TASK_KEY": "k", "SOURCE": "math_tir", "MODE": TaskMode.CHAT.value}
    with pytest.raises(ValueError, match="classifies as"):
        require_task_mode(row, agentic=False, pool_revision="mode-revision")


def test_require_task_mode_refuses_an_agentic_task_in_a_chat_shard():
    row = {"POOL_TASK_KEY": "k", "SOURCE": "math_tir", "MODE": TaskMode.AGENTIC.value}
    with pytest.raises(ValueError, match="runs as chat"):
        require_task_mode(row, agentic=False, pool_revision="mode-revision")


def test_require_task_mode_refuses_a_held_task():
    held_source = next(source for source, decision in SOURCE_MODES.items() if is_held(decision))
    row = {"POOL_TASK_KEY": "k", "SOURCE": held_source, "MODE": TaskMode.AGENTIC.value}
    with pytest.raises(ValueError, match="held until its environment exists"):
        require_task_mode(row, agentic=True, pool_revision="mode-revision")


def test_require_task_mode_refuses_a_pool_without_the_mode_column():
    row = {"POOL_TASK_KEY": "k", "SOURCE": "math_tir"}
    with pytest.raises(ValueError, match="no MODE"):
        require_task_mode(row, agentic=True, pool_revision="mode-revision")


def test_require_task_mode_accepts_a_frozen_legacy_revision_without_modes():
    row = {"POOL_TASK_KEY": "k", "SOURCE": "math_tir"}
    legacy = next(iter(LEGACY_POOL_REVISIONS))
    assert require_task_mode(row, agentic=False, pool_revision=legacy) is None


def test_require_task_mode_accepts_a_ready_agentic_row():
    row = {
        "POOL_TASK_KEY": "k",
        "SOURCE": "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2",
        "MODE": "agentic",
    }
    decision = require_task_mode(row, agentic=True, pool_revision="mode-revision")
    assert decision.blueprint == "python-plain"


def test_environment_document_carries_the_blueprint_build():
    decision = mode_for("TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2")
    document = environment_document(decision)
    assert document == {
        "type": "dockerfile",
        "image": "python:3.12-slim",
        "dockerfile": BLUEPRINTS["python-plain"].dockerfile,
    }
    assert environment_document(mode_for("MBZUAI/medix-rl-data")) is None
