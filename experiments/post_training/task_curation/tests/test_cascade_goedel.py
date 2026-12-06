# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for Cascade-2 and Goedel-Lean converters."""

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets.cascade.tasks import convert as convert_cascade
from experiments.post_training.task_curation.datasets.lean.goedel import convert_goedel


def _context() -> ConversionContext:
    return ConversionContext(
        {}, EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")
    )


@pytest.mark.parametrize(
    ("agent_name", "expected_reason"),
    [
        ("instruction_following_simple_agent", "grader_package_license_f2"),
        ("swe_agents_train", "swe_workspace_reconstruction_required"),
        ("workplace_assistant_simple_agent", "workplace_live_provider_required"),
    ],
)
def test_cascade_rejects_unsupported_agents_with_typed_reasons(agent_name: str, expected_reason: str):
    row = RawRow(
        "cascade-row",
        Source(dataset="fixture", revision="pin", row="0", importer_revision="1"),
        {"agent_ref": {"name": agent_name}},
    )
    result = convert_cascade(row, _context())
    assert isinstance(result, ImportRejection)
    assert expected_reason in result.reason


def test_goedel_converts_lean4_block_and_rejects_missing_theorem():
    valid = RawRow(
        "goedel-valid",
        Source(dataset="fixture", revision="pin", row="0", importer_revision="1"),
        {
            "subset": "lean4_completion",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Complete the proof:\n"
                        "```lean4\n"
                        "import Mathlib\n\n"
                        "theorem demo_add (n : Nat) : n + 0 = n := by\n"
                        "  sorry\n"
                        "```\n"
                    ),
                },
                {"role": "assistant", "content": "```lean4\n  simp\n```"},
            ],
        },
    )
    converted = convert_goedel(valid, _context())
    assert isinstance(converted, TaskSpec)

    missing_block = RawRow(
        "goedel-missing",
        Source(dataset="fixture", revision="pin", row="1", importer_revision="1"),
        {
            "subset": "lean4_revision",
            "messages": [{"role": "user", "content": "No fenced Lean block here."}],
        },
    )
    rejected = convert_goedel(missing_block, _context())
    assert isinstance(rejected, ImportRejection)
    assert "missing_lean_block" in rejected.reason
