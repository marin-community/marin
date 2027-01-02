# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements, Source, TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets.cascade.tasks import IF_RL_SUBSET
from experiments.post_training.task_curation.datasets.cascade.tasks import convert as convert_cascade
from experiments.post_training.task_curation.datasets.lean.goedel import convert_goedel


def _context() -> ConversionContext:
    return ConversionContext(
        {}, EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")
    )


@pytest.mark.parametrize(
    ("agent_name", "expected_reason"),
    [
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
    # The rejection is typed before the subset is consulted, so the fixture names the IF-RL subset.
    result = convert_cascade(row, _context(), subset=IF_RL_SUBSET)
    assert isinstance(result, ImportRejection)
    assert result.reason == expected_reason


def test_goedel_converts_a_fenced_lean4_block_into_a_prompt_with_balanced_fences():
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
                        "Before producing the Lean 4 code, provide a proof plan.\n"
                    ),
                },
                {"role": "assistant", "content": "```lean4\n  simp\n```"},
            ],
        },
    )
    converted = convert_goedel(valid, _context())
    assert isinstance(converted, TaskSpec)
    event = converted.context.events[0]
    assert isinstance(event, TextMessage)
    assert "Complete the proof:" in event.content
    assert "Before producing the Lean 4 code, provide a proof plan." in event.content
    assert event.content.split("```lean4", 1)[0].count("```") == 0


def test_goedel_rejects_rows_without_a_fenced_lean_block():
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
    assert rejected.reason == "missing_lean_block"
