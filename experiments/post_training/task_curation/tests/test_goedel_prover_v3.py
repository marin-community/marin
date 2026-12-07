# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for the PrincetonPLI/Goedel-Prover-V3-train converter."""

import json

from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    convert_goedel_prover_v3,
    sources,
)


def _context() -> ConversionContext:
    return ConversionContext(
        {}, EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")
    )


def _row(messages: list[dict], *, segment: int = 0) -> RawRow:
    return RawRow(
        "gpv3-row",
        Source(dataset="PrincetonPLI/Goedel-Prover-V3-train", revision="pin", row="0", importer_revision="1"),
        {
            "task_id": "t-demo",
            "key": "numina/demo",
            "task_source": "numina",
            "kind": "statement",
            "run": "iter2-flash1017",
            "group_id": "g-demo",
            "segment": segment,
            "messages": messages,
        },
    )


def test_extracts_numbered_main_lean_and_strips_trailing_shell_output():
    messages = [
        {"role": "system", "content": "Lean 4 assistant"},
        {
            "role": "user",
            "content": (
                "Please solve this Lean theorem-proving task: Replace the sorry in Main.lean with a complete proof.\n"
                "The protected declaration is problem_42. Its statement must match the trusted challenge."
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": {"command": "cd /work && ls -la && nl -ba Main.lean && cat lean-toolchain"},
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": json.dumps(
                {
                    "returncode": 0,
                    "output": (
                        "total 8\n"
                        "-rw-r--r-- 1 user group 120 Main.lean\n"
                        "     1\timport Mathlib\n"
                        "     2\topen Real\n"
                        "     3\t\n"
                        "     4\ttheorem problem_42 (n : Nat) : n + 0 = n := by\n"
                        "     5\t  sorry\n"
                        "leanprover/lean4:v4.34.0\n"
                    ),
                }
            ),
        },
    ]
    result = convert_goedel_prover_v3(_row(messages), _context())
    assert isinstance(result, TaskSpec)
    assert "theorem problem_42" in result.context.events[0].content
    assert "leanprover/lean4" not in result.context.events[0].content


def test_rejects_post_edit_main_lean_and_continuation_segments():
    post_edit = [
        {
            "role": "user",
            "content": "The protected declaration is problem_42. Its statement must match.",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-write",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": {"command": "cat <<'EOF' > Main.lean\nimport Mathlib\nEOF"},
                    },
                },
                {
                    "id": "call-read",
                    "type": "function",
                    "function": {"name": "bash", "arguments": {"command": "cat Main.lean"}},
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-read",
            "content": json.dumps({"output": "import Mathlib\ntheorem problem_42 : True := by sorry\n"}),
        },
    ]
    rejected_write = convert_goedel_prover_v3(_row(post_edit), _context())
    assert isinstance(rejected_write, ImportRejection)
    assert rejected_write.reason == "missing_main_lean"

    rejected_seg = convert_goedel_prover_v3(_row(post_edit, segment=1), _context())
    assert isinstance(rejected_seg, ImportRejection)
    assert rejected_seg.reason == "continuation_segment"


def test_sources_declare_iter1_and_iter2_ids_with_cc_by_sa_tag():
    declared = {source.info.id: source for source in sources()}
    assert set(declared) == {
        "PrincetonPLI:Goedel-Prover-V3-train/iter1",
        "PrincetonPLI:Goedel-Prover-V3-train/iter2",
    }
    for source in declared.values():
        assert "license:cc-by-sa-4.0" in source.info.tags
