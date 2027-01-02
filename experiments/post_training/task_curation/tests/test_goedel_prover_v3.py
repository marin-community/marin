# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for the PrincetonPLI/Goedel-Prover-V3-train converter."""

import json

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    EVAL_OVERLAP,
    convert_goedel_prover_v3,
)


def _context() -> ConversionContext:
    return ConversionContext(
        {}, EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")
    )


def _row(messages: list[dict], *, key: str = "numina/demo") -> RawRow:
    return RawRow(
        "gpv3-row",
        Source(dataset="PrincetonPLI/Goedel-Prover-V3-train", revision="pin", row="0", importer_revision="1"),
        {
            "task_id": "t-demo",
            "key": key,
            "task_source": "numina",
            "kind": "statement",
            "run": "iter2-flash1017",
            "group_id": "g-demo",
            "segment": 0,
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
                        "-rw-r--r-- 1 user group 81 Nov  3 22:23 Main.lean\n"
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


def test_rejects_post_edit_main_lean():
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


def test_rejects_rows_that_state_a_frozen_eval_problem():
    rejected = convert_goedel_prover_v3(_row([], key=min(EVAL_OVERLAP)), _context())
    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == "eval_overlap"


NAMESPACED_FILE = (
    "import Mathlib\n\nnamespace Demo\n\ntheorem problem_42 (n : Nat) : n + 0 = n := by\n  sorry\n\nend Demo\n"
)

TWO_NAMESPACES_FILE = (
    "import Mathlib\n\n"
    "namespace Demo\n\ntheorem problem_42 (n : Nat) : n + 0 = n := by\n  sorry\n\nend Demo\n\n"
    "namespace Other\n\ntheorem problem_42 (n : Nat) : n * 1 = n := by\n  sorry\n\nend Other\n"
)
"""The prompt's target first, a declaration with the same last components in another namespace second."""


def _read(command: str, output: dict, target: str = "Demo.problem_42") -> list[dict]:
    return [
        {"role": "user", "content": f"The protected declaration is {target}. Its statement must match."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call-1", "type": "function", "function": {"name": "bash", "arguments": {"command": command}}}
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": json.dumps(output)},
    ]


def _listing(text: str) -> str:
    return f"total 8\n-rw-r--r-- 1 user group {len(text.encode())} Nov  3 22:23 Main.lean\n"


def _numbered(text: str) -> str:
    return "".join(f"{number:6d}\t{line}\n" for number, line in enumerate(text.splitlines(), 1))


def test_a_target_inside_a_namespace_is_frozen_by_its_full_name():
    output = {"output": _listing(NAMESPACED_FILE) + _numbered(NAMESPACED_FILE)}
    result = convert_goedel_prover_v3(_row(_read("cd /work && ls -la && nl -ba Main.lean", output)), _context())
    assert isinstance(result, TaskSpec)
    config = next(item for item in result.resources.verifier if item.path == "config.json")
    assert json.loads(resource_bytes(config))["target"] == "Demo.problem_42"


def test_a_target_is_frozen_in_the_namespace_that_completes_its_name():
    output = {"output": _listing(TWO_NAMESPACES_FILE) + _numbered(TWO_NAMESPACES_FILE)}
    result = convert_goedel_prover_v3(_row(_read("cd /work && ls -la && nl -ba Main.lean", output)), _context())
    assert isinstance(result, TaskSpec)
    config = next(item for item in result.resources.verifier if item.path == "config.json")
    contract = json.loads(resource_bytes(config))
    assert contract["target"] == "Demo.problem_42"
    assert "n + 0 = n" in contract["statement"]
    assert "n * 1 = n" not in contract["statement"]
    assert contract["prefix"].rstrip().endswith("namespace Demo")


def test_a_plain_read_at_the_end_of_a_listing_is_the_whole_file():
    output = {"output": _listing(NAMESPACED_FILE) + "--- Main.lean ---\n" + NAMESPACED_FILE}
    command = "cd /work && ls -la && echo '--- Main.lean ---' && cat Main.lean"
    assert isinstance(convert_goedel_prover_v3(_row(_read(command, output)), _context()), TaskSpec)


LONG_FILE = "import Mathlib\n\ntheorem problem_42 (n : Nat) : n + 0 = n := by\n  sorry\n" + "".join(
    f"\ntheorem helper_{i} : True := trivial\n" for i in range(300)
)
"""A file whose target sits first, so every partial view below still shows the declaration."""


@pytest.mark.parametrize(
    ("command", "output"),
    [
        (
            "cd /work && ls -la && nl -ba Main.lean | sed -n '1,120p'",
            {"output": _listing(LONG_FILE) + _numbered("\n".join(LONG_FILE.splitlines()[:120]) + "\n")},
        ),
        ("cd /work && cat Main.lean | head -200", {"output": "\n".join(LONG_FILE.splitlines()[:200]) + "\n"}),
        (
            "cd /work && nl -ba Main.lean",
            {"output": _numbered(LONG_FILE)[:4000] + "\n[output truncated at 4000 bytes]\n"},
        ),
        (
            "cd /work && nl -ba Main.lean",
            {"output_head": _numbered(LONG_FILE)[:2000], "output_tail": "", "elided_chars": 9},
        ),
        ("cd /work && ls -la && sed -n '1,400p' Main.lean", {"output": _listing(LONG_FILE) + LONG_FILE}),
    ],
    ids=["numbered_first_lines", "head_pipe", "truncated_output", "head_and_tail", "sed_view"],
)
def test_a_read_that_may_show_only_part_of_the_file_is_not_used(command, output):
    assert "theorem problem_42" in json.dumps(output)
    result = convert_goedel_prover_v3(_row(_read(command, output, target="problem_42")), _context())
    assert isinstance(result, ImportRejection)
    assert result.reason == "missing_main_lean"
