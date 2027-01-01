# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for the PrincetonPLI/Goedel-Prover-V3-train converter."""

import json

from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.models import AnswerType, EnvironmentRequirements, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    EVAL_OVERLAP,
    convert_goedel_prover_v3,
    convert_goedel_prover_v3_agentic,
    extract_golden_main_lean,
    sources,
)
from experiments.post_training.task_curation.datasets.lean.goedel_qc_repair import (
    CONTEXT_ONLY,
    EXCLUSIONS,
    FULL_FRAGMENT,
    REPAIRS,
    context_lines,
    legacy_row_id,
    repair_prefix,
)
from experiments.post_training.task_curation.datasets.lean.workspace import (
    LEAN_DAYTONA_CPUS,
    LEAN_DAYTONA_STORAGE_MB,
    LEAN_KERNEL_IMAGE,
    MAIN_LEAN_PATH,
    MAIN_LEAN_RESOURCE,
    sorry_workspace_proof,
)


def _context() -> ConversionContext:
    return ConversionContext(
        {}, EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")
    )


def _row(messages: list[dict], *, key: str = "numina/demo", row_id: str = "gpv3-row") -> RawRow:
    return RawRow(
        row_id,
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


def _valid_messages() -> list[dict]:
    return [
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


def test_extracts_numbered_main_lean_and_strips_trailing_shell_output():
    result = convert_goedel_prover_v3(_row(_valid_messages()), _context())
    assert isinstance(result, TaskSpec)
    assert "theorem problem_42" in result.context.events[0].content
    assert "leanprover/lean4" not in result.context.events[0].content


def test_agentic_converter_builds_workspace_task_sized_for_daytona():
    result = convert_goedel_prover_v3_agentic(_row(_valid_messages()), ConversionContext({}, None))
    assert isinstance(result, TaskSpec)
    assert result.answer_type == AnswerType.FILE
    assert result.output_paths == (MAIN_LEAN_PATH,)
    assert "agentic" in result.tags
    assert result.environment_requirements.docker_image == LEAN_KERNEL_IMAGE
    assert result.environment_requirements.cpus == LEAN_DAYTONA_CPUS
    assert result.environment_requirements.storage_mb == LEAN_DAYTONA_STORAGE_MB
    assert result.environment_requirements.network == NetworkPolicy.DENY
    assert result.environment_requirements.working_directory == "/work"
    assert [tool.name for tool in result.interaction_tools] == ["bash"]
    assert "bash" in result.tool_bindings
    worker_main = next(res for res in result.resources.worker if res.path == MAIN_LEAN_RESOURCE)
    main_text = resource_bytes(worker_main).decode()
    assert "import Mathlib" in main_text
    assert "theorem problem_42 (n : Nat) : n + 0 = n := by\n  sorry" in main_text
    assert "problem_42" in result.context.events[0].content
    # Negative control writes the initial sorry file to /work/Main.lean.
    negative = sorry_workspace_proof(result)
    assert MAIN_LEAN_PATH in negative.files
    assert b"sorry" in negative.files[MAIN_LEAN_PATH]


def test_agentic_converter_excludes_qc_rejected_rows_and_repairs_headerless_rows():
    excluded = convert_goedel_prover_v3_agentic(
        _row(_valid_messages(), row_id=next(iter(EXCLUSIONS))), ConversionContext({}, None)
    )
    assert isinstance(excluded, ImportRejection)
    assert excluded.reason == "qc_excluded_reference"

    # Also matches via source metadata when process_rows supplies a hashed row.id.
    hashed_excluded_row = RawRow(
        "goedel-prover-v3-agentic-iter1-deadbeef",
        Source(dataset="PrincetonPLI/Goedel-Prover-V3-train", revision="pin", row="35", importer_revision="1"),
        _row(_valid_messages()).data,
    )
    hashed_excluded = convert_goedel_prover_v3_agentic(hashed_excluded_row, ConversionContext({}, None))
    assert isinstance(hashed_excluded, ImportRejection)
    assert hashed_excluded.reason == "qc_excluded_reference"

    headerless_messages = [
        {"role": "user", "content": "The protected declaration is goal. Its statement must match."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": {"command": "cat Main.lean"}},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": json.dumps(
                {
                    "returncode": 0,
                    "output": (
                        "open Real\ndef broken := 1\nopen scoped Topology in\n"
                        "theorem goal (x : Nat) : x = x := by\n  sorry\n"
                    ),
                }
            ),
        },
    ]
    context_repair_id = next(tid for tid, rung in REPAIRS.items() if rung == CONTEXT_ONLY)
    repaired = convert_goedel_prover_v3_agentic(
        _row(headerless_messages, row_id=context_repair_id), ConversionContext({}, None)
    )
    assert isinstance(repaired, TaskSpec)
    worker_main = next(res for res in repaired.resources.worker if res.path == MAIN_LEAN_RESOURCE)
    main_text = resource_bytes(worker_main).decode()
    assert main_text.startswith("import Mathlib")
    assert "def broken" not in main_text
    assert "open scoped Topology in" in main_text


def test_context_lines_and_repair_prefix():
    prefix = "open Complex Metric\nlemma helper : 1 = 1 := rfl\nopen scoped Topology in"
    assert context_lines(prefix) == ["open Complex Metric", "open scoped Topology in"]
    assert repair_prefix(prefix, FULL_FRAGMENT).startswith("import Mathlib\n\nopen Complex Metric")
    assert "lemma helper" not in repair_prefix(prefix, CONTEXT_ONLY)


def test_extract_golden_main_lean_returns_last_sorry_free_heredoc():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": {
                            "command": "cat <<'EOF' > Main.lean\nimport Mathlib\ntheorem t : True := by sorry\nEOF"
                        },
                    },
                }
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": {
                            "command": "cat > Main.lean << 'EOF'\nimport Mathlib\ntheorem t : True := by trivial\nEOF"
                        },
                    },
                }
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c3",
                    "type": "function",
                    "function": {"name": "bash", "arguments": {"command": "lean -j1 Main.lean"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c3", "content": json.dumps({"returncode": 0, "output": ""})},
    ]
    golden = extract_golden_main_lean(messages)
    assert golden == "import Mathlib\ntheorem t : True := by trivial"


def test_sources_label_single_reply_and_register_agentic():
    registered = {src.config.name: src for src in sources()}
    for iteration in ("iter1", "iter2"):
        single = registered[f"goedel-prover-v3-{iteration}"]
        assert "single-reply" in single.info.tags
        assert "non-agentic" in single.info.tags
        assert "agentic" not in single.info.tags
        assert single.info.id == f"PrincetonPLI:Goedel-Prover-V3-train/{iteration}"

        agentic = registered[f"goedel-prover-v3-agentic-{iteration}"]
        assert "agentic" in agentic.info.tags
        assert "compiler" in agentic.info.tags
        assert agentic.info.id == f"PrincetonPLI:Goedel-Prover-V3-train/{iteration}@agentic"


def test_legacy_row_id_reads_the_numeric_suffix_of_the_source_locator():
    for iteration, index in (("iter1", "35"), ("iter2", "1733")):
        row = RawRow(
            f"goedel-prover-v3-agentic-{iteration}-deadbeef",
            Source(
                dataset="PrincetonPLI/Goedel-Prover-V3-train",
                revision="pin",
                row=f"{iteration}/train.parquet:{index}",
                importer_revision="1",
            ),
            {"segment": 0},
        )
        assert legacy_row_id(row) == f"goedel-{iteration}-{index}"

    # The process_rows locator drives the QC exclusion of the known broken reference.
    excluded_row = RawRow(
        "goedel-prover-v3-agentic-iter1-deadbeef",
        Source(
            dataset="PrincetonPLI/Goedel-Prover-V3-train",
            revision="pin",
            row="iter1/train.parquet:35",
            importer_revision="1",
        ),
        {"segment": 0},
    )
    assert "goedel-iter1-35" in EXCLUSIONS
    assert legacy_row_id(excluded_row) == "goedel-iter1-35"
    rejected = convert_goedel_prover_v3_agentic(excluded_row, ConversionContext({}, None))
    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == "qc_excluded_reference"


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
