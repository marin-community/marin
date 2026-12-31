# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the language-gap SFT converters and their registry rows."""

import json

import pytest
from marin.datakit.chat_normalize import _normalize_chat_record
from marin.datakit.download import (
    codefeedback_instruction,
    csharp_code_review,
    ling_coder_sft,
    magicoder_oss_instruct,
    magicoder_rust,
    matlab_questions_answers,
    mceval_asm,
    mceval_instruct,
    rust_coder,
    sonar_dsp_instructions,
    strandset_rust,
)
from marin.datakit.sft_sources import all_sft_sources


def _normalized(doc: dict) -> dict:
    return _normalize_chat_record(doc, "messages", "id")


def _texts(doc: dict) -> list[str]:
    return [block["text"] for message in _normalized(doc)["messages"] for block in message["content"]]


@pytest.mark.parametrize(
    ("source", "module"),
    [
        ("strandset-rust", strandset_rust),
        ("ling-coder-sft-r-julia", ling_coder_sft),
        ("magicoder-oss-instruct", magicoder_oss_instruct),
        ("magicoder-oss-instruct-rust", magicoder_rust),
        ("mceval-instruct", mceval_instruct),
        ("codefeedback-filtered-instruction", codefeedback_instruction),
        ("rust-coder", rust_coder),
        ("mceval-asm", mceval_asm),
        ("csharp-code-review", csharp_code_review),
        ("matlab-questions-answers", matlab_questions_answers),
        ("sonar-dsp-instructions", sonar_dsp_instructions),
    ],
)
def test_registered_source_uses_its_module_download(source, module):
    processed = all_sft_sources()[source].chat_steps[0]
    [download] = processed.deps
    assert download.hash_attrs["hf_dataset_id"] == module.HF_DATASET_ID
    assert download.hash_attrs["revision"] == module.HF_REVISION


def test_strandset_renders_category_context_and_structured_answer():
    row = {
        "crate_name": "ratatui-macros",
        "task_category": "bug_detection",
        "input_data": "{'buggy_code': 'constraints![ == 1; 4]', 'code_context': 'use ratatui_macros::constraints;'}",
        "output_data": json.dumps(
            {"fixed_code": "constraints![ == 1; 4,]", "bug_description": "The macro needs a trailing comma."}
        ),
        "test": "",
    }

    [doc] = strandset_rust.row_to_chat_doc(row)

    prompt, answer = _texts(doc)
    assert prompt.startswith("Rust task: bug detection.")
    assert "```rust\nconstraints![ == 1; 4]\n```" in prompt
    assert "use ratatui_macros::constraints;" in prompt
    assert "Fixed code:" in answer
    assert "The macro needs a trailing comma." in answer


def test_strandset_drops_unparsable_structured_fields():
    row = {
        "task_category": "code_generation",
        "input_data": "not a record",
        "output_data": "{}",
        "test": "",
    }

    assert strandset_rust.row_to_chat_doc(row) == []


def test_magicoder_keeps_the_language_and_seed_context():
    row = {"lang": "rust", "seed": "fn main() {}", "problem": "Add two numbers.", "solution": "fn add() {}"}

    [doc] = magicoder_oss_instruct.row_to_chat_doc(row)

    prompt, answer = _texts(doc)
    assert prompt == "Add two numbers.\n\nCode context:\n```rust\nfn main() {}\n```"
    assert answer == "fn add() {}"


def test_magicoder_rust_passes_recorded_chatml_turns_through():
    row = {
        "messages": [
            {"role": "system", "content": "You solve Rust problems."},
            {"role": "user", "content": "Write a module."},
            {"role": "assistant", "content": "mod engine {}"},
        ]
    }

    [doc] = magicoder_rust.row_to_chat_doc(row)

    assert _texts(doc) == ["You solve Rust problems.", "Write a module.", "mod engine {}"]


def test_ling_coder_maps_human_turns_to_user_messages():
    row = {
        "messages": [
            {"role": "HUMAN", "content": "Plot a histogram in R."},
            {"role": "ASSISTANT", "content": "hist(x)"},
        ],
        "languages": ["R"],
    }

    [doc] = ling_coder_sft.row_to_chat_doc(row)

    assert _texts(doc) == ["Plot a histogram in R.", "hist(x)"]


def test_mceval_instruct_reads_the_single_json_array(tmp_path):
    payload = tmp_path / "McEval-Instruct.json"
    payload.write_text(
        json.dumps(
            [
                {"instruction": "Write a Fortran loop.", "output": "do i = 1, 10", "language": "FORTRAN"},
                {"instruction": "Write a Julia loop.", "output": "for i in 1:10", "language": "Julia"},
            ]
        )
    )

    assert [row["language"] for row in mceval_instruct.read_records(str(payload))] == ["FORTRAN", "Julia"]


def test_mceval_instruct_drops_records_without_an_answer():
    assert mceval_instruct.row_to_chat_doc({"instruction": "Write code.", "output": "  ", "language": "R"}) == []


def test_mceval_asm_emits_one_conversation_per_recorded_target():
    row = {
        "task_name": "C_1",
        "source_code": 'char *hello(void) { return "hi"; }',
        "x86": "\tlea rax, [rip + .L.str]",
        "arm_linux": "adrp x0, .L.str",
        "riscv": "lui a0, %hi(.L.str)",
        "arm_apple": "",
    }

    documents = mceval_asm.row_to_chat_docs(row)

    prompts = [_texts(doc)[0] for doc in documents]
    assert len(documents) == 3
    assert "x86-64 assembly in Intel syntax" in prompts[0]
    assert "AArch64 assembly for Linux" in prompts[1]
    assert "RISC-V assembly" in prompts[2]


def test_mceval_asm_drops_rows_without_source_code():
    assert mceval_asm.row_to_chat_docs({"x86": "nop"}) == []


def test_codefeedback_drops_empty_answers():
    assert codefeedback_instruction.row_to_chat_doc({"query": "Write a loop.", "answer": ""}) == []


def test_rust_coder_fences_the_snippet_and_keeps_the_explanation():
    row = {"instruction": "Explain lifetimes.", "code": "fn f<'a>(x: &'a str) {}", "explanation": "Borrowed data."}

    [doc] = rust_coder.row_to_chat_doc(row)

    assert _texts(doc) == ["Explain lifetimes.", "```rust\nfn f<'a>(x: &'a str) {}\n```\n\nBorrowed data."]


def test_csharp_review_keeps_the_recorded_system_and_user_turns():
    row = {
        "messages": [
            {"role": "system", "content": "You review C# code."},
            {"role": "user", "content": "Review this file."},
            {"role": "assistant", "content": "No defect is demonstrated."},
        ],
        "metadata": {"polarity": "neg"},
    }

    [doc] = csharp_code_review.row_to_chat_doc(row)

    assert _texts(doc) == ["You review C# code.", "Review this file.", "No defect is demonstrated."]


def test_matlab_questions_answers_keeps_question_and_answer():
    [doc] = matlab_questions_answers.row_to_chat_doc({"question": "Compute entropy?", "answer": "entropy(x)"})

    assert _texts(doc) == ["Compute entropy?", "entropy(x)"]


def test_sonar_drops_answers_without_matlab_code():
    row = {"enhanced_prompt": "Optimize this script.", "enhanced_completion": "```python\nprint(1)\n```"}

    assert sonar_dsp_instructions.row_to_chat_doc(row) == []


def test_sonar_keeps_matlab_answers():
    row = {"enhanced_prompt": "Beamform the array.", "enhanced_completion": "```matlab\nbeamform(x)\n```"}

    [doc] = sonar_dsp_instructions.row_to_chat_doc(row)

    assert _texts(doc) == ["Beamform the array.", "```matlab\nbeamform(x)\n```"]
