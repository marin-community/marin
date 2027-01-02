# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re

import pytest
from finestore.rl.licenses import LicenseClass
from taskcompendium.models import ScriptGrader, Source
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets import rustevo2
from experiments.post_training.task_curation.datasets.rustevo2_grade import candidate_code, combined_source
from experiments.post_training.task_curation.tests.conversion import fixture_context


def _context():
    return fixture_context(rustevo2.source().config)


def _task(result) -> object:
    assert isinstance(result, NormalizedTask) and not isinstance(result, ImportRejection)
    return result.task


def _row(**overrides) -> RawRow:
    data = {
        "task_idx": 1,
        "query": "Determine whether the C string is empty.",
        "function_signature": "fn is_c_string_empty(c_str: &std::ffi::CStr) -> bool",
        "code": "fn is_c_string_empty(c_str: &std::ffi::CStr) -> bool {\n    c_str.is_empty()\n}",
        "test_program": (
            "#[cfg(test)]\nmod tests {\n    use super::is_c_string_empty;\n\n    #[test]\n"
            '    fn empty() {\n        assert!(is_c_string_empty(c""));\n    }\n}'
        ),
        "api": {
            "crate": None,
            "name": "is_empty",
            "module": "core::ffi::c_str",
            "signature": "pub const fn is_empty(&self) -> bool",
            "documentation": "",
            "source_code": "pub const fn is_empty(&self) -> bool",
            "from_version": "1.70.0",
            "to_version": "1.71.0",
            "change_type": "stabilized",
        },
        **overrides,
    }
    return RawRow("rustevo2-1", Source(dataset="fixture", revision="pin", row="1", importer_revision="1"), data)


def test_conversion_carries_the_row_toolchain_and_test_program():
    task = _task(rustevo2.convert(_row(), _context()))
    assert not isinstance(task, ImportRejection)
    prompt = task.context.events[0].content
    assert "Determine whether the C string is empty." in prompt
    assert "fn is_c_string_empty(c_str: &std::ffi::CStr) -> bool" in prompt
    assert "core::ffi::c_str" in prompt
    assert "c_str.is_empty()" not in prompt
    assert task.tags[0] == "eval"
    assert task.labels["toolchain"] == "1.71.0"
    assert isinstance(task.grader, ScriptGrader)


def test_a_third_party_crate_row_is_rejected_as_unsupported():
    api = dict(_row().data["api"])
    api.update({"crate": "tokio", "to_version": "1.43.0"})
    rejection = rustevo2.convert(_row(api=api), _context())
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "crate_environment_not_reproducible"


def test_empty_test_program_and_unknown_toolchain_are_source_defects():
    empty = rustevo2.convert(_row(test_program=""), _context())
    assert isinstance(empty, ImportRejection) and empty.reason == "missing_test_program"
    api = dict(_row().data["api"])
    api["to_version"] = "1.60.0"
    rejection = rustevo2.convert(_row(api=api), _context())
    assert isinstance(rejection, ImportRejection) and rejection.reason == "unknown_toolchain"


def test_a_row_without_aligned_api_docs_is_a_source_defect():
    rejection = rustevo2.convert(_row(api=None), _context())
    assert isinstance(rejection, ImportRejection) and rejection.reason == "missing_api_docs"


def test_reference_solution_replays_the_released_program():
    task = _task(rustevo2.convert(_row(), _context()))
    reply = rustevo2.reference_solution(task)
    assert reply is not None
    assert "c_str.is_empty()" in reply.event.content


def test_declared_source_is_an_evaluation_benchmark():
    source = rustevo2.source()
    assert source.intended_use == IntendedUse.EVAL
    assert source.info.id == "SYSUSELab:RustEvo2"
    declaration = source.declaration
    assert declaration.is_benchmark
    assert declaration.type == "eval"
    assert source.info.license_receipt is not None
    assert source.info.license_receipt.classification is LicenseClass.PERMISSIVE
    # A model-generated receipt that names no model waits on the model record.
    with pytest.raises(ValueError, match="blocks ingest"):
        source.require_license()


def test_the_grader_image_installs_exactly_the_declared_toolchains():
    installed = re.search(r"rustup toolchain install ([0-9. ]+) --profile minimal", rustevo2.DOCKERFILE)
    assert installed is not None
    assert tuple(installed.group(1).split()) == rustevo2.TOOLCHAINS


def test_a_reference_with_a_code_placeholder_or_a_windows_module_is_rejected():
    placeholder = rustevo2.convert(_row(code="fn is_c_string_empty(_c: &CStr) -> bool {\n    CODE\n}"), _context())
    assert isinstance(placeholder, ImportRejection) and placeholder.reason == "placeholder_reference"
    windows_code = (
        "fn is_c_string_empty(_c: &CStr) -> bool {\n    let _ = std::os::windows::fs::symlink_file;\n    true\n}"
    )
    windows = rustevo2.convert(_row(code=windows_code), _context())
    assert isinstance(windows, ImportRejection) and windows.reason == "platform_specific_reference"


def test_a_reference_that_imports_one_name_twice_is_a_source_defect():
    double = _row(
        code="use std::ptr::NonNull;\nuse core::ptr::NonNull;\n\nfn is_c_string_empty(_c: &CStr) -> bool {\n    true\n}"
    )
    rejection = rustevo2.convert(double, _context())
    assert isinstance(rejection, ImportRejection) and rejection.reason == "duplicate_reference_import"
    single = _row(
        code="use std::ffi::CStr;\nuse std::fmt::Debug;\n\nfn is_c_string_empty(c: &CStr) -> bool {\n    c.is_empty()\n}"
    )
    assert not isinstance(rustevo2.convert(single, _context()), ImportRejection)


def test_a_test_program_that_redefines_the_solution_is_a_source_defect():
    duplicated = _row(test_program="fn is_c_string_empty(c: &std::ffi::CStr) -> bool { c.is_empty() }")
    rejection = rustevo2.convert(duplicated, _context())
    assert isinstance(rejection, ImportRejection) and rejection.reason == "test_redefines_solution"


def test_a_reference_that_repeats_an_import_is_collapsed():
    code = "use std::ffi::CStr;\nuse std::ffi::CStr;\n\nfn is_c_string_empty(c: &CStr) -> bool {\n    c.is_empty()\n}"
    test = (
        "#[cfg(test)]\nmod tests {\n    use super::*;\n    use std::ffi::CStr;\n\n    #[test]\n"
        '    fn e() {\n        assert!(is_c_string_empty(CStr::from_bytes_with_nul(b"\\0").unwrap()));\n    }\n}'
    )
    joined = combined_source(code + "\n", test)
    assert joined.count("use std::ffi::CStr;") == 2  # once in the reference, once inside the test module
    assert joined.count("use super::*;") == 1


def test_grade_script_joins_the_reply_with_the_row_test_program():
    answer = (
        "Here is the function.\n\n```rust\nfn is_c_string_empty(c: &std::ffi::CStr) -> bool {\n"
        "    c.is_empty()\n}\n```"
    )
    code = candidate_code(answer)
    assert code.startswith("fn is_c_string_empty")
    wrapped = combined_source(code, "#[test]\nfn empty() {\n    assert!(true);\n}")
    assert wrapped.startswith("fn is_c_string_empty")
    assert "#[cfg(test)]\nmod tests {\n    use super::*;" in wrapped
    already_wrapped = combined_source(code, "#[cfg(test)]\nmod tests {\n    #[test]\n    fn empty() {}\n}")
    assert already_wrapped.count("#[cfg(test)]") == 1
