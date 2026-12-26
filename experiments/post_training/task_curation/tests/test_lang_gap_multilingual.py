# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from finestore.rl.licenses import LicenseClass
from taskcompendium.models import ScriptGrader, Source
from taskcompendium.pipeline.models import ImportRejection, NormalizedTask, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.lang_gap import multilingual
from experiments.post_training.task_curation.datasets.lang_gap.multilingual import (
    GRAMMARS,
    convert_mceval,
    convert_multipl_e,
    mceval_reference,
    sources,
)
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task

MULTIPL_E_PERL = "nuprl:MultiPL-E/Perl"
MCEVAL_PERL = "Multilingual-Multimodal-NLP:McEval/Perl"
MCEVAL_RUST = "Multilingual-Multimodal-NLP:McEval/Rust"
MCEVAL_FORTRAN = "Multilingual-Multimodal-NLP:McEval/Fortran"


def _source(source_id: str):
    return next(source for source in sources() if source.info.id == source_id)


def _text(task, path: str) -> str:
    resource = next(resource for resource in task.resources.verifier if resource.path == path)
    return resource_bytes(resource).decode()


def _row(data: dict) -> RawRow:
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def _multipl_e_row(**overrides) -> dict:
    data = {
        "prompt": "sub has_close_elements {\n    my ($numbers, $threshold) = @_;\n",
        "tests": "use Test::Deep;\nif(eq_deeply(has_close_elements([1.0], 0.5), 1)) { print 'ok'; }\n",
        "language": "pl",
        "name": "HumanEval/0",
        "prompt_terminology": "docstring",
        "stop_tokens": ["\n\n"],
    }
    data.update(overrides)
    return data


def _mceval_row(**overrides) -> dict:
    data = {
        "task_id": "Perl/1",
        "prompt": "sub count_pairs {\n",
        "test": "die 'Test failed!' unless count_pairs([1, 2]) == 1;\n",
        "canonical_solution": "    return 1;\n",
        "entry_point": "count_pairs",
        "signature": "sub count_pairs ($@)",
        "level": "interview",
    }
    data.update(overrides)
    return data


def test_every_declared_language_is_an_eval_benchmark_at_one_pinned_revision():
    declared = sources()
    assert len(declared) == sum(grammar.multipl_e is not None for grammar in GRAMMARS) + sum(
        grammar.mceval is not None for grammar in GRAMMARS
    )
    assert len({source.info.id for source in declared}) == len(declared)
    for source in declared:
        assert source.intended_use.value == "eval"
        assert {"eval", "benchmark"} <= set(source.info.tags)
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (source.dataset.name, source.dataset.revision)
        assert receipt.classification is LicenseClass.PERMISSIVE
        assert receipt.evidence[0].url.endswith(f"/blob/{source.dataset.revision}/README.md")


def test_multipl_e_task_continues_the_pinned_prefix_with_its_own_harness():
    task = converted_task(_source(MULTIPL_E_PERL).config, _multipl_e_row())

    assert task.tags == ("eval", "code", "perl", "multipl-e")
    assert task.labels == {"native_name": "HumanEval/0", "native_language": "pl"}
    instruction = task.context.events[0].content
    assert instruction.startswith(_multipl_e_row()["prompt"])
    assert "Reply with only the lines that continue it" in instruction
    assert isinstance(task.grader, ScriptGrader)
    assert task.grader.argv == ("sh", "/tests/grade.sh")
    assert task.grader.answer_path == "/app/answer.txt"
    assert task.grader.placement.environment.docker_image == multilingual.PERL_IMAGE
    assert _text(task, "pre.txt") == _multipl_e_row()["prompt"]
    assert _text(task, "lang.txt") == "perl"
    assert json.loads(_text(task, "config.json")) == {"language": "Perl", "toolchain": "perl"}


def test_multipl_e_perl_harness_rewrite_is_recorded_with_the_reply():
    converted = convert_row(_source(MULTIPL_E_PERL).config, _multipl_e_row())

    assert isinstance(converted, NormalizedTask)
    (change,) = converted.changes
    assert change.field == "grader.harness"
    post = _text(converted.task, "post.txt")
    assert "use Test::More;" in post
    assert "is_deeply(has_close_elements([1.0], 0.5), 1)" in post
    assert "Test::Deep" not in post
    assert post.rstrip().endswith("done_testing();")


def test_multipl_e_routes_each_language_to_its_own_toolchain_and_image():
    row = _multipl_e_row(tests="assert(f(1) == 1)\n", language="swift")
    task = converted_task(_source("nuprl:MultiPL-E/Swift").config, row)

    assert task.tags[2] == "swift"
    assert _text(task, "lang.txt") == "swift"
    assert task.grader.placement.environment.docker_image == multilingual.SWIFT_IMAGE


@pytest.mark.parametrize(
    "overrides, defect",
    [
        ({"prompt": ""}, "missing_prefix_or_tests"),
        ({"tests": None}, "missing_prefix_or_tests"),
        ({"language": "py"}, "language_mismatch"),
        ({"name": " "}, "missing_language_or_name"),
    ],
)
def test_multipl_e_rejects_rows_that_cannot_carry_its_contract(overrides, defect):
    rejected = convert_multipl_e(
        _row(_multipl_e_row(**overrides)),
        _source(MULTIPL_E_PERL).config,
        grammar=multilingual.GRAMMARS[0],
    )

    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == defect


def test_mceval_task_keeps_the_published_completion_as_its_oracle_reply():
    source = _source(MCEVAL_PERL)
    task = converted_task(source.config, _mceval_row())

    assert task.tags == ("eval", "code", "perl", "mceval")
    assert task.labels == {"native_task_id": "Perl/1"}
    assert task.context.events[0].content.startswith(_mceval_row()["prompt"])
    assert json.loads(_text(task, "config.json"))["reference_reply"] == _mceval_row()["canonical_solution"]
    assert _text(task, "pre.txt") == _mceval_row()["prompt"]
    assert _text(task, "post.txt") == _mceval_row()["test"]
    reply = mceval_reference(task)
    assert reply is not None
    assert reply.event.content == _mceval_row()["canonical_solution"]


def test_mceval_fortran_grades_the_shipped_program_around_the_reply():
    row = _mceval_row(
        task_id="Fortran/7",
        prompt="    integer function add(a, b)\n      integer, intent(in) :: a, b\n",
        test="program main\n  if (add(1, 2) /= 3) error stop\nend program main\n",
        canonical_solution="      add = a + b\n    end function add\n",
    )
    task = converted_task(_source(MCEVAL_FORTRAN).config, row)

    assert _text(task, "pre.txt") == f"{row['test'].rstrip()}\n\n{row['prompt']}"
    assert _text(task, "post.txt") == ""
    assert _text(task, "lang.txt") == "fortran"
    assert task.grader.placement.environment.docker_image == multilingual.FORTRAN_IMAGE


def test_mceval_rust_prefix_drops_crate_imports_the_grader_cannot_fetch():
    row = _mceval_row(
        task_id="Rust/3",
        prompt="use rand::Rng;\nuse std::collections::BTreeMap;\nuse regex::Regex;\nfn f() -> i32 {\n",
        test="#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn t() { assert_eq!(f(), 1); }\n}",
        canonical_solution="    1\n}\n",
    )
    converted = convert_row(_source(MCEVAL_RUST).config, row)

    assert isinstance(converted, NormalizedTask)
    (change,) = converted.changes
    assert change.field == "context.events"
    shown = converted.task.context.events[0].content
    assert "use rand::Rng;" not in shown
    assert "use regex::Regex;" not in shown
    assert "use std::collections::BTreeMap;" in shown
    assert _text(converted.task, "lang.txt") == "rust-test"


def test_mceval_rust_harness_runs_under_the_test_profile():
    grammar = next(grammar for grammar in GRAMMARS if grammar.mceval == "Rust")
    assert grammar.toolchain == "rust-test"


@pytest.mark.parametrize(
    "overrides, defect",
    [
        ({"test": ""}, "incomplete_mceval_row"),
        ({"task_id": "Perl"}, "language_mismatch"),
        ({"entry_point": 4}, "invalid_entry_point"),
    ],
)
def test_mceval_rejects_rows_that_cannot_carry_its_contract(overrides, defect):
    rejected = convert_mceval(
        _row(_mceval_row(**overrides)),
        _source(MCEVAL_PERL).config,
        grammar=GRAMMARS[0],
    )

    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == defect
