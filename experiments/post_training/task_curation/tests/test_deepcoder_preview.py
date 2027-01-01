# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""DeepCoder-Preview-Dataset declaration and converter."""

import json

from taskcompendium.grader import grader_config
from taskcompendium.pipeline.models import ImportRejection

from experiments.post_training.task_curation.datasets import deepcoder_preview
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task


def _recipe():
    return deepcoder_preview.sources()[0].config


def test_the_source_is_a_pinned_mit_rlvr_declaration():
    source = deepcoder_preview.sources()[0]
    assert source.intended_use.value == "train"
    assert {"rlvr", "license:mit"} <= set(source.info.tags)
    assert source.declaration.status == "Available"
    source.require_license()


def test_codeforces_stdin_cases_convert_without_a_reference():
    row = {
        "problem": "Print the minimum and maximum of two integers.",
        "tests": json.dumps([{"input": "1 9\n", "output": "1 9\n"}]),
    }
    task = converted_task(_recipe(), row)
    assert "Return the complete Python solution" in task.context.events[-1].content
    assert "min" in task.context.events[0].content
    assert grader_config(task)["test_cases"] == [{"input": "1 9\n", "output": "1 9\n", "testtype": "stdin"}]
    assert grader_config(task)["reference_reply"] is None
    assert deepcoder_preview.reference_solution(task) is None


def test_taco_paired_lists_and_solution_supply_the_golden_control():
    row = {
        "problem": "Sum two numbers.",
        "tests": json.dumps({"inputs": ["1 2\n"], "outputs": ["3\n"]}),
        "solutions": ["a, b = map(int, input().split())\nprint(a + b)"],
    }
    task = converted_task(_recipe(), row)
    assert grader_config(task)["test_cases"] == [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]
    reply = deepcoder_preview.reference_solution(task)
    assert reply is not None and "print(a + b)" in reply.event.content


def test_lcbv5_starter_code_is_shown_and_functional_cases_keep_their_function_name():
    row = {
        "problem": "Return the second largest element.",
        "starter_code": "def second_largest(nums):\n    pass\n",
        "tests": json.dumps([{"input": "[[1,2,3]]", "output": "2", "testtype": "functional"}]),
        "metadata": {"func_name": "second_largest"},
    }
    task = converted_task(_recipe(), row)
    assert "Starter code:" in task.context.events[0].content
    assert grader_config(task)["test_cases"][0]["testtype"] == "functional"
    assert grader_config(task)["test_cases"][0]["metadata"] == {"func_name": "second_largest"}


def test_primeintellect_stdin_stdout_cases_normalize_to_stdin():
    row = {
        "problem": "Echo input.",
        "tests": json.dumps([{"type": "stdin_stdout", "input": "hi\n", "output": "hi\n"}]),
        "solutions": [],
    }
    task = converted_task(_recipe(), row)
    assert grader_config(task)["test_cases"] == [{"input": "hi\n", "output": "hi\n", "testtype": "stdin"}]


def test_malformed_test_contracts_are_rejected_as_source_defects():
    recipe = _recipe()
    bad = convert_row(recipe, {"problem": "P", "tests": "not json"})
    assert isinstance(bad, ImportRejection)
    assert bad.reason == "invalid_test_contract"

    empty = convert_row(recipe, {"problem": "P", "tests": "[]"})
    assert isinstance(empty, ImportRejection)
    assert empty.reason == "invalid_test_contract"

    no_prompt = convert_row(recipe, {"problem": "", "tests": json.dumps([{"input": "a", "output": "b"}])})
    assert isinstance(no_prompt, ImportRejection)
    assert no_prompt.reason == "missing_prompt"
