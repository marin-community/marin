# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil

import pytest
from finestore.rl.curation import SourceUse
from finestore.rl.licenses import LicenseClass
from taskcompendium.models import ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import decompile_eval
from experiments.post_training.task_curation.datasets.decompile_eval import convert, golden_source, sources
from experiments.post_training.task_curation.tests.conversion import fixture_context
from experiments.post_training.task_curation.tests.script_grader import run_grade_script

ABSOLUTE_DIFFERENCE = """\
int func0(int a, int b) {
    return a > b ? a - b : b - a;
}
"""
ASM = "func0:\nendbr64\nmov %edi,%eax\nsub %esi,%eax\nretq\n"
TEST = """\
#include <stdio.h>
#include <assert.h>

int main(){
    assert(func0(5, 2) == 3);
    assert(func0(2, 5) == 3);
    return 0;
}
"""
INCLUDES = "#include <stdio.h>\n#include <stdlib.h>\n"


def _row(**overrides) -> RawRow:
    data = {
        "index": 656,
        "func_name": "func0",
        "func_dep": INCLUDES,
        "func": ABSOLUTE_DIFFERENCE,
        "test": TEST,
        "opt": "O0",
        "language": "c",
        "asm": ASM,
    }
    data.update(overrides)
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def _context() -> ConversionContext:
    return fixture_context(sources()[0].config)


def _convert(row: RawRow) -> TaskSpec | ImportRejection:
    return convert(row, _context())


def test_only_the_c_rows_of_the_split_are_selected():
    assert decompile_eval.select_c({"language": "c"}, _context())
    assert not decompile_eval.select_c({"language": "cpp"}, _context())


def test_instruction_states_the_listing_the_includes_and_the_optimisation_level():
    task = _convert(_row())
    assert isinstance(task, TaskSpec)
    prompt = task.context.events[0].content
    assert "`func0`" in prompt
    assert INCLUDES.strip() in prompt
    assert ASM.strip() in prompt
    assert "-O0" in prompt
    assert ABSOLUTE_DIFFERENCE.strip() not in prompt


def test_the_verifier_ships_the_hidden_harness_and_keeps_it_out_of_the_prompt():
    task = _convert(_row())
    assert isinstance(task, TaskSpec)
    resources = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    assert set(resources) == {"grade.py", "config.json"}
    config = json.loads(resources["config.json"])
    assert config["includes"] == INCLUDES
    assert config["test"] == TEST
    assert config["reference"] == ABSOLUTE_DIFFERENCE
    assert config["name"] == "func0"
    assert "assert(func0(5, 2)" not in task.context.events[0].content
    assert isinstance(task.grader, ScriptGrader)
    assert task.grader.argv == ("python3", "/tests/grade.py")
    assert task.labels["function"] == "func0"


def test_a_row_without_its_harness_is_a_source_defect():
    for field in ("func", "test", "asm", "opt", "func_name"):
        rejected = _convert(_row(**{field: "  "}))
        assert isinstance(rejected, ImportRejection)
        assert rejected.reason == f"missing_{field}"


def test_the_golden_control_replies_with_the_rows_own_source():
    submission = golden_source(_convert(_row()))
    assert submission is not None
    assert submission.event.content == ABSOLUTE_DIFFERENCE


def test_the_published_benchmark_is_declared_for_evaluation_only():
    (source,) = sources()
    assert source.config.intended_use is IntendedUse.EVAL
    assert source.intended_use is SourceUse.EVAL


def test_the_receipt_is_pinned_to_the_payload_the_recipe_downloads():
    (source,) = sources()
    assert source.info.id == "LLM4Binary:decompile-eval/humaneval"
    receipt = source.info.license_receipt
    assert receipt is not None and receipt.classification is LicenseClass.PERMISSIVE
    assert (receipt.dataset_id, receipt.revision) == (decompile_eval.REPO, decompile_eval.REVISION)
    assert (source.config.source.repo, source.config.source.revision) == (decompile_eval.REPO, decompile_eval.REVISION)
    assert source.config.source.select is decompile_eval.select_c
    assert source.config.source.read is decompile_eval.read_arrow
    # Model-generated outputs with no named model escalate on the model record, not the dataset.
    with pytest.raises(ValueError, match="blocks ingest"):
        source.require_license()


def test_the_verifier_rewards_a_passing_function_and_zero_for_a_wrong_one(tmp_path):
    shutil.which("gcc") or pytest.skip("gcc is unavailable")
    task = _convert(_row())
    assert isinstance(task, TaskSpec)
    assert run_grade_script(task, f"Here is the function:\n\n```c\n{ABSOLUTE_DIFFERENCE}```\n", tmp_path / "pass") == 1.0
    wrong = "int func0(int a, int b) {\n    return a - b;\n}\n"
    assert run_grade_script(task, f"```c\n{wrong}```", tmp_path / "fail") == 0.0


def test_a_compile_timeout_is_a_failed_answer(tmp_path, monkeypatch):
    task = _convert(_row())
    assert isinstance(task, TaskSpec)
    compiler = tmp_path / "bin" / "gcc"
    compiler.parent.mkdir()
    compiler.write_text("#!/bin/sh\nexec sleep 30\n")
    compiler.chmod(0o755)
    monkeypatch.setenv("PATH", f"{compiler.parent}{os.pathsep}{os.environ['PATH']}")
    reward = run_grade_script(
        task,
        f"```c\n{ABSOLUTE_DIFFERENCE}```",
        tmp_path / "timeout",
        edits={"COMPILE_TIMEOUT = 120.0": "COMPILE_TIMEOUT = 0.2"},
    )
    assert reward == 0.0
