# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron Ultra grade scripts score replies with the vendored NeMo Gym scorers in the grader image.

See ``local_grader`` for building the image these tests run.
"""

import pytest
from taskcompendium.convert.code import CODE_GRADER_MEMORY_MB
from taskcompendium.grading_result import Outcome
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.models import CheckStatus
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import pipeline_name
from experiments.post_training.task_curation.datasets.nemotron_ultra.graders import LEAN_GRADER_MEMORY_MB
from experiments.post_training.task_curation.tests.conversion import converted_task
from experiments.post_training.task_curation.tests.local_grader import (
    grade,
    with_verifier_file,
)
from experiments.post_training.task_curation.tests.ultra_rows import (
    EARLY_SCHEDULE,
    RECIPES,
    SCHEDULE,
    STDIN_BUFFER_SUM,
    STRUCTURED_TOOL,
    component_task,
    reply,
    report_call,
    ultra_row,
)

pytestmark = [pytest.mark.docker, pytest.mark.timeout(600)]


@pytest.mark.parametrize(
    ("path", "submission", "reward"),
    [
        ("ultra_sft_step3200_abstention", reply(r"\boxed{[IDK]}"), 0.5),
        ("ultra_sft_step3200_calendar_v2", reply(f"<think>Plan.</think>{SCHEDULE}"), 1.0),
        ("ultra_sft_step3200_calendar_v2", reply(EARLY_SCHEDULE), 0.0),
        ("ultra_sft_step3200_ds2_freeform", reply("- apple\n- pear\n- plum"), 1.0),
        ("ultra_sft_step3200_ds2_freeform", reply("apple, pear and plum"), 0.0),
        ("ultra_sft_step3200_instruction_following", reply("Tea, a drink, is brewed from leaves."), 0.0),
        ("ultra_sft_step3200_stem_mcqa", reply("\\boxed{B}"), 1.0),
        ("ultra_sft_step3200_stem_mcqa", reply("\\boxed{A}"), 0.0),
        ("ultra_sft_step3200_comp_coding", reply(STDIN_BUFFER_SUM), 1.0),
        ("ultra_sft_step3200_structured_outputs_v2", reply('{"count": 3}'), 1.0),
        ("ultra_sft_step3200_structured_outputs_v2", reply('```json\n{"count": 3}\n```'), 1.0),
        ("ultra_sft_step3200_structured_outputs_v2", reply('{"count": "three"}'), 0.0),
        (STRUCTURED_TOOL, report_call(3), 1.0),
        (STRUCTURED_TOOL, report_call("three"), 0.0),
        ("ultra_sft_step3200_reasoning_gym", reply("x = 50 - 8, so <answer>42</answer>"), 1.0),
        (
            "ultra_sft_step3200_reasoning_gym",
            reply("Work through the grid.\n\n## Answer\n\n**The result is 42.**\n\n---\nExtra notes."),
            1.0,
        ),
        ("ultra_sft_step3200_reasoning_gym", reply("<answer>58</answer>"), 0.0),
    ],
)
def test_grade_script_scores_the_reply(path, submission, reward, machines):
    result = grade(component_task(path), submission, machines, CODE_GRADER_MEMORY_MB)
    assert (result.status, result.reward) == (Outcome.GRADED, reward), result


def test_reasoning_gym_prime_factorization_prose_scores_zero(machines):
    row = ultra_row(
        "ultra_sft_step3200_reasoning_gym",
        "reasoning_gym_simple_agent",
        "Find the prime factorization of 835.",
        question="Find the prime factorization of 835.",
        answer="5 \u00d7 167",
        metadata={"source_dataset": "prime_factorization"},
    )
    pipeline = RECIPES[pipeline_name("rlvr2", "ultra_sft_step3200_reasoning_gym")]
    converted = converted_task(pipeline, row)
    result = grade(converted, reply("I need to find the prime factorization of 835."), machines, CODE_GRADER_MEMORY_MB)
    assert (result.status, result.reward) == (Outcome.GRADED, 0.0), result


@pytest.mark.parametrize(
    "path",
    ["ultra_sft_step3200_comp_coding", "ultra_sft_step3200_rdkit"],
)
def test_golden_control_scores_the_reference_one(path, machines):
    controls = RECIPES[pipeline_name("rlvr2", path)].controls
    assert controls is not None
    report = run_controls(component_task(path), controls=controls, machines=machines.context())
    statuses = {check.check: check.status for check in report.checks}
    assert statuses == {"golden": CheckStatus.PASS}, report


@pytest.mark.parametrize(("proof", "reward"), [("by trivial", 1.0), ("by no_such_tactic", 0.0), ("by sorry", 0.0)])
def test_lean_grader_compiles_the_proof_and_rejects_invalid_or_incomplete_proofs(proof, reward, machines):
    result = grade(
        component_task("ultra_sft_step3200_lean"), reply(f"```lean4\n{proof}\n```"), machines, LEAN_GRADER_MEMORY_MB
    )
    assert (result.status, result.reward) == (Outcome.GRADED, reward), result


@pytest.mark.parametrize(
    ("path", "module"),
    [
        ("ultra_sft_step3200_calendar_v2", "calendar"),
        ("ultra_sft_step3200_ds2_freeform", "format_verification"),
        ("ultra_sft_step3200_stem_mcqa", "mcqa"),
        ("ultra_sft_step3200_comp_coding", "code_gen"),
        ("ultra_sft_step3200_structured_outputs_v2", "structured_outputs"),
        ("ultra_sft_step3200_rdkit", "rdkit_chemistry"),
        ("ultra_sft_step3200_lean", "lean"),
        ("ultra_sft_step3200_reasoning_gym", "answer_extraction"),
    ],
)
def test_grade_script_fails_rather_than_scoring_when_its_scorer_cannot_import(path, module, machines):
    broken = inline_resource(
        f"skyrl_gym/envs/nemotron_ultra/{module}.py", b"import package_missing_from_the_grader_image\n"
    )
    result = grade(
        with_verifier_file(component_task(path), broken), reply("\\boxed{1}"), machines, CODE_GRADER_MEMORY_MB
    )
    assert result.status == Outcome.INFRA_ERROR
    assert result.diagnostics is not None and result.diagnostics["exit_code"] != 0
