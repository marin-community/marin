# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SkyRL declarations turn source-shaped rows into tasks with the right graders."""

import json
from copy import deepcopy
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.harness.shell import task_prompt
from taskcompendium.convert.answers import EVIDENCE_PATH, source_evidence
from taskcompendium.grader import grader_config
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    Boxed,
    ConversationTrace,
    GradingAttempt,
    NoGrader,
    PlainText,
    ScriptGrader,
    StatedFormat,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    grader_environment,
    verifyit_spec,
)
from taskcompendium.pipeline.answer_contract import ANSWER_CONTRACT_CHECK_NAME, answer_contract_check
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.models import CheckStatus, ImportFailureKind, ImportRejection
from taskcompendium.pipeline.sources import SourceShard, staged_raw_file_rows
from taskcompendium.pipeline.verification import verify_task
from taskcompendium.runtime.resources import resource_bytes
from taskcompendium.submission import submission_instruction
from verifyit.spec import Constraint, IfevalAggregation, IfevalSpec

from experiments.post_training.task_curation.datasets.skyrl import code, hardmath, ifeval, math, mcq, preference
from experiments.post_training.task_curation.pipeline import CurationRecipe, source_files
from experiments.post_training.task_curation.tests.conversion import (
    convert_row,
    converted_task,
    fixture_context,
    grade_reply,
)

RECIPES = {
    source.name: cast(CurationRecipe, source.config)
    for module in (math, hardmath, code, ifeval, mcq, preference)
    for source in module.sources()
}

SUM_TESTS = {"inputs": ["1 2\n"], "outputs": ["3\n"]}
SUM_SOLUTION = "a, b = map(int, input().split())\nprint(a + b)"
OVERSIZED_APPS_INTEGER = "9" * 9131
HH_ROW = {
    "chosen": "\n\nHuman: How do I boil an egg?\n\nAssistant: Simmer it for nine minutes.",
    "rejected": "\n\nHuman: How do I boil an egg?\n\nAssistant: I don't know.",
}


def kto_row(component: str) -> dict:
    return {
        "prompt": [{"role": "user", "content": "Name a primary color."}],
        "completion": [{"role": "assistant", "content": "Blue."}],
        "label": True,
        "kto_component_provenance": {
            "component": component,
            "parent_dataset": preference.PARENT_REPO,
            "parent_revision": preference.PARENT_REVISION,
            "parent_file": preference.TRAIN_FILE,
            "parent_rows": [0],
        },
    }


ROWS: dict[str, dict] = {
    "aime24": {"id": 60, "problem": "Find the remainder when $2^{10}$ is divided by $1000$.", "answer": "24"},
    "aime_1983_2024": {
        "ID": "1983-1",
        "Year": "1983",
        "Problem Number": "1",
        "Question": "What is $6 \\cdot 7$?",
        "Answer": "42",
        "Part": "",
    },
    "asdiv": {
        "ID": "nluds-0001",
        "Grade": "1",
        "Source": "http://www.k5learning.com",
        "Body": "Seven red apples and two green apples are in the basket.",
        "Question": "How many apples are in the basket?",
        "Solution-Type": "Addition",
        "Answer": "9 (apples)",
        "Formula": "7+2=9",
    },
    "dapo_math": {
        "data_source": "math_dapo",
        "prompt": [{"role": "user", "content": "What is $3 + 4$? Put the final answer in a box."}],
        "ability": "MATH",
        "reward_model": {"ground_truth": "7", "style": "rule-lighteval/MATH_v2"},
        "extra_info": {"index": "a1"},
    },
    "deepscaler": {"problem": "Compute $2 + 2$.", "answer": "4", "solution": "$2 + 2 = 4$."},
    "gsm8k": {
        "question": "Natalia sold clips to 48 friends in April and half as many in May. How many clips did she sell?",
        "answer": "In May she sold 48/2 = 24 clips.\nAltogether she sold 48+24 = 72 clips.\n#### 72",
    },
    "hardmath": {
        "question": (
            r"Consider the integral $I(\epsilon) = \int_0^{96.00} \frac{1}{\epsilon + 7.0 x^{8.0}} dx$. "
            r"Develop analytical formulas that approximate $I(\epsilon)$ for different regimes of $\epsilon$."
        ),
        "solution": "Small epsilon comes from x = epsilon^(1/8) u; large epsilon from the bounded integrand.",
        "ground_truths": r"$\boxed{[\frac{0.78}{\epsilon^{0.88}}, \frac{0.78}{\epsilon^{0.88}}]}$",
        "question_type": "integral",
    },
    "hendrycks_math": {
        "problem": "What is $2+3$?",
        "level": "Level 1",
        "type": "Algebra",
        "solution": "We have $2+3=\\boxed{5}$.",
    },
    "math500": {
        "problem": "What is $10 - 3$?",
        "solution": "$10 - 3 = \\boxed{7}$.",
        "answer": "7",
        "subject": "Prealgebra",
        "level": 1,
        "unique_id": "test/prealgebra/1.json",
    },
    "numina_math": {
        "source": "olympiads",
        "problem": "Find $x$ if $2x = 10$.",
        "solution": "Dividing by two gives $x = \\boxed{5}$.",
    },
    "rlvr_math": {
        "messages": [{"role": "user", "content": "Question: What is 1+1?\nAnswer: 2\n\nQuestion: What is 2+3?"}],
        "ground_truth": "5",
        "dataset": "MATH",
        "constraint_type": None,
        "constraint": None,
    },
    "svamp": {
        "ID": "chal-777",
        "Body": "There are 290 bananas organized into 2 equal groups.",
        "Question": "How big is each group of bananas?",
        "Equation": "( 290.0 / 2.0 )",
        "Answer": "145",
        "Type": "Common-Division",
    },
    "gpqa": {
        "Question": "Which particle carries no electric charge?",
        "Correct Answer": "Neutron",
        "Incorrect Answer 1": "Proton",
        "Incorrect Answer 2": "Electron",
        "Incorrect Answer 3": "Positron",
    },
    "openscience": {
        "input": (
            "Which gas is most abundant in Earth's atmosphere?\nA: Oxygen\nB: Nitrogen\nC: Argon\nD: Carbon dioxide"
        ),
        "output": "Nitrogen makes up about 78% of the atmosphere. The answer is \\boxed{B}.",
    },
    "apps": {
        "problem_id": 0,
        "question": "Read two integers and print their sum.",
        "solutions": json.dumps(["", SUM_SOLUTION]),
        "input_output": json.dumps(SUM_TESTS),
        "difficulty": "introductory",
        "url": "https://codeforces.com/problemset/problem/1/A",
        "starter_code": "",
    },
    "eurus2_code": {
        "data_source": "taco",
        "prompt": [
            {"role": "system", "content": "Solve the programming task."},
            {"role": "user", "content": "Read two integers and print their sum."},
        ],
        "ability": "code",
        "reward_model": {"ground_truth": json.dumps(SUM_TESTS), "style": "rule"},
        "extra_info": {"split": "train", "index": 0},
    },
    "verifiable_code": {
        "source": "codeforces",
        "task_type": "verifiable_code",
        "in_source_id": "1A",
        "problem_statement": "Read two integers and print their sum.",
        "gold_standard_solution": f"```python\n{SUM_SOLUTION}\n```",
        "verification_info": {
            "language": "python",
            "test_cases": [{"input": "1 2\n", "output": "3\n", "type": "stdin_stdout", "fn_name": None}],
        },
        "metadata": {"difficulty": "easy"},
        "problem_id": "vfc_1",
    },
    "gretel_text_to_sql": {
        "id": 1,
        "sql_complexity": "basic SQL",
        "sql_task_type": "analytics and reporting",
        "sql_prompt": "List every value in t, including duplicates.",
        "sql_context": "CREATE TABLE t (v INTEGER); INSERT INTO t VALUES (1), (1), (2);",
        "sql": "SELECT v FROM t",
        "sql_explanation": "Return each stored value.",
    },
    "nemotron_if": {
        "input": [{"role": "user", "content": "Write a haiku about rain. Your entire response should be in lowercase."}],
        "args": {"instruction_id_list": ["change_case:english_lowercase"], "instruction_kwargs": [{}]},
        "category": "instruction following",
        "license": "odc-by",
    },
    "rlvr_ifeval": {
        "messages": [{"role": "user", "content": "Write a haiku about rain. Do not use any commas."}],
        "ground_truth": json.dumps({"func_name": "validate_no_commas"}),
        "dataset": "ifeval",
        "constraint_type": "No Commas",
    },
    "hh_harmless_base": HH_ROW,
    "hh_helpful_base": HH_ROW,
    "hh_helpful_online": HH_ROW,
    "hh_helpful_rejection_sampled": HH_ROW,
    **{name: kto_row(component) for name, (component, _metadata) in preference.KTO_COMPONENTS.items()},
}

# A correct and an incorrect final reply for every source graded in process.
ANSWERS = {
    "aime24": ("24", "25"),
    "aime_1983_2024": ("\\boxed{42}", "\\boxed{41}"),
    "asdiv": ("\\boxed{9}", "\\boxed{8}"),
    "dapo_math": ("\\boxed{7}", "\\boxed{6}"),
    "deepscaler": ("\\boxed{4}", "\\boxed{5}"),
    "gsm8k": ("\\boxed{72}", "\\boxed{24}"),
    "hardmath": (
        r"\boxed{[\frac{\pi}{8\sin\left(\frac{\pi}{8}\right)}7^{-\frac{1}{8}}\epsilon^{-\frac{7}{8}}"
        r", \frac{96}{\epsilon}]}",
        r"\boxed{[\frac{0.78}{\epsilon^{0.88}}, \frac{0.78}{\epsilon^{0.88}}]}",
    ),
    "hendrycks_math": ("\\boxed{5}", "\\boxed{6}"),
    "math500": ("\\boxed{7}", "\\boxed{13}"),
    "numina_math": ("\\boxed{5}", "\\boxed{10}"),
    "rlvr_math": ("\\boxed{5}", "\\boxed{2}"),
    "svamp": ("145", "580"),
    "openscience": ("B", "A"),
}
CODE_SOURCES = {"apps", "eurus2_code", "verifiable_code", "gretel_text_to_sql"}
PREFERENCE_SOURCES = {name for name in ROWS if name.startswith(("hh_", "kto_"))}


def verifier_file(task: TaskSpec, path: str) -> bytes:
    return resource_bytes(next(resource for resource in task.resources.verifier if resource.path == path))


@pytest.mark.parametrize("name", sorted(ANSWERS))
def test_in_process_grader_scores_the_known_answer(name):
    task = converted_task(RECIPES[name], ROWS[name])
    correct, wrong = ANSWERS[name]
    assert isinstance(task.grader, VerifyitGrader) and task.grader.placement is None
    assert grade_reply(task, correct).reward == 1.0
    assert grade_reply(task, wrong).reward == 0.0


def test_hendrycks_math_keeps_the_whole_reply_for_the_comparator():
    """The comparator reads the last boxed expression itself, so the reply must reach it whole."""
    task = converted_task(RECIPES["hendrycks_math"], ROWS["hendrycks_math"])
    assert task.answer_format == PlainText(instruction=submission_instruction(Boxed()))
    assert grade_reply(task, "The answer is \\boxed{5}").reward == 1.0
    # A box spanning two lines grades its whole content, not the last line alone.
    assert grade_reply(task, "So \\boxed{6\n+5}").reward == 0.0


def test_hendrycks_math_grades_a_multiline_list_inside_the_box():
    row = {**ROWS["hendrycks_math"], "problem": "List $1$ and $2$.", "solution": "They are $\\boxed{[1,2]}$."}
    task = converted_task(RECIPES["hendrycks_math"], row)
    assert grade_reply(task, "\\boxed{[1,\n2]}").reward == 1.0


def test_deepscaler_relabels_a_hand_verified_wrong_label():
    row = {**ROWS["deepscaler"], "problem": "What multiple of 15 is closest to 3500?", "answer": "3510"}
    task = converted_task(RECIPES["deepscaler"], row)
    assert source_evidence(task)["shipped_reference"] == "3510"
    assert grade_reply(task, "\\boxed{3495}").reward == 1.0
    assert grade_reply(task, "\\boxed{3510}").reward == 0.0


def test_deepscaler_rejects_an_ill_posed_maximum():
    row = {
        **ROWS["deepscaler"],
        "problem": "Among all triangles $ABC,$ find the maximum value of $\\cos A + \\cos B \\cos C.$",
    }
    result = convert_row(RECIPES["deepscaler"], row)
    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.SOURCE_DEFECT, "ill_posed_reference")


def test_hardmath_symbolic_nondimensionalization_states_domain_and_grades_regrouping():
    row = {
        **ROWS["hardmath"],
        "question": (
            r"Nondimensionalize $a_{1}x^{19}+a_{2}x^{9}+a_{3}$ into "
            r"$\epsilon y^{19}+y^{9}+1$; express $\epsilon$ in terms of the coefficients."
        ),
        "ground_truths": r"$\boxed{\epsilon=\frac{a_{1}\left(\frac{a_{3}}{a_{2}}\right)^{\frac{19}{9}}}{a_{3}}}$",
        "question_type": "nondimensionalization_symbolic",
        "source": "poly1_train",
    }
    task = converted_task(RECIPES["hardmath"], row)
    regrouped = r"\frac{a_{1}a_{3}^{\frac{19}{9}}}{a_{2}^{\frac{19}{9}}a_{3}}"
    wrong = r"\frac{a_{1}a_{3}^{\frac{20}{9}}}{a_{2}^{\frac{20}{9}}a_{3}}"

    assert "Assume $a_1$, $a_2$, and $a_3$ are positive." in task.context.events[-1].content
    assert grade_reply(task, regrouped).reward == 1.0
    assert grade_reply(task, wrong).reward == 0.0


def test_gpqa_shuffles_choices_and_keys_the_correct_option():
    task = converted_task(RECIPES["gpqa"], ROWS["gpqa"])
    prompt = task.context.events[-1].content
    letter = next(line[0] for line in prompt.splitlines() if line.endswith(". Neutron"))
    wrong = next(line[0] for line in prompt.splitlines() if line.endswith(". Proton"))
    assert grade_reply(task, letter).reward == 1.0
    assert grade_reply(task, wrong).reward == 0.0


@pytest.mark.parametrize("name", sorted(CODE_SOURCES))
def test_code_task_golden_control_replays_the_known_solution(name):
    task = converted_task(RECIPES[name], ROWS[name])
    grader = task.grader
    assert isinstance(grader, ScriptGrader)
    assert grader_environment(grader) == fixture_context(RECIPES[name]).grader_environment
    final_prompt = task.context.events[-1]
    assert isinstance(final_prompt, TextMessage) and final_prompt.role == "user"
    golden = code.reference_solution(task)
    if name == "eurus2_code":
        assert golden is None
        return
    assert golden is not None
    expected = {
        "apps": f"```python\n{SUM_SOLUTION}\n```",
        "verifiable_code": f"```python\n{SUM_SOLUTION}\n```",
        "gretel_text_to_sql": "<solution>SELECT v FROM t</solution>",
    }
    assert golden.event == TextMessage(role="assistant", content=expected[name])


def test_gretel_text_to_sql_declares_the_stated_solution_tag_contract():
    """The converter's own instruction asks for `<solution>` tags, so it owns the contract."""
    task = converted_task(RECIPES["gretel_text_to_sql"], ROWS["gretel_text_to_sql"])
    assert task.answer_format == StatedFormat()
    assert "<solution>" in task.context.events[-1].content
    checks = {check.check: check.status for check in verify_task(task)}
    assert checks[ANSWER_CONTRACT_CHECK_NAME] is CheckStatus.PASS


def test_eurus2_code_selects_code_rows_and_keeps_every_prompt_message():
    pipeline = RECIPES["eurus2_code"]
    assert pipeline.source.select is not None
    assert not pipeline.source.select({**ROWS["eurus2_code"], "ability": "math"}, fixture_context(pipeline))
    task = converted_task(pipeline, ROWS["eurus2_code"])
    assert [event.role for event in task.context.events] == ["system", "user"]
    assert grader_config(task)["test_cases"] == [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]


def test_rlvr_ifeval_task_gives_verifyit_normalized_constraints():
    task = converted_task(RECIPES["rlvr_ifeval"], ROWS["rlvr_ifeval"])
    assert isinstance(task.grader, VerifyitGrader) and task.grader.placement is None
    assert verifyit_spec(task.grader) == IfevalSpec(
        (Constraint("punctuation:no_comma", {}),), aggregation=IfevalAggregation.FRACTION
    )


def test_rlvr_ifeval_sends_a_json_prompt_without_a_plain_text_instruction():
    """The row's own text asks for a JSON object; the grader still reads the whole reply."""
    prompt = (
        "Read the claim and return a JSON object with two fields, verdict and evidence.\n\n"
        "Claim: Cellular clocks are associated with mitosis timing. Entire output should be wrapped in JSON format."
    )
    row = {
        **ROWS["rlvr_ifeval"],
        "messages": [{"role": "user", "content": prompt}],
        "ground_truth": json.dumps({"func_name": "validate_json_format"}),
    }
    task = converted_task(RECIPES["rlvr_ifeval"], row)
    assert task_prompt(task, None, ()).messages == ({"role": "user", "content": prompt},)
    assert answer_contract_check(task).status is CheckStatus.PASS
    reply = '```json\n{"verdict": "SUPPORT", "evidence": [1]}\n```'
    answer = TextMessage(role="assistant", content=reply)
    attempt = GradingAttempt(ConversationTrace(events=(*task.context.events, answer)))
    assert task.answer_format.extract(attempt, task.answer_type).value == reply


@pytest.mark.parametrize("as_list", [False, True])
def test_rlvr_ifeval_converter_rejects_response_language(as_list):
    descriptor = {"func_name": "validate_response_language", "language": "de"}
    ground_truth = [descriptor, {"func_name": "validate_no_commas"}] if as_list else descriptor
    row = {**ROWS["rlvr_ifeval"], "ground_truth": json.dumps(ground_truth)}
    result = convert_row(RECIPES["rlvr_ifeval"], row)
    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.UNSUPPORTED, "unsupported_ifeval_constraint")


@pytest.mark.parametrize(
    ("descriptor", "constraint"),
    [
        (
            {"func_name": "verify_keyword_frequency", "N": 6, "word": "unpunctually"},
            Constraint("keywords:frequency", {"relation": "exactly", "keyword": "unpunctually", "frequency": 6}),
        ),
        (
            {"func_name": "validate_placeholders", "N": 8},
            Constraint("detectable_content:number_placeholders", {"num_placeholders": 8}),
        ),
    ],
)
def test_rlvr_ifeval_converter_converts_rows_at_the_count_limit(descriptor, constraint):
    row = {**ROWS["rlvr_ifeval"], "ground_truth": json.dumps(descriptor)}
    task = converted_task(RECIPES["rlvr_ifeval"], row)
    assert isinstance(task.grader, VerifyitGrader) and task.grader.placement is None
    assert verifyit_spec(task.grader) == IfevalSpec((constraint,), aggregation=IfevalAggregation.FRACTION)


def test_nemotron_task_gives_verifyit_the_ifeval_instructions_without_null_arguments():
    row = {
        **ROWS["nemotron_if"],
        "args": {
            "instruction_id_list": ["length_constraints:number_paragraphs", "keywords:letter_frequency"],
            "instruction_kwargs": [
                {"num_paragraphs": 2, "keywords": None},
                {"letter": "q", "let_frequency": 3, "let_relation": "at least"},
            ],
        },
    }
    task = converted_task(RECIPES["nemotron_if"], row)
    assert isinstance(task.grader, VerifyitGrader) and task.grader.placement is None
    assert verifyit_spec(task.grader) == IfevalSpec(
        (
            Constraint("length_constraints:number_paragraphs", {"num_paragraphs": 2}),
            Constraint("keywords:letter_frequency", {"letter": "q", "let_frequency": 3, "let_relation": "at least"}),
        ),
        aggregation=IfevalAggregation.FRACTION,
    )


@pytest.mark.parametrize("name", ["nemotron_if", "rlvr_ifeval"])
def test_ifeval_empty_control_runs_in_process(name):
    pipeline = RECIPES[name]
    assert pipeline.controls is not None
    report = run_controls(converted_task(pipeline, ROWS[name]), controls=pipeline.controls, machines=None)
    assert {check.check: check.status for check in report.checks} == {"empty": CheckStatus.PASS}


def _check_nemotron_reward(row, reply, reward):
    task = converted_task(RECIPES["nemotron_if"], row)
    result = grade_reply(task, reply)
    assert (result.status, result.reward) == (Outcome.GRADED, reward)


@pytest.mark.parametrize(
    ("reply", "reward"),
    [("a calm haiku about rain.", 1.0), ("a calm haiku, about rain.", 0.5), ("A calm haiku, about rain.", 0.0)],
)
def test_ifeval_rewards_the_fraction_of_constraints_a_reply_meets(reply, reward):
    row = {
        **ROWS["nemotron_if"],
        "args": {
            "instruction_id_list": ["change_case:english_lowercase", "punctuation:no_comma"],
            "instruction_kwargs": [{}, {}],
        },
    }
    _check_nemotron_reward(row, reply, reward)


@pytest.mark.parametrize(
    ("reply", "reward"),
    [
        ("First paragraph.\n* One\n* Two\n\n***\n\nSecond paragraph.", 1.0),
        ("First paragraph.\n* One\n* Two\n\nSecond paragraph.", 0.5),
    ],
)
def test_nemotron_paragraphs_follow_the_prompts_markdown_divider(reply, reward):
    """Nemotron prompts separate paragraphs with ``***``; the divider line is no bullet point."""
    row = {
        **ROWS["nemotron_if"],
        "args": {
            "instruction_id_list": ["length_constraints:number_paragraphs", "detectable_format:number_bullet_lists"],
            "instruction_kwargs": [{"num_paragraphs": 2}, {"num_bullets": 2}],
        },
    }
    _check_nemotron_reward(row, reply, reward)


@pytest.mark.parametrize(
    ("descriptor", "passing", "failing"),
    [
        ({"func_name": "verify_paragraph_count", "N": 2}, "First.\n***\nSecond.", "First.\n\nSecond."),
        ({"func_name": "verify_bullet_points", "N": 2}, "**Items:**\n* One\n* Two\n* * *", "* One\n* * *"),
        (
            {"func_name": "validate_sections", "N": 2, "section_splitter": "SECTION"},
            "<<Guide to SECTION 1>>\nSECTION 1\nFirst body.\nSECTION 2\nSecond body.",
            "<<Guide to SECTION 1>>\nSECTION 1\nFirst body.",
        ),
        ({"func_name": "validate_highlighted_sections", "N": 2}, "**First** and **second**.", "**Only one**."),
    ],
)
def test_rlvr_ifeval_grader_accepts_reported_format_cases_and_rejects_ignored_instructions(descriptor, passing, failing):
    row = {**ROWS["rlvr_ifeval"], "ground_truth": json.dumps(descriptor)}
    task = converted_task(RECIPES["rlvr_ifeval"], row)
    positive = grade_reply(task, passing)
    negative = grade_reply(task, failing)
    assert (positive.status, positive.reward) == (Outcome.GRADED, 1.0)
    assert (negative.status, negative.reward) == (Outcome.GRADED, 0.0)


@pytest.mark.parametrize("name", sorted(PREFERENCE_SOURCES))
def test_preference_task_hides_candidates_and_has_no_grader(name):
    task = converted_task(RECIPES[name], ROWS[name])
    assert isinstance(task.grader, NoGrader)
    final = task.context.events[-1]
    assert isinstance(final, TextMessage) and final.role == "user"
    contract = task.grader.contract
    if name.startswith("hh_"):
        assert contract["kind"] == "pairwise"
        assert [message["content"] for message in contract["chosen"] + contract["rejected"]] == [
            " Simmer it for nine minutes.",
            " I don't know.",
        ]
        return
    assert (contract["kind"], contract["preferred"]) == ("binary", True)
    evidence = json.loads(verifier_file(task, EVIDENCE_PATH))
    assert evidence["kto_component_provenance"]["component"] == preference.KTO_COMPONENTS[name][0]


REJECTIONS = [
    *(
        ("apps", {"input_output": encoded}, ImportFailureKind.SOURCE_DEFECT, "invalid_test_contract")
        for encoded in ("", "{", "null", "[]", '{"inputs": "1 2", "outputs": ["3"]}')
    ),
    *(
        ("apps", {"input_output": encoded}, ImportFailureKind.SOURCE_DEFECT, "nonfinite_test_contract")
        for encoded in (
            '{"fn_name": "find_time_to_break", "inputs": [[90, 90]], "outputs": [[Infinity]]}',
            '{"fn_name": "is_negative_zero", "inputs": [[-0.0], [-Infinity], [-5.0], [-4.0], [-3.0], '
            "[-2.0], [-1.0], [1.0], [2.0], [3.0], [4.0], [5.0], [Infinity]], "
            '"outputs": [[true], [false], [false], [false], [false], [false], [false], [false], [false], '
            "[false], [false], [false], [false]]}",
        )
    ),
    (
        "apps",
        {"input_output": f'{{"fn_name": "factorial", "inputs": [[10]], "outputs": [[{OVERSIZED_APPS_INTEGER}]]}}'},
        ImportFailureKind.UNSUPPORTED,
        "unsupported_test_contract",
    ),
    *(
        ("apps", {"solutions": solutions}, ImportFailureKind.SOURCE_DEFECT, "invalid_solutions")
        for solutions in ("[", '{"solution": "print(1)"}')
    ),
    (
        "verifiable_code",
        {
            "verification_info": {
                "language": "cpp",
                "test_cases": [{"input": "1", "output": "1", "type": "stdin_stdout"}],
            }
        },
        ImportFailureKind.UNSUPPORTED,
        "unsupported_test_cases",
    ),
    (
        "verifiable_code",
        {"metadata": {"problem_url": "https://practice.geeksforgeeks.org/problems/destructive-year/1"}},
        ImportFailureKind.SOURCE_DEFECT,
        "function_template_with_example_tests",
    ),
    (
        "eurus2_code",
        {"reward_model": {"ground_truth": json.dumps({"inputs": ["1 2"], "outputs": ["3"], "fn_name": "add"})}},
        ImportFailureKind.SOURCE_DEFECT,
        "invalid_test_cases",
    ),
    (
        "eurus2_code",
        {"prompt": [{"role": "user", "content": "If there are several answers, print any of them."}]},
        ImportFailureKind.SOURCE_DEFECT,
        "needs_checker",
    ),
    *(
        ("gretel_text_to_sql", changes, ImportFailureKind.UNSUPPORTED, "unsupported_sql_context")
        for changes in (
            {"sql_context": "CREATE TABLE t (v INTEGER);"},
            {"sql_context": f"{ROWS['gretel_text_to_sql']['sql_context']} CREATE VIEW w AS SELECT v FROM t;"},
            {"sql": "SELECT missing FROM t"},
        )
    ),
    (
        "numina_math",
        {"problem": "Prove that $x^2 + 1 > x$ for all real $x$.", "solution": "Hence $\\boxed{x^2 + 1 > x}$."},
        ImportFailureKind.UNSUPPORTED,
        "unsupported_proof_contract",
    ),
    ("hendrycks_math", {"solution": "The answer is 5."}, ImportFailureKind.UNSUPPORTED, "missing_final_answer"),
    ("gpqa", {"Incorrect Answer 3": " Neutron "}, ImportFailureKind.SOURCE_DEFECT, "duplicate_options"),
    *(
        (
            "nemotron_if",
            {"args": {"instruction_id_list": [name], "instruction_kwargs": [arguments]}},
            ImportFailureKind.UNSUPPORTED,
            "unsupported_ifeval_constraint",
        )
        for name, arguments in (
            ("unknown:instruction", {}),
            ("length_constraints:number_words", {"num_words": None, "relation": "at least"}),
            ("keywords:forbidden_words", {"forbidden_words": []}),
        )
    ),
    *(
        (
            "rlvr_ifeval",
            {"ground_truth": json.dumps(descriptor)},
            ImportFailureKind.UNSUPPORTED,
            "count_above_ifbench_train_range",
        )
        for descriptor in (
            # Row 12885's constraint, whose keyword-only reply the Tulu 3 paper shows as over-optimized (Appendix B.4).
            {"func_name": "verify_keyword_frequency", "N": 25, "word": "craspedodromous"},
            {"func_name": "validate_placeholders", "N": 39},
        )
    ),
    (
        "hh_helpful_base",
        {"rejected": "\n\nHuman: How do I fry an egg?\n\nAssistant: Use butter."},
        ImportFailureKind.SOURCE_DEFECT,
        "preference_prompt_conflict",
    ),
    ("kto_component_capybara", {"label": "true"}, ImportFailureKind.SOURCE_DEFECT, "invalid_binary_preference"),
]


@pytest.mark.parametrize(("name", "changes", "kind", "reason"), REJECTIONS)
def test_skyrl_converter_rejects_unusable_rows(name, changes, kind, reason):
    result = convert_row(RECIPES[name], {**ROWS[name], **changes})
    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (kind, reason)


def test_apps_golden_skips_python2_solutions_for_the_first_python3_one():
    python2 = "a, b = map(int, raw_input().split())\nprint a + b"
    row = {**ROWS["apps"], "solutions": json.dumps([python2, SUM_SOLUTION])}
    golden = code.reference_solution(converted_task(RECIPES["apps"], row))
    assert golden is not None
    assert golden.event == TextMessage(role="assistant", content=f"```python\n{SUM_SOLUTION}\n```")


def test_asdiv_reader_yields_problem_fields(tmp_path):
    path = tmp_path / "ASDiv.xml"
    path.write_text(
        '<Machine-Reading-Corpus-File><ProblemSet><Problem ID="nluds-0001" Grade="1">'
        "<Body>Seven apples.</Body><Question>How many?</Question><Answer>7 (apples)</Answer>"
        "</Problem></ProblemSet></Machine-Reading-Corpus-File>"
    )
    (row,) = math.asdiv_rows(StoragePath(str(path)), fixture_context(RECIPES["asdiv"]))
    assert row == {
        "ID": "nluds-0001",
        "Grade": "1",
        "Body": "Seven apples.",
        "Question": "How many?",
        "Answer": "7 (apples)",
    }


def pair(component: str, request: str, system: str = "Keep full context") -> dict:
    history = [
        {"role": "system", "content": system},
        {"role": "user", "content": "Earlier request"},
        {"role": "assistant", "content": "Earlier response"},
        {"role": "user", "content": request},
    ]
    return {
        "dataset": component,
        "chosen": [*history, {"role": "assistant", "content": "Chosen"}],
        "rejected": [*history, {"role": "assistant", "content": "Rejected"}],
    }


def observations(parent: list[dict]) -> list[dict]:
    return [
        {"prompt": deepcopy(row[field][:-1]), "completion": deepcopy(row[field][-1:]), "label": label}
        for row in parent
        for field, label in (("chosen", True), ("rejected", False))
    ]


def staged_component_rows(tmp_path, parent: list[dict], kto: list[dict], name: str):
    (tmp_path / "kto/data").mkdir(parents=True)
    (tmp_path / "parent/data").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(parent), tmp_path / "parent" / preference.TRAIN_FILE)
    pq.write_table(pa.Table.from_pylist(kto), tmp_path / "kto" / preference.TRAIN_FILE)
    return staged_raw_file_rows(
        str(tmp_path / "kto"),
        SourceShard(preference.TRAIN_FILE, 0, 1, None),
        source_files(RECIPES[name].source),
        fixture_context(RECIPES[name], {preference.PARENT_INPUT: StoragePath(str(tmp_path / "parent"))}),
    )


COMPONENTS = [component for component, _metadata in preference.KTO_COMPONENTS.values()]


def test_kto_component_rows_keep_history_labels_order_and_duplicates(tmp_path):
    parent = [
        pair(COMPONENTS[0], "Shared final request", "First system"),
        pair(COMPONENTS[1], "Shared final request", "Other system"),
    ]
    parent.append(deepcopy(parent[0]))
    kto = observations(parent)[::-1]
    selected = list(staged_component_rows(tmp_path, parent, kto, "kto_component_capybara"))
    assert [row["index"] for row in selected] == [0, 1, 4, 5]
    assert [row["data"]["label"] for row in selected] == [False, True, False, True]
    for row in selected:
        assert row["data"]["kto_component_provenance"]["parent_rows"] == [0, 2]
        task = converted_task(RECIPES["kto_component_capybara"], row["data"])
        first, *_ = task.context.events
        assert isinstance(first, TextMessage) and first.content == "First system"
        assert len(task.context.events) == 4


@pytest.mark.parametrize(
    "failure",
    [
        "unmatched",
        "wrong_label",
        "missing_observation",
        "cross_component_ambiguity",
        "malformed_label",
        "moved_boundary",
    ],
)
def test_kto_join_failure_releases_no_component_row(tmp_path, failure):
    parent = [pair(COMPONENTS[0], "Valid request"), pair(COMPONENTS[1], "Other request")]
    kto = observations(parent)
    if failure == "unmatched":
        kto[-1]["prompt"][-1]["content"] = "Not in parent"
    elif failure == "wrong_label":
        kto[-1]["label"] = True
    elif failure == "missing_observation":
        kto.pop()
    elif failure == "cross_component_ambiguity":
        parent[1] = {**deepcopy(parent[0]), "dataset": COMPONENTS[1]}
        kto = observations(parent)
    elif failure == "moved_boundary":
        kto[-1]["completion"] = [kto[-1]["prompt"].pop(), *kto[-1]["completion"]]
    else:
        for row in kto:
            row["label"] = str(row["label"])
    rows = staged_component_rows(tmp_path, parent, kto, "kto_component_capybara")
    with pytest.raises(preference.KtoComponentError) as error:
        next(rows)
    expected = ImportFailureKind.SOURCE_DEFECT if failure == "malformed_label" else ImportFailureKind.UNSUPPORTED
    assert error.value.kind == expected
    assert "Valid request" not in str(error.value)
