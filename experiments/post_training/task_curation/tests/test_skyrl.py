# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SkyRL declarations turn source-shaped rows into tasks with the right graders."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import EVIDENCE_PATH
from taskcompendium.grader import grader_config
from taskcompendium.models import (
    ConversationTrace,
    GradingAttempt,
    NoGrader,
    ScriptGrader,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    grader_environment,
)
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection
from taskcompendium.pipeline.sources import SourceShard, staged_raw_file_rows
from taskcompendium.runtime.resources import resource_bytes
from taskcompendium.runtime.task_grading import grade_task

from experiments.post_training.task_curation.datasets.skyrl import code, ifeval, math, mcq, preference
from experiments.post_training.task_curation.pipeline import CurationRecipe, source_files
from experiments.post_training.task_curation.tests.conversion import (
    convert_row,
    converted_task,
    fixture_context,
)

RECIPES = {
    source.name: cast(CurationRecipe, source.config)
    for module in (math, code, ifeval, mcq, preference)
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
        "question": "Find the limit of $x/(2x+1)$ as $x \\to \\infty$.",
        "solution": "Divide numerator and denominator by $x$.",
        "ground_truths": "\\frac{1}{2}",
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
    "hardmath": ("\\boxed{\\frac{1}{2}}", "\\boxed{2}"),
    "hendrycks_math": ("\\boxed{5}", "\\boxed{6}"),
    "math500": ("\\boxed{7}", "\\boxed{13}"),
    "numina_math": ("\\boxed{5}", "\\boxed{10}"),
    "rlvr_math": ("\\boxed{5}", "\\boxed{2}"),
    "svamp": ("145", "580"),
    "openscience": ("B", "A"),
}
CODE_SOURCES = {"apps", "eurus2_code", "verifiable_code", "gretel_text_to_sql"}
PREFERENCE_SOURCES = {name for name in ROWS if name.startswith(("hh_", "kto_"))}


def grade_reply(task: TaskSpec, reply: str):
    return grade_task(
        task,
        GradingAttempt(ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=reply)))),
    )


def verifier_file(task: TaskSpec, path: str) -> bytes:
    return resource_bytes(next(resource for resource in task.resources.verifier if resource.path == path))


@pytest.mark.parametrize("name", sorted(ANSWERS))
def test_in_process_grader_scores_the_known_answer(name):
    task = converted_task(RECIPES[name], ROWS[name])
    correct, wrong = ANSWERS[name]
    assert isinstance(task.grader, VerifyitGrader) and task.grader.placement is None
    assert grade_reply(task, correct).reward == 1.0
    assert grade_reply(task, wrong).reward == 0.0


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


def test_eurus2_code_selects_code_rows_and_keeps_every_prompt_message():
    pipeline = RECIPES["eurus2_code"]
    assert pipeline.source.select is not None
    assert not pipeline.source.select({**ROWS["eurus2_code"], "ability": "math"}, fixture_context(pipeline))
    task = converted_task(pipeline, ROWS["eurus2_code"])
    assert [event.role for event in task.context.events] == ["system", "user"]
    assert grader_config(task)["test_cases"] == [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]


def eurus2_stdin_row(statement: str) -> dict:
    return {**ROWS["eurus2_code"], "prompt": [{"role": "user", "content": statement}]}


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        ("Build a tree. If there are multiple answers, print any of them.", "any_valid_output"),
        ("Find the path with the minimum cost. If there are multiple answers, print any.", "any_valid_output"),
        ("If there are multiple answers, print any of them with the smallest first element.", "any_valid_output"),
        (
            "If there are multiple answers, print any of them. String a is lexicographically less than string b if a "
            "is a proper prefix of b.",
            "any_valid_output",
        ),
        ("Print the picture. It may not be unique. Any correct output will be accepted.", "any_valid_output"),
        (
            "Print the meetings. A solution exists for any valid input, and any correct output has at most 10^7 "
            "characters.",
            "any_valid_output",
        ),
        ("If possible, construct any valid sequence of moves.", "any_valid_output"),
        ("Print the distance. It is considered correct if its absolute error is below 1e-6.", "float_tolerance"),
        ("Your answer is considered correct if |a - b| <= 10^{-6}, where b is the jury's answer.", "float_tolerance"),
        (
            "Your answer will be considered correct if you output any suitable m such that 1 <= m <= 1000.",
            "any_valid_output",
        ),
        (
            "The answer will be considered correct if:\n\n* each line is a command;\n* there are at most 50 commands.",
            "any_valid_output",
        ),
        ("This is an interactive problem. Query the judge.", "interactive_problem"),
        (
            "This is an interactive problem. Unlike a non-interactive problem, flush after each query.",
            "interactive_problem",
        ),
        ("If there are several optimal solutions, he is fine with any of them.", "any_valid_output"),
        ("Your answer will be accepted if the absolute error is less than 10^\u22126.", "float_tolerance"),
        ("You don't need to read input. Complete the function sum2().", "function_template_with_example_tests"),
        (
            "You don't have to take any input. Just complete the provided function findExtra() that takes array A[], "
            "B[] and size of A[] and return the valid index (0 based indexing).",
            "function_template_with_example_tests",
        ),
        (
            "Example 1:\nInput:\nN = 5\nOutput:\n25\nYour Task:\nComplete the function square() which returns N * N.",
            "function_template_with_example_tests",
        ),
    ],
)
def test_eurus2_row_that_one_stored_output_cannot_check_is_rejected(statement, reason):
    result = convert_row(RECIPES["eurus2_code"], eurus2_stdin_row(statement))
    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.SOURCE_DEFECT, reason)


@pytest.mark.parametrize(
    "statement",
    [
        "Read two integers and print their sum. Do not print any extra spaces.",
        "If the answer is not unique, print the lexicographically smallest one.",
        "Complete the function add in the editor below.\n\nInput Format\n\nTwo integers.",
        "This is NOT an interactive problem. Read both integers and print their sum.",
        "Solve it as you would solve the usual, non-interactive problem: read the whole input, then print the sum.",
        "A bracket sequence is considered correct if inserting '1' and '+' makes it an expression. Print YES or NO.",
        "Read n and print n*n. Your answer will be considered correct if it equals n*n.",
        "Print YES if there is any valid solution, otherwise print NO.",
        'If the given grid can be achieved by any valid sequence of operations, output "Yes"; otherwise output "No".',
        "Print a/b with two digits after the point. Your answer is considered correct if it equals a/b.\n\n"
        "Example output: 0.50",
        "Complete the function solve() to read an integer and print its square.\n\n### Input\n\nOne integer n.",
        "Print YES if there are multiple edges between any pair of vertices, otherwise print NO.",
        "But if there are multiple cities in the sequence, then for any pair of adjacent cities c_i and c_{i + 1}, the "
        "condition c_{i + 1} - c_i = b_{c_{i + 1}} - b_{c_i} must hold. Print the maximum beauty value of a journey.",
        "Read two integers a and b. Print the absolute error |a-b| as an integer.",
        "You don't need to read input. Print 42.",
    ],
)
def test_eurus2_row_with_one_right_output_stays(statement):
    assert isinstance(convert_row(RECIPES["eurus2_code"], eurus2_stdin_row(statement)), TaskSpec)


def script_reward(task: TaskSpec, reply: str, tmp_path: Path) -> float:
    """Run the task's grade script with /tests and /app moved under ``tmp_path``."""
    tests, answer = tmp_path / "tests", tmp_path / "answer.txt"
    tests.mkdir()
    answer.write_text(reply)
    for resource in task.resources.verifier:
        (tests / resource.path).parent.mkdir(parents=True, exist_ok=True)
        (tests / resource.path).write_bytes(resource_bytes(resource))
    script = (tests / "grade.py").read_text()
    (tests / "grade.py").write_text(script.replace("/tests", str(tests)).replace("/app/answer.txt", str(answer)))
    result = subprocess.run([sys.executable, str(tests / "grade.py")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]
    return float(result.stdout.splitlines()[-1])


def eurus2_call_row(statement: str, function: str, inputs: list, outputs: list) -> dict:
    """A call-based Eurus-2 row in the APPS layout."""
    tests = {"fn_name": function, "inputs": inputs, "outputs": outputs}
    return {
        **ROWS["eurus2_code"],
        "prompt": [{"role": "user", "content": statement}],
        "reward_model": {"ground_truth": json.dumps(tests), "style": "rule"},
    }


EURUS2_ADD = ("Write add(a, b), which returns the sum.", "add", [[1, 2], [3, 4]], [[3], [7]])
EURUS2_SHOW = ("Write show(n), which returns n as a string.", "show", [[12], [7]], [["12"], ["7"]])
EURUS2_EVENS = ("Write evens(n), the even numbers below n.", "evens", [[4], [1]], [[0, 2], [0]])


@pytest.mark.parametrize(
    ("row", "code", "reward"),
    [
        (EURUS2_ADD, "def add(a, b):\n    return a + b", 1.0),
        (EURUS2_ADD, "def add(a, b):\n    return [a + b]", 0.0),
        (EURUS2_ADD, "def add(a, b):\n    return a - b", 0.0),
        (EURUS2_SHOW, "def show(n):\n    return str(n)", 1.0),
        (EURUS2_SHOW, "def show(n):\n    return n", 0.0),
        (EURUS2_EVENS, "def evens(n):\n    return list(range(0, n, 2))", 1.0),
    ],
)
def test_eurus2_call_based_row_pays_the_return_value(row, code, reward, tmp_path):
    """The stored outputs of add and show wrap each return value in a list; those of evens are the values themselves."""
    task = converted_task(RECIPES["eurus2_code"], eurus2_call_row(*row))
    assert script_reward(task, f"```python\n{code}\n```", tmp_path) == reward


@pytest.mark.parametrize(
    ("statement", "function"),
    [
        ("Return the sum of the address and two numbers.", "add"),
        (
            "Return the sum of two numbers.\n\nWrite Python code to solve the problem. "
            "Present the code in \n```python\nYour code\n```\nat the end.",
            "solve",
        ),
    ],
)
def test_eurus2_row_that_hides_the_called_function_is_rejected(statement, function):
    """The second statement ends with the sentence Eurus-2 closes every code prompt with."""
    row = eurus2_call_row(statement, function, [[1, 2]], [[3]])
    result = convert_row(RECIPES["eurus2_code"], row)
    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.SOURCE_DEFECT, "hidden_function_name")


def test_eurus2_call_row_with_an_integer_too_long_to_decode_is_rejected():
    """``json.loads`` raises a plain ``ValueError`` for an integer past Python's 4,300-digit conversion limit."""
    row = eurus2_call_row("Write big(), which returns a large number.", "big", [[]], [[0]])
    ground_truth = row["reward_model"]["ground_truth"].replace("[[0]]", f"[[{'9' * 5000}]]")
    row["reward_model"] = {**row["reward_model"], "ground_truth": ground_truth}
    result = convert_row(RECIPES["eurus2_code"], row)
    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.UNSUPPORTED, "unsupported_test_cases")


def test_rlvr_ifeval_task_gives_verifyit_normalized_constraints():
    task = converted_task(RECIPES["rlvr_ifeval"], ROWS["rlvr_ifeval"])
    assert isinstance(task.grader, ScriptGrader)
    assert grader_environment(task.grader) == fixture_context(RECIPES["rlvr_ifeval"]).grader_environment
    assert grader_config(task)["constraints"] == [{"name": "punctuation:no_comma", "params": {}}]


@pytest.mark.parametrize("as_list", [False, True])
def test_rlvr_ifeval_converter_rejects_response_language(as_list):
    descriptor = {"func_name": "validate_response_language", "language": "de"}
    ground_truth = [descriptor, {"func_name": "validate_no_commas"}] if as_list else descriptor
    row = {**ROWS["rlvr_ifeval"], "ground_truth": json.dumps(ground_truth)}
    result = convert_row(RECIPES["rlvr_ifeval"], row)
    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.UNSUPPORTED, "unsupported_ifeval_constraint")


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
    assert isinstance(task.grader, ScriptGrader)
    assert grader_config(task)["constraints"] == [
        {"name": "length_constraints:number_paragraphs", "params": {"num_paragraphs": 2}},
        {"name": "keywords:letter_frequency", "params": {"letter": "q", "let_frequency": 3, "let_relation": "at least"}},
    ]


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
