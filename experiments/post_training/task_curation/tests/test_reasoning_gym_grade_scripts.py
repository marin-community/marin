# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shipped Reasoning Gym scripts at their numeric-output boundary."""

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import reasoning_gym

from experiments.post_training.task_curation.datasets.reasoning_gym import generate

ROOT = Path(__file__).resolve().parents[4]
PROSE = "I need to find the prime factorization of 835."
GRADE_SCRIPT = "reasoning_gym_grade.py"
SCRIPT_PATHS = (
    ROOT / "experiments/post_training/task_curation/datasets/reasoning_gym" / GRADE_SCRIPT,
    ROOT / "experiments/post_training/task_curation/datasets/nemotron_ultra" / GRADE_SCRIPT,
)
SCRIPT_RUNNER = """
import importlib.util
import sys
from pathlib import Path

script_path, config_path, answer_path = map(Path, sys.argv[1:4])
bad_reference = sys.argv[4] == "bad_reference"
bad_reply = sys.argv[5]
failure = sys.argv[6]
sys.path.insert(0, str(script_path.parent))
sys.path.insert(0, str(script_path.parent / "scorers"))
spec = importlib.util.spec_from_file_location("shipped_reasoning_gym_grade", script_path)
assert spec is not None and spec.loader is not None
grader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grader)
grader.CONFIG = config_path
grader.ANSWER = answer_path
real_score = grader.score_reasoning_gym_answer

def score(dataset, entry, candidate):
    if candidate == bad_reply:
        if failure == "invalid_task":
            entry["metadata"].pop("example_answer", None)
            return real_score(dataset, entry, candidate)
        raise RuntimeError("scorer could not parse candidate")
    if bad_reference and candidate == entry["answer"]:
        return 0.0
    return real_score(dataset, entry, candidate)

grader.score_reasoning_gym_answer = score
grader.main()
"""


def contract_for(script: Path, task: str) -> dict:
    seed = generate.task_seed(task)
    dataset = reasoning_gym.create_dataset(task, size=generate.ROWS_PER_TASK, seed=seed)
    if script.parent.name == "nemotron_ultra":
        return generate.encoded(dataset[0])
    return {
        "entry": generate.encoded(dataset[0]),
        "generation": {
            "task": task,
            "seed": seed,
            "index": 0,
            "config": generate.encoded(dataclasses.asdict(dataset.config)),
            "python_hash_seed": 0,
        },
    }


def run_script(script, contract, answer, tmp_path, *, bad_reference=False, failure=""):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"contract": contract}))
    answer_path = tmp_path / "answer.txt"
    answer_path.write_text(answer)
    return subprocess.run(
        [
            sys.executable,
            "-c",
            SCRIPT_RUNNER,
            str(script),
            str(config_path),
            str(answer_path),
            "bad_reference" if bad_reference else "valid_reference",
            PROSE if failure else "",
            failure,
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONHASHSEED": "0"},
        check=False,
    )


@pytest.mark.parametrize("script", SCRIPT_PATHS, ids=("generated", "nemotron_ultra"))
@pytest.mark.parametrize(
    ("task", "candidate", "bad_reference", "failure", "expected_reward", "expected_error"),
    [
        ("prime_factorization", PROSE, False, "runtime_error", 0.0, None),
        ("prime_factorization", "reference", False, "runtime_error", 1.0, None),
        ("prime_factorization", PROSE, True, "runtime_error", None, "ValueError"),
        ("propositional_logic", PROSE, False, "invalid_task", None, "InvalidTask"),
    ],
    ids=("unparseable_candidate", "valid_answer", "broken_reference", "invalid_task_with_null_answer"),
)
def test_reasoning_gym_grade_script_scores_or_reports_task_errors(
    script, task, candidate, bad_reference, failure, expected_reward, expected_error, tmp_path
):
    contract = contract_for(script, task)
    entry = contract.get("entry", contract)
    answer = entry["answer"] if candidate == "reference" else candidate
    result = run_script(script, contract, answer, tmp_path, bad_reference=bad_reference, failure=failure)
    if expected_error is not None:
        assert result.returncode != 0 and not result.stdout.strip(), result.stderr
        assert expected_error in result.stderr
    else:
        output = result.stdout.strip().splitlines()
        assert result.returncode == 0 and len(output) == 1, result.stderr
        assert float(output[0]) == expected_reward


@pytest.mark.parametrize("script", SCRIPT_PATHS, ids=("generated", "nemotron_ultra"))
@pytest.mark.parametrize(
    ("task", "reply", "reward"),
    [
        ("game_of_life", "```json\n{answer}\n```", 1.0),
        ("game_of_life", "Final answer:\n```\n{answer}\n```", 1.0),
        ("game_of_life", "## Answer\n<answer>\n```json\n{answer}\n```\n</answer>", 1.0),
        ("simple_equations", r"Final answer: \boxed{{{answer}}}", 1.0),
        ("simple_equations", "**Final Answer:** <answer>{answer}</answer>", 1.0),
        ("simple_equations", "## Answer\n\\boxed{{{answer}}}", 1.0),
        ("simple_equations", r"<answer>\boxed{{{answer}}}</answer>", 1.0),
        ("simple_equations", r"Therefore, the answer is \boxed{{{answer}}}.", 1.0),
        ("simple_equations", r"Final answer: \boxed{{{answer}}}.", 1.0),
        ("simple_equations", "<answer>{answer}</answer>.", 1.0),
        ("simple_equations", "## Answer\n\\boxed{{{answer}}}\n\n## Why\nSolving for x gives this value.", 1.0),
        ("ab", "## Answer\n\\boxed{{{answer}}}\n\n## Why\n\\boxed{{#A}}", 0.0),
        ("game_of_life", "```json\n{answer}\n```\n```json\n[[0]]\n```", 0.0),
        ("ab", "No neighbor pair can be rewritten now.\nFinal state: {answer}", 1.0),
        ("ab", "No neighbor pair can be rewritten now.\n{answer}\n\n", 1.0),
        ("ab", "#A\n{answer}", 0.0),
        ("ab", "It could be #A.\nFinal state: {answer}", 0.0),
        ("ab", "Answer: #A\nAnswer: {answer}", 0.0),
        ("ab", "<answer>#A</answer>\n<answer>{answer}</answer>", 0.0),
        ("ab", "Final state: #A\n<answer>{answer}</answer>", 0.0),
        ("ab", r"Final state: \boxed{{#A}} \boxed{{{answer}}}", 0.0),
    ],
    ids=[
        "fenced-grid",
        "labelled-fenced-grid",
        "heading-with-tagged-fenced-grid",
        "labelled-box",
        "bold-label-with-tag",
        "heading-with-box",
        "tag-with-box",
        "prose-ending-in-box-with-period",
        "labelled-box-with-period",
        "tag-with-period",
        "heading-with-box-and-explanation-section",
        "competing-box-in-later-section",
        "two-fenced-grids",
        "labelled-final-state",
        "bare-final-state",
        "two-bare-states",
        "alternative-in-prose",
        "two-labels",
        "two-answer-blocks",
        "competing-label-value-and-tag",
        "label-with-two-boxes",
    ],
)
def test_reasoning_gym_script_accepts_one_formatted_answer(script, task, reply, reward, tmp_path):
    contract = contract_for(script, task)
    entry = contract.get("entry", contract)
    result = run_script(script, contract, reply.format(answer=entry["answer"]), tmp_path)
    assert result.returncode == 0, result.stderr
    assert float(result.stdout.strip()) == reward


@pytest.mark.parametrize("script", SCRIPT_PATHS, ids=("generated", "nemotron_ultra"))
def test_reasoning_gym_script_rejects_a_grid_with_extra_rows(script, tmp_path):
    contract = contract_for(script, "game_of_life")
    grid = json.loads(contract.get("entry", contract)["answer"])
    result = run_script(script, contract, "```json\n" + json.dumps(grid + grid) + "\n```", tmp_path)
    assert result.returncode == 0, result.stderr
    assert float(result.stdout.strip()) == 0.0
