# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from taskcompendium.models import verifyit_spec
from verifyit.spec import JudgeSpec

from experiments.post_training.task_curation.datasets.nemotron_math_proofs import (
    CONCISE_PROOF_INSTRUCTION,
    JUDGE_INCOMPLETE_RETRY_TOKENS,
    JUDGE_MAX_COMPLETION_TOKENS,
    PROOF_CRITERION,
    extract_math_proof_problem,
    repair_math_proof_row,
    repair_math_proof_task,
)


def test_repaired_prompt_and_grader_keep_the_whole_problem() -> None:
    prefix = "Your final solution should be exceptionally comprehensive.\n" * 80
    problem = "Let $ABC$ be a triangle with circumcenter $O$. Prove that $OM$ is tangent to $\\omega$."
    prompt, grader = repair_math_proof_task(f"{prefix}\n## Problem\n{problem}")

    assert prompt == f"{CONCISE_PROOF_INSTRUCTION}\n\n## Problem\n{problem}"
    spec = verifyit_spec(grader)
    assert isinstance(spec, JudgeSpec)
    assert spec.question == prompt
    assert spec.criteria == (PROOF_CRITERION,)
    assert spec.max_completion_tokens == JUDGE_MAX_COMPLETION_TOKENS
    assert spec.incomplete_retry_tokens == JUDGE_INCOMPLETE_RETRY_TOKENS


def test_repaired_grader_question_is_not_truncated_at_3000_characters() -> None:
    problem = "x" * 3500
    prompt, grader = repair_math_proof_task(f"boilerplate\n## Problem\n{problem}")

    assert extract_math_proof_problem(f"boilerplate\n## Problem\n{problem}") == problem
    assert problem in prompt
    assert problem in verifyit_spec(grader).question


@pytest.mark.parametrize("task", ["", "no problem marker", "## Problem\n   "])
def test_extract_problem_rejects_missing_statement(task: str) -> None:
    with pytest.raises(ValueError, match="Math-proof task has no nonempty"):
        extract_math_proof_problem(task)


def test_repair_row_replaces_task_and_grader_only() -> None:
    problem = "Prove that for positive $a,b,c$, $a/b+b/c+c/a\\ge 3$."
    row = {
        "POOL_TASK_KEY": "source:1",
        "TASK": f"upstream instructions\n## Problem\n{problem}",
        "GRADER": '{"kind":"verifyit","mode":"judge"}',
        "LICENSE": "cc-by-4.0",
    }
    repaired = repair_math_proof_row(row)

    assert repaired["POOL_TASK_KEY"] == row["POOL_TASK_KEY"]
    assert repaired["LICENSE"] == row["LICENSE"]
    prompt, grader = repair_math_proof_task(row["TASK"])
    assert repaired["TASK"] == prompt
    assert repaired["GRADER"] == grader.model_dump_json()
