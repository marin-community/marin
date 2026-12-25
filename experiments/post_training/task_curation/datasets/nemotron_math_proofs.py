# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired task wrapper and judge grader for nvidia/Nemotron-Math-Proofs-v3-RL.

The upstream release embeds a NeMo Gym prover prompt that asks for an exceptionally
comprehensive solution plus a detailed self-evaluation and boxed self-score. Its own
grader strips the self-evaluation, caps the solution at 40,000 characters and the
self-evaluation at 20,000 characters, and sends the problem and solution to a
reference-free 0/0.5/1 proof-verifier judge.

The #155 conversion kept the upstream boilerplate as the solver prompt and copied
only the first 3,000 characters into the judge question. The boilerplate alone is
4,279 characters, so the judge never saw the problem statement. This module binds a
concise proof-only prompt and a checklist judge question containing the whole
problem, with enough judge completion budget for proof grading.
"""

from collections.abc import Mapping

from taskcompendium.models import VerifyitGrader

PROBLEM_SEPARATOR = "## Problem\n"
CONCISE_PROOF_INSTRUCTION = (
    "Give a rigorous, concise proof. Choose one promising approach and present the complete proof "
    "in the final answer."
)
PROOF_CRITERION = (
    "The response gives a mathematically valid, complete proof of the problem as stated, addressing "
    "every part of the problem without fatal errors or severe logical gaps."
)
JUDGE_MAX_COMPLETION_TOKENS = 16384
JUDGE_INCOMPLETE_RETRY_TOKENS = 32768


def extract_math_proof_problem(task: str) -> str:
    """Return the complete problem statement from an upstream prover prompt."""
    _, separator, problem = task.rpartition(PROBLEM_SEPARATOR)
    problem = problem.strip()
    if not separator or not problem:
        raise ValueError(f"Math-proof task has no nonempty {PROBLEM_SEPARATOR!r} statement")
    return problem


def math_proof_prompt(task: str) -> str:
    """Build the concise proof-only prompt for an upstream task."""
    return f"{CONCISE_PROOF_INSTRUCTION}\n\n{PROBLEM_SEPARATOR}{extract_math_proof_problem(task)}"


def math_proof_grader(prompt: str) -> VerifyitGrader:
    """Build a proof judge whose question carries the full prompt and problem."""
    return VerifyitGrader(
        mode="judge",
        parameters={
            "rubric": "checklist",
            "question": prompt,
            "criteria": [PROOF_CRITERION],
            "max_completion_tokens": JUDGE_MAX_COMPLETION_TOKENS,
            "incomplete_retry_tokens": JUDGE_INCOMPLETE_RETRY_TOKENS,
        },
    )


def repair_math_proof_task(task: str) -> tuple[str, VerifyitGrader]:
    """Return the repaired solver prompt and judge grader for an upstream task."""
    prompt = math_proof_prompt(task)
    return prompt, math_proof_grader(prompt)


def repair_math_proof_row(row: Mapping[str, str]) -> dict[str, str]:
    """Repair the TASK and GRADER columns of one seed-task pool row."""
    prompt, grader = repair_math_proof_task(row["TASK"])
    return {**row, "TASK": prompt, "GRADER": grader.model_dump_json()}
