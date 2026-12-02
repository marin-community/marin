# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source symbolic comparison remains bounded in grading workers."""

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath

import pytest
from verifyit.grade import GradingInfraError
from verifyit.modes.grade_judge import BASE_URL_ENV, MODEL_ENV
from verifyit.spec import RUBRIC_LABELS, JudgeSpec

from taskcompendium.importers.evalchemy.grader import DEPENDENCIES, scorer_files
from taskcompendium.importers.evalchemy.scorers import minerva
from taskcompendium.importers.evalchemy.scorers.amc import grade_amc
from taskcompendium.importers.evalchemy.scorers.harness_generation import grade_harness_generation_candidate
from taskcompendium.importers.evalchemy.scorers.main import score
from taskcompendium.importers.evalchemy.scorers.math import grade_boxed_math
from taskcompendium.importers.evalchemy.scorers.minerva import is_equiv
from taskcompendium.importers.evalchemy.scorers.olympiad import grade_olympiad
from taskcompendium.importers.evaluation_harness import generation_document
from taskcompendium.runtime.resources import resource_bytes


def test_harness_math_symbolic_fallback_grades_correctly_in_a_worker_thread():
    answer = "1.2345678901234567"
    with ThreadPoolExecutor(max_workers=1) as workers:
        result = workers.submit(grade_harness_generation_candidate, "gsm8k", ((answer,),), "#### " + answer, "").result(
            timeout=15
        )
    assert result.reward == 1
    assert result.detail["metrics"] == {
        "exact_match,strict-match": 1.0,
        "exact_match,flexible-extract": 1.0,
    }


@pytest.mark.parametrize(
    ("response", "reference", "question", "extracted", "expected"),
    [
        (r"Reasoning considered 25. Final answer: \boxed{\$600}", "25", "How many TVs?", r"\$600", 0),
        (r"The answer is \boxed{11:30}", "11", "What is the time?", "11:30", 0),
        (r"The answer is \boxed{2:00}", "2", "What is the time?", "2:00", 1),
        (r"The answer is \boxed{\frac{1}{4}}", "25", "What percent?", r"\frac{1}{4}", 1),
        (r"The answer is \boxed{3 + 1}", "3", "How many?", "3 + 1", 0),
        (r"The answer is \boxed{3 + 1}", "4", "How many?", "3 + 1", 1),
        (r"The answer is \boxed{448 mL}", "448", "What volume?", "448 mL", 1),
    ],
)
def test_gsm8k_flexible_grader_preserves_complete_final_box(response, reference, question, extracted, expected):
    verdict = score(
        "harness_generation",
        {"profile": "gsm8k", "references": ((reference,),), "question": question},
        response,
    )
    assert verdict.detail["extracted"]["flexible-extract"] == extracted
    assert verdict.detail["metrics"]["exact_match,flexible-extract"] == expected
    assert verdict.reward == expected


@pytest.mark.parametrize(
    ("response", "reference", "question", "expected"),
    [
        ("#### 18.", "18", "How many apples?", 1),
        ("#### 0.25", "25", "What percentage of the watermelon does each adult get?", 1),
        ("#### 0.7", "70", "What is the school's overall pass rate?", 1),
        ("#### 0.5", "1", "How many apples?", 0),
        ("#### 9.1", "9", "How many apples?", 0),
    ],
)
def test_gsm8k_strict_match_uses_the_flexible_equivalence_rules(response, reference, question, expected):
    verdict = score(
        "harness_generation",
        {"profile": "gsm8k", "references": ((reference,),), "question": question},
        response,
    )
    metrics = verdict.detail["metrics"]
    assert (metrics["exact_match,strict-match"], metrics["exact_match,flexible-extract"]) == (expected, expected)


@pytest.mark.parametrize(
    ("response", "question", "answer", "reward"),
    [
        ("**Answer:** John is 45 miles from home at the end of 4 hours.", "How far?", "45", 1),
        ("Original price: $26.00.\nCheck: after the discount it costs $19.50.", "What was the price?", "26", 1),
        ("It takes **2 hours and 40 minutes**.", "How many minutes does it take?", "160", 1),
        ("The download took **2 hours and 40 minutes**.", "It runs at 2 GB/minute. How long does it take?", "160", 1),
        ("The download took **2 hours and 40 minutes**.", "It runs at 2 GB/minute. How many hours?", "160", 0),
        (
            "She pays **$255 per month**.\n\nThat's **$255 * 3 = $765 total**.",
            "How much will she pay each month?",
            "255",
            1,
        ),
        ("**Original price: $26.00** - the sale price is $19.50.", "What was the price?", "26", 1),
        ("Earlier estimate: 13.\n**Answer: 12 years** (the next year is year 13).", "How many years?", "13", 0),
        (
            "9 eggs remain.\n\nVerification: 9 + 3 + 4 = 16.\n\nShe sells 9 * $2 = $18. The answer is 18.",
            "How much?",
            "18",
            1,
        ),
        ("She has 9 eggs left (check: 3 + 4 + 9 = 16) and earns $18 per day.", "How much?", "18", 1),
        ("**Double-check:** 3 + 4 + 9 = 16 eggs total.\n\nSo the final answer is 18.", "How much?", "18", 1),
        ("She earns $18 per day.\n\nCheck: 9 + 3 + 4 = 16.", "How much?", "18", 1),
        ("She earns $18 per day (check: 9 + 3 + 4 = 16).", "How much?", "18", 1),
    ],
)
def test_gsm8k_flexible_extract_prefers_the_conclusion(response, question, answer, reward):
    verdict = grade_harness_generation_candidate("gsm8k", ((answer,),), response, question)
    assert verdict.reward == reward


@pytest.mark.parametrize(
    ("question", "aliases", "reply", "expected"),
    [
        ("Who was the Georgia Peach?", ["Tyrus Raymond Cobb"], "Tyrus Raymond  Cobb", 1),
        (
            "Which musician founded the Red Hot Peppers?",
            ["Ferdinand %22Jelly Roll%22 Morton"],
            'Ferdinand "Jelly Roll" Morton',
            1,
        ),
        ("Which movie?", ["Dark Blood"], 'Dark Blood"Answer: Dark Blood"', 1),
        ("Which movie?", ["Dark Blood"], 'Dark Blood"Answer: Other Movie"', 0),
        (
            "What is the name of Terence and Shirley Conran's dress designer son?",
            ["Jasper", "Youngite"],
            "Jasper Conran",
            1,
        ),
        ("What is the name of Terence and Shirley Conran's dress designer son?", ["Jasper", "Youngite"], "Youngite", 0),
        ("What was Walter Matthau's first movie?", ["The Kentuckian"], "The Kentuckian (1955)", 1),
        ("What was Walter Matthau's first movie?", ["The Kentuckian"], "The Kentuckian (1975)", 0),
        ("Which movie?", ["Dark Blood"], "Not Dark Blood", 0),
    ],
)
def test_triviaqa_compares_complete_answers_with_corrected_aliases(question, aliases, reply, expected):
    document = generation_document({"question": question, "answer": {"aliases": aliases}}, "triviaqa")
    verdict = grade_harness_generation_candidate("triviaqa", document.references, f"Answer: {reply}", question)
    assert verdict.detail["metrics"]["exact_match,extract_answer"] == expected


# Under the antlr 4.11 pin, latex2sympy2_extended 1.11.0 from PyPI raises on every percent number, and
# these scorers compared the raw text: \boxed{10\%} scored 0 against MATH500's reference 10.
@pytest.mark.parametrize(
    ("scorer", "config", "response", "reward"),
    [
        ("boxed_math", {"expected": "10"}, r"The area decreases by $\boxed{10\%}$.", 1),
        ("boxed_math", {"expected": r"20\%"}, r"\boxed{0.2}", 1),
        ("boxed_math", {"expected": r"20\%"}, r"\boxed{\frac{1}{5}}", 1),
        ("boxed_math", {"expected": r"20\%"}, r"\boxed{0.21}", 0),
        ("olympiad", {"expected": [r"20\%"], "judged": False}, r"\boxed{0.2}", 1),
    ],
)
def test_source_math_scorers_read_percentages(scorer, config, response, reward):
    assert score(scorer, config, response).reward == reward


def test_minerva_math_verify_metric_reads_a_percent_solution():
    document = {"solution": r"So the rate is $\boxed{7\%}$."}
    response = "Final Answer: The final answer is $0.07$. I hope it is correct."
    assert score("minerva_math", {"document": document}, response).detail["metrics"]["math_verify,none"] == 1


@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.parametrize(
    "candidate",
    [
        pytest.param(r"9^{9^{9}}", id="timeout"),
        pytest.param(r"(2^{1100})!", id="recursion-limit"),
    ],
)
def test_minerva_symbolic_limits_are_nonmatches(threaded, candidate):
    if threaded:
        with ThreadPoolExecutor(max_workers=1) as workers:
            result = workers.submit(is_equiv, candidate, "2").result(timeout=45)
    else:
        result = is_equiv(candidate, "2")
    assert result is False


def test_minerva_unexpected_sympy_error_does_not_score_as_wrong(monkeypatch):
    def fail(_expression):
        raise RuntimeError("sympy unavailable")

    monkeypatch.setattr(minerva.sympy, "simplify", fail)
    with pytest.raises(RuntimeError, match="sympy unavailable"):
        is_equiv(r"\sqrt{4}", "2")


@pytest.mark.slow
@pytest.mark.timeout(90)
def test_minerva_concurrent_workers_complete_symbolic_matches():
    with ThreadPoolExecutor(max_workers=48) as workers:
        results = list(workers.map(is_equiv, [r"\sqrt{4}"] * 48, ["2"] * 48))
    assert results == [True] * 48


def test_minerva_worker_crash_remains_an_infrastructure_failure(tmp_path, monkeypatch):
    (tmp_path / "sitecustomize.py").write_text("import os; os._exit(23)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with ThreadPoolExecutor(max_workers=1) as workers:
        with pytest.raises(GradingInfraError):
            workers.submit(is_equiv, r"\sqrt{4}", "2").result(timeout=45)


# The reference of OlympiadBench id 1122: a relation without free symbols.
RELATION = r"I_{e}(0)=\gamma I_{i}(0)"
GRADERS = {
    "olympiad": lambda reference, response: grade_olympiad((reference,), response),
    "boxed_math": grade_boxed_math,
}


@pytest.mark.parametrize(
    ("reference", "candidate", "correct"),
    [
        # Equations that solve to no value, and other relations without free symbols, do not match.
        (RELATION, "x = x", False),
        (RELATION, "x = x + 1", False),
        (RELATION, r"I_{i}(0) = I_{e}(0)", False),
        ("3 = 4", "1 = 2", False),
        # The reference's own relation matches, either way round.
        (RELATION, r"I_{e}(0)=\gamma I_{i}(0)", True),
        (RELATION, r"\gamma I_{i}(0) = I_{e}(0)", True),
        # Other references still go through math-verify.
        ("x=1", "x = 1", True),
        ("42", "42", True),
        ("0.5", r"\frac{1}{2}", True),
    ],
)
@pytest.mark.parametrize("grade", GRADERS.values(), ids=GRADERS.keys())
def test_symbol_free_relation_reference_matches_only_its_own_relations(grade, reference, candidate, correct):
    assert grade(reference, rf"The answer is \boxed{{{candidate}}}.").reward == float(correct)


BOXED_GRADERS = {
    **GRADERS,
    "amc": grade_amc,
}


@pytest.mark.parametrize(
    "response",
    [
        # OlympiadBench's prompt ends with this instruction, which models quote while reasoning.
        "The prompt says: Mark your solution with \\boxed\nAnswer:\nSo the value is 42.\n\\boxed{42}",
        "I'll put the result in \\boxed{} at the end. 6 * 7 = 42, so \\boxed{42}",
        "Maybe \\boxed{7}? No: 6 * 7 = 42.</think>The answer is \\boxed{42}.",
        "Maybe \\boxed{7}? No: 6 * 7 = 42.<|end_think|>The answer is \\boxed{42}.",
        "First guess: \\boxed 7$. Checking, 6 * 7 = 42, so \\boxed{42}",
        "First guess: \\boxed{7}. Checking, 6 * 7 = 42, so $\\boxed 42$",
    ],
)
@pytest.mark.parametrize("grade", BOXED_GRADERS.values(), ids=BOXED_GRADERS.keys())
def test_boxed_answer_is_the_final_answers_last_box(grade, response):
    assert grade("42", response).reward == 1


@pytest.mark.parametrize("grade", BOXED_GRADERS.values(), ids=BOXED_GRADERS.keys())
def test_earlier_box_is_not_the_answer(grade):
    assert grade("42", "Maybe \\boxed 42$ is it. No: 6 * 7 = 42 is wrong, so \\boxed{7}").reward == 0


@pytest.mark.parametrize("grade", BOXED_GRADERS.values(), ids=BOXED_GRADERS.keys())
def test_box_inside_reasoning_is_not_an_answer(grade):
    assert grade("42", "Maybe \\boxed{42}? No, 6 * 7 is not it.</think>The answer is 7.").reward == 0


@pytest.mark.parametrize("scorer", sorted(DEPENDENCIES))
def test_scorer_package_ships_every_module_its_files_import(scorer):
    # main.py imports each scorer's module only when that scorer runs, so it is not checked here.
    shipped = {resource.path.removeprefix("source_grader/"): resource for resource in scorer_files(scorer)}
    for path, resource in shipped.items():
        if not path.endswith(".py") or path == "main.py":
            continue
        package = PurePosixPath(path).parent
        for node in ast.walk(ast.parse(resource_bytes(resource))):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                for name in [node.module] if node.module else [alias.name for alias in node.names]:
                    assert str(package / (name.replace(".", "/") + ".py")) in shipped, f"{path} imports {name}"


def test_judged_olympiad_sends_an_unmatched_boxed_answer_to_the_supplied_judge(judge_server, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv(BASE_URL_ENV, f"http://127.0.0.1:{judge_server.server_port}/v1")
    monkeypatch.setenv(MODEL_ENV, "fixture-judge")
    judge = JudgeSpec(
        references=("1/2",),
        rubric=RUBRIC_LABELS,
        exact_gate=False,
        prompt_template="Reference: {reference}\nCandidate: {candidate}",
        label_scores={"PASS": 1.0, "FAIL": 0.0},
    )
    verdict = score("olympiad", {"expected": ["1/2"], "judged": True}, r"The answer is \boxed{one half}", judge)
    assert (verdict.reward, verdict.detail["method"], verdict.detail["extracted"]) == (1.0, "llm_judge", "one half")
    [request] = judge_server.requests
    assert request["messages"][-1]["content"] == "Reference: 1/2\nCandidate: one half"
