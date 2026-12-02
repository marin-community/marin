# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
from pathlib import Path

import pytest
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import resource_bytes
from verifyit.grade import InvalidTask

from experiments.post_training.long_loop.polaris_repair import GRADER_ENVIRONMENT, with_final_text_grader
from experiments.post_training.task_curation.images.build import EnvironmentArtifact, identity_digest

FIXTURE = Path(__file__).with_name("fixtures") / "polaris_plain_task.json"
REVIEW_CASES = json.loads((Path(__file__).with_name("fixtures") / "polaris_review_regressions.json").read_text())
BUILT = EnvironmentArtifact(path="s3://fixture/polaris-grader", identity=identity_digest(GRADER_ENVIRONMENT))


def retained_task() -> TaskSpec:
    return TaskSpec.model_validate_json(FIXTURE.read_bytes())


def staged_score(task: TaskSpec, directory: Path, monkeypatch):
    directory.mkdir()
    for item in task.resources.verifier:
        path = directory / item.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resource_bytes(item))
    monkeypatch.syspath_prepend(str(directory))
    return runpy.run_path(str(directory / "grade.py"))["score"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("63", 1.0), (r"\boxed{63}", 1.0), ("62", 0.0), ("", 0.0), (r"\boxed{63", 0.0)],
)
def test_final_text_reward_repairs_retained_format_gate(answer, expected, tmp_path, monkeypatch):
    pytest.importorskip("pylatexenc")
    task = retained_task()
    contract = json.loads(next(resource_bytes(item) for item in task.resources.verifier if item.path == "config.json"))
    legacy = staged_score(task, tmp_path / "legacy", monkeypatch)
    repaired = staged_score(with_final_text_grader(task, BUILT), tmp_path / "repaired", monkeypatch)
    assert legacy(answer, contract) == 0.0
    assert repaired(answer, contract) == expected


def test_format_repair_preserves_source_content_and_requires_a_new_artifact():
    task = retained_task()
    original = task.model_dump()
    repaired = with_final_text_grader(task, BUILT)
    assert task.model_dump() == original
    assert repaired.id == task.id and repaired.source == task.source and repaired.context == task.context
    assert repaired.grader.environment.packages_lock == BUILT.lock_url
    assert repaired.grader.model_copy(update={"environment": task.grader.environment}) == task.grader
    assert (
        repaired.grader.environment.model_copy(update={"packages_lock": task.grader.environment.packages_lock})
        == task.grader.environment
    )
    before = {item.path: resource_bytes(item) for item in task.resources.verifier}
    after = {item.path: resource_bytes(item) for item in repaired.resources.verifier}
    assert all(after[path] == data for path, data in before.items() if path != "grade.py")
    with pytest.raises(ValueError, match=r"different grade\.py"):
        with_final_text_grader(repaired, BUILT)


def test_final_text_reward_does_not_grade_a_box_from_the_question(tmp_path, monkeypatch):
    task = with_final_text_grader(retained_task(), BUILT)
    repaired = staged_score(task, tmp_path / "grader", monkeypatch)
    contract = {"problem": r"A question containing </think>\boxed{63}", "answer": "63"}
    assert repaired("62", contract) == 0.0


@pytest.mark.parametrize(("reference", "wrong", "legacy_reward"), [("pop", "ppo", 1.0), ("red", "der", 0.0)])
def test_categorical_answers_are_not_symbolic_products(reference, wrong, legacy_reward, tmp_path, monkeypatch):
    pytest.importorskip("pylatexenc")
    task = retained_task()
    legacy = staged_score(task, tmp_path / "legacy", monkeypatch)
    repaired = staged_score(with_final_text_grader(task, BUILT), tmp_path / "repaired", monkeypatch)
    contract = {"problem": "Name the category.", "answer": reference}
    assert legacy(r"</think>\boxed{" + wrong + "}", contract) == legacy_reward
    assert repaired(wrong, contract) == 0.0
    assert repaired(reference, contract) == 1.0


@pytest.mark.parametrize(
    ("answer", "reference", "problem", "expected"),
    [
        (r"<think>Maybe 62.</think>\boxed{63}", "63", "Compute the count.", 1.0),
        (r"<|start_think|>Maybe 62.<|end_think|>\boxed{63}", "63", "Compute the count.", 1.0),
        (r"<|start_think|>Maybe \boxed{63}", "63", "Compute the count.", 0.0),
        ("√7", r"\sqrt{7}", "Compute the product.", 1.0),
        ("√8", r"\sqrt{7}", "Compute the product.", 0.0),
        ("12000 km", "12000", "The cities are 4000 km and 5000 km apart.", 1.0),
        ("12000 m", "12000", "The cities are 4000 km and 5000 km apart.", 0.0),
        ("12000 km", "12000", "Distances are given in km and m.", 0.0),
        (r"The area is \(\frac{\sqrt{2}}{2}a^2\).", r"\dfrac{\sqrt{2}}{2} a^2", "Find the area.", 1.0),
        (r"The area is \(\frac{\sqrt{3}}{2}a^2\).", r"\dfrac{\sqrt{2}}{2} a^2", "Find the area.", 0.0),
        ("An earlier bound is 654. Hence the maximum is 655.", "655", "Find the maximum.", 1.0),
        ("An earlier bound is 655. Hence the maximum is 654.", "655", "Find the maximum.", 0.0),
        (r"The area of \(A_1B_1C_1D_1\) is \(5S\).", "5S", "Find the area.", 1.0),
        (r"The area of \(A_1B_1C_1D_1\) is \(6S\).", "5S", "Find the area.", 0.0),
        ("The answer is not 63.", "63", "Find the count.", 0.0),
        (r"The answer is not \boxed{63}.", "63", "Find the count.", 0.0),
        ("It is not true that the answer is 63.", "63", "Find the count.", 0.0),
        ("The answer is 62 or 63.", "63", "Find the count.", 0.0),
        ("The average will increase by 1.2 points.", "-1.2", "What is the change in the average?", 0.0),
        ("The average will decrease by 1.3 points.", "-1.2", "What is the change in the average?", 0.0),
        ("The average will not decrease by 1.2 points.", "-1.2", "What is the change in the average?", 0.0),
        ("a=2, d=3", "2", r"Find \(d\).", 0.0),
        ("d=2, d=3", "2", r"Find \(d\).", 0.0),
        ("a=2", "2", r"Find \(d\).", 0.0),
        ("d=not 2", "2", r"Find \(d\).", 0.0),
        (r"a=\boxed{2}, d=3", "2", r"Find \(d\).", 0.0),
        ("21\n\n**Justification:**\nThe answer is 22.", "21", "Find the maximum count.", 0.0),
        ("The probability is exactly 1/3.", "1/2", "Find the probability.", 0.0),
        ("The answer is not exactly 1/2.", "1/2", "Find the probability.", 0.0),
        (r"\[2\] Earlier work. \[3\] This completes the proof.", "2", "Prove the result.", 0.0),
        (r"\[3\] Earlier work. \[2\] This completes the proof.", "2", "Prove the result.", 1.0),
        ("A", r"\textbf{(A)}{-}z", r"Choose: $\textbf{(A) }{-}z \qquad \textbf{(B) }{-}1$", 1.0),
        ("B", r"\textbf{(A)}{-}z", r"Choose: $\textbf{(A) }{-}z \qquad \textbf{(B) }{-}1$", 0.0),
        ("\\frac{1+\\sqrt{3}}{2}", "1+\\frac{\\sqrt{3}}{2}", "Evaluate.", 0.0),
        ("\\frac{1+\\sqrt{3}}{2}", "\\frac{\\sqrt{3}+1}{2}", "Evaluate.", 1.0),
    ],
)
def test_final_claim_extraction_stays_independent_of_the_reference(
    answer, reference, problem, expected, tmp_path, monkeypatch
):
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    assert repaired(answer, {"problem": problem, "answer": reference}) == expected


def test_multiline_display_keeps_a_final_answer(tmp_path, monkeypatch):
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    assert repaired("The radius is 2.\n\\[\nr=2.\n\\]", {"problem": "Find the radius.", "answer": "2"}) == 1.0


def test_explicit_answer_before_explanation_is_retained(tmp_path, monkeypatch):
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    answer = (
        "The maximum count is 16. A length of 16 is possible, but no length of 17 or greater satisfies the conditions."
    )
    assert repaired(answer, {"problem": "Find the maximum count.", "answer": "16"}) == 1.0


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("The maximum count is 17. A length of 16 is possible, but it is not maximal.", 0.0),
        ("The maximum count is 16. The maximum count is 17.", 0.0),
        ("The maximum count is 17. The maximum count is 16.", 1.0),
        ("The maximum count is not 16. A length of 16 is impossible.", 0.0),
        ("The previous upper bound is 17. The previous lower bound is 15.\n\n16", 1.0),
        ("The previous upper bound is 16.\n\n17", 0.0),
    ],
)
def test_opening_claim_does_not_select_a_matching_explanatory_number(answer, expected, tmp_path, monkeypatch):
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    assert repaired(answer, {"problem": "Find the maximum count.", "answer": "16"}) == expected


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            case,
            id=case["case_id"],
            marks=(
                pytest.mark.xfail(strict=True, reason="#12386: semantic or partial-reference target unresolved")
                if case["case_id"] in {"49484db9029d", "69eac79fc55d"}
                else ()
            ),
        )
        for case in REVIEW_CASES
        if case["status"] == "reviewed_pass"
    ],
)
def test_reviewed_final_answers_receive_their_reward(case, tmp_path, monkeypatch):
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    assert repaired(case["answer"], {"problem": case["problem"], "answer": case["reference"]}) == case["expected"]


def test_malformed_retained_reference_stays_unscored(tmp_path, monkeypatch):
    case = next(case for case in REVIEW_CASES if case["status"] == "invalid_reference")
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    with pytest.raises(InvalidTask):
        repaired(case["answer"], {"problem": case["problem"], "answer": case["reference"]})


@pytest.mark.parametrize(
    ("answer", "problem", "reference"),
    [
        ("2", r"Choose: $\textbf{(A) }1 \qquad \textbf{(B) }2$", r"\textbf{(A)}2"),
        ("ppo", r"Choose: $\textbf{(A) }pop \qquad \textbf{(B) }ppo$", r"\textbf{(A)}ppo"),
        ("3", r"Choose: $\textbf{(A)}1 \qquad \textbf{(B)}2$", r"\textbf{(C)}3"),
    ],
)
def test_choice_reference_must_match_its_declared_option(answer, problem, reference, tmp_path, monkeypatch):
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    assert repaired(answer, {"problem": problem, "answer": reference}) == 0.0


def test_empty_response_cannot_hide_a_malformed_reference(tmp_path, monkeypatch):
    case = next(case for case in REVIEW_CASES if case["status"] == "invalid_reference")
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    with pytest.raises(InvalidTask):
        repaired("", {"problem": case["problem"], "answer": case["reference"]})


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("A=1, B=7, C=4, D=6, E=8, F=9, G=3, H=2, I=5.", 1.0),
        ("I=5; H=2; G=3; F=9; E=8; D=6; C=4; B=7; A=1", 1.0),
        ("A=7, B=1, C=4, D=6, E=8, F=9, G=3, H=2, I=5", 0.0),
        ("A=1, B=7, C=4, D=8, E=6, F=9, G=3, H=2, I=5", 0.0),
        ("A=1, B=7, C=4, D=6, E=8, F=3, G=9, H=2, I=5", 0.0),
        ("A=1, B=7, C=4, D=6, E=8, F=9, G=3, H=2, I=2", 0.0),
        ("A=1, B=7, C=4, D=6, E=8, F=9, G=3, H=2", 0.0),
        ("A=1, A=1, B=7, C=4, D=6, E=8, F=9, G=3, H=2, I=5", 0.0),
        ("A=0, B=7, C=4, D=6, E=8, F=9, G=3, H=2, I=5", 0.0),
        ("A=1, B=7, C=4, D=6, E=8, F=9, G=3, H=2, I=10", 0.0),
        ("Not A=1, B=7, C=4, D=6, E=8, F=9, G=3, H=2, I=5", 0.0),
        ("93-68=25", 1.0),
        ("65-38=27", 0.0),
        ("93-68=24", 0.0),
        ("A=1", 0.0),
        ("", 0.0),
        ("<|start_think|>A=1, B=7, C=4, D=6, E=8, F=9, G=3, H=2, I=5", 0.0),
    ],
)
def test_digit_assignments_check_every_stated_constraint(answer, expected, tmp_path, monkeypatch):
    case = next(case for case in REVIEW_CASES if case["case_id"] == "9627bad7da0c")
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    assert repaired(answer, {"problem": case["problem"], "answer": case["reference"]}) == expected


def test_digit_constraint_check_follows_renamed_letters_without_the_gold_value(tmp_path, monkeypatch):
    case = next(case for case in REVIEW_CASES if case["case_id"] == "9627bad7da0c")
    translation = str.maketrans("ABCDEFGHI", "IABCDEFGH")
    problem = case["problem"].replace("Let $AB$", "Let $IA$")
    for original, renamed in (("$C$", "$B$"), ("$DE$", "$CD$"), ("$FG$", "$EF$"), ("$HI$", "$GH$")):
        problem = problem.replace(original, renamed)
    answer = case["answer"].translate(translation)
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    # A complete constraint check has no dependency on the scalar answer-key representation.
    assert repaired(answer, {"problem": problem, "answer": "unused scalar representation"}) == 1.0


@pytest.mark.parametrize(
    ("problem", "reference", "correct", "wrong"),
    [
        ("Name the person.", "Fred", "**Fred**", "**Freddy**"),
        ("Name the person.", "Fred", "The answer is **Fred**.", "The answer is **Freddy**."),
        ("Find the count.", "63", r"**\boxed{63}**", r"**\boxed{62}**"),
        ("Find the total.", "11", "Therefore, 11.", "Therefore, 111."),
        (
            "Find the maximum possible points.",
            "11",
            "**Therefore the maximum possible points are 11.**",
            "**Therefore the maximum possible points are 12.**",
        ),
        ("Find the total.", "11", "The maximum possible points is **11**.", "The maximum possible points is **12**."),
        (
            r"Find the length of \(CD\).",
            "R",
            r"The side \( CD \) has length \( R \).",
            r"The side \( CD \) has length \( 2R \).",
        ),
        ("At what time should he leave?", "10:40", "He should set out at 10:40", "He should set out at 5:20"),
        ("Prove the result.", "1", "1, which completes the proof", "2, which completes the proof"),
        ("Find the area.", "12", "The area is $12$ square units.", "The area is $12$ cubic units."),
        (
            "What is the area of a rug 3 meters by 4 meters?",
            "12",
            "The area is 12 square meters.",
            "The area is 12 square centimetres.",
        ),
        (
            "Find the area in square centimetres.",
            r"20\sqrt{3}",
            r"$20\sqrt{3}$ square centimetres",
            r"$20\sqrt{3}$ cubic centimetres",
        ),
        (
            "Find the area of a rectangle three feet by four feet.",
            "12",
            "12 square feet",
            "12 square inches",
        ),
        ("Find the volume in cubic inches.", "8", "8 cubic inches", "8 cubic feet"),
        ("How many square metres of carpet are needed?", "12", "12 square meters", "12 cubic metres"),
        ("Find the volume of a cube with side 2 in.", "8", r"8 \text{in}^{3}", "8 cubic feet"),
        ("Find the length in metres.", "12", "The length is 12 meters.", "The length is 12 yards."),
        ("Find the volume.", r"36\pi", r"The volume is $36\pi$ cubic units.", r"The volume is $36\pi$ square units."),
        ("How many ways are there?", "63", "Thus there are $63$ ways.", "Thus there are $62$ ways."),
        (
            "How many different vehicles?",
            "63",
            "The number is $63$ different vehicles.",
            "The number is $63$ ways per hour.",
        ),
        (
            "How many different vehicles should be built?",
            "63",
            "The final count is $63$ different vehicles in total.",
            "The final count is $63$ vehicles per shift.",
        ),
        ("Find the length in metres.", "12", "The side is $12$ meters long.", "The side is $12$ ms."),
        (
            "Find the probability.",
            "1/2",
            r"The answer is $\frac{1}{2}$ (i.e., 0.5).",
            r"The answer is $\frac{1}{2}$ (i.e., 0.4).",
        ),
        (
            "Find the final amount.",
            r"\$306,\!956.63",
            r"The final amount is $\$306,\!956.63$.",
            r"The final amount is $\$306,\!956.64$.",
        ),
        ("Find the amount.", r"\$5", r"The answer is $\$5$.", r"The answer is $\$5."),
        ("Give the scale of the map.", "1:50", "The scale is 1 : 50.", "The scale is 1 : 51."),
        ("Give the scale of the map.", "1:50", "The scale is 2:100.", "The scale is 2:101."),
        ("Find the value.", "1:50", "The answer is 1 : 50.", "The answer is 1 : 51."),
        ("At what time should he leave?", "1:50", "He should set out at 1 : 50.", "He should set out at 2:100."),
        (
            "Find the value.",
            "5",
            r"If we put everything together, the final answer is $\boxed{5}$.",
            r"If we put everything together, the final answer is $\boxed{4}$.",
        ),
        ("Find the value.", "5", "If we substitute back, the answer is 5.", "If x is positive, the answer is 5."),
        ("Find the value.", "5", "Unless I made an error, the answer is 5.", "Unless x is positive, the answer is 5."),
        (
            "Find the value.",
            "5",
            r"Unless \(x=0\), the answer is \(\boxed{5}\).",
            r"Unless \(x=0\), the answer is \(\boxed{5}\); otherwise it is 6.",
        ),
        (
            "Find the value.",
            "5",
            r"The answer is $\boxed{5}$ assuming \(x\ne 0\).",
            r"The answer is $\boxed{5}$ assuming \(x\ne 0\), or 6 otherwise.",
        ),
        (
            "Find the value.",
            "5",
            r"**\boxed{5}** if \(x>0\).",
            r"**\boxed{5}** if \(x>0\), and the answer is 6 for \(x<0\).",
        ),
        ("Find the value.", "5", "\\boxed{5}.\nAssuming x is nonzero.", "\\boxed{5}.\nAssuming that"),
        (
            "Answer part (2) only.",
            r"\frac{3}{2}",
            "Here are the results.\n(1) 1\n" r"(2) \(\frac{3}{2}\)",
            "(1) 1.5\n" r"(2) \(\frac{2}{3}\)",
        ),
        (
            "What is the answer to part (2)?",
            r"\frac{3}{2}",
            "Part (1): 1\nPart (2): 1.5",
            "Part (1): 1.5\nPart (2): 1",
        ),
        (
            "How many vehicles of model B should be built?",
            "12",
            "(1) p0 = 0.9772.\n(2) 5 vehicles of model A, 12 vehicles of model B.",
            "(1) p0 = 0.9772.\n(2) 12 vehicles of model A, 5 vehicles of model B.",
        ),
        ("Find the larger root.", "43", "31 and 43", "43 and 45"),
        ("Find the larger possible value.", "52", "21 and 52", "52 and 62"),
        (
            "What is the maximum possible value?",
            "43",
            r"The values are \(31\) and \(43\).",
            r"The values are \(31\) and \(43\) or \(52\).",
        ),
        (
            "Find the maximum possible points.",
            "11",
            "Therefore the maximum possible points is **11**.",
            "Therefore the maximum possible points is **12**.",
        ),
        ("Find the maximum points.", "11", "The maximum is **11** points.", "The maximum is **11** miles."),
        ("Find the count.", "63", "The first estimate is 62.\n**63**", "The first estimate is 63.\n**62**"),
        ("Find the count.", "63", "- **63**", "- **62**"),
        (
            "Find the count.",
            "63",
            "- Step 1: compute 5.\n- Final answer: **63**.",
            "- Step 1: compute 63.\n- Answer: 62.",
        ),
        ("Find the count.", "63", "The number of subsets with 2 or more elements is 63.", "The answer is 62 or 63."),
        ("Find the count.", "63", "Hence the count of integers divisible by 3 or 5 is 63.", "The count is 63 or 62."),
        ("Find the count.", "63", "Either way, the answer is 63.", "The answer is either 62 or 63."),
        ("Find the count.", "63", "$$\n63\n$$", "$$\n63"),
        ("Find the count.", "63", "$$\n\\boxed{\n63\n}\n$$", "$$\n\\boxed{\n63\n}\n"),
        ("Find the count.", "63", "\\boxed{\n63\n}", "\\boxed{\n63"),
        (
            "Find the local minimum value.",
            r"\frac{1}{e}",
            r"- Local minimum value: \(\frac{1}{e}\) at \(x = -1\)",
            r"- Local maximum value: \(\frac{1}{e}\) at \(x = -1\)",
        ),
        (
            "Find the local minimum of this function.",
            r"\frac{1}{e}",
            r"- Local minimum value: \(\frac{1}{e}\) at \(x = -1\)",
            r"- Local minimum value: \(\frac{1}{e}\) at \(x =\)",
        ),
        (
            "Find the area in square centimetres.",
            r"20\sqrt{3} \text{ cm}^2",
            r"$$20\sqrt{3} \mathrm{cm}^{2}$$",
            r"$$20\sqrt{3} \mathrm{m}^{2}$$",
        ),
        (
            r"Find the measure of angle \(C\).",
            "60",
            r"Thus the angle \(C\) must equal \(60^\circ\).",
            r"Thus the angle \(C\) must equal \(6^\circ\).",
        ),
        (
            "What is the ratio of the two radii?",
            r"\frac{3+\sqrt{5}}{2}",
            r"The radius is \(\frac{3+\sqrt{5}}{2}\) times the radius of the top circle.",
            r"The radius is \(\frac{3+\sqrt{5}}{2}\) times the radius of the top circle if the circles coincide.",
        ),
        ("Find the value.", r"\frac{3}{2}", r"(2) \(\frac{3}{2}\)", r"(2) \(\frac{3}{2}+1\)"),
        ("Find the value.", "3/2", "(2) **1.5**", "(2) **1.6**"),
        (
            "Find r.",
            r"\frac{k}{2}(3-2\sqrt{2})",
            r"r = \frac{k}{2}(3-2\sqrt{2})",
            r"k = \frac{k}{2}(3-2\sqrt{2})",
        ),
        ("Find the number of arrangements.", "n!", "The answer is n!.", "n"),
        ("Evaluate.", r"2+2\sqrt{3}", "2(1+√3)", "2(1+√3)+1"),
        ("Find the angle.", r"\frac{\pi}{3}", "60°", "60"),
        ("Find the angle.", r"\pi/3", "60°", "61°"),
        (
            "Find the angle.",
            "π/3",
            r"\[\text{The answer is }60^{ \circ }\]",
            r"\[\text{The answer is }60^{ \circ }",
        ),
        ("Find the value.", "5", "The result is as follows:\n\\[\n5\n\\].", "The result is as follows:\n\\[\n4\n\\]."),
        ("Find the angle.", "60", r"\boxed{60^\circ}", r"\boxed{61^\circ}"),
        ("Find the angle.", "30", "The answer is 30°.", "The answer is 31°."),
        ("Find the angle.", r"45^{\circ}", "45", "44"),
        ("Find the angle.", r"45^\circ", r"\frac{\pi}{4}", r"\frac{\pi}{3}"),
        ("Find the angle.", r"60+0\pi", "60°", "61°"),
        ("Find the signed result.", "-63", r"- \(63\)", "63"),
        ("Find the length in cm.", "12", r"**\(12\) cm**", r"**\(12\) m**"),
        ("Find both counts.", "12; 34", "(1) **12**\n(2) **34**", "(1) **13**\n(2) **34**"),
        pytest.param(
            "Find the largest possible number of points.",
            "11",
            "- The overall maximum over all valid tournaments is therefore 11.",
            "- The overall maximum over all valid tournaments is therefore 12.",
            id="b47a210775f0",
        ),
        pytest.param(
            "How many seconds after midnight does it happen?",
            "92",
            "92 seconds after midnight",
            "92 seconds before midnight",
            id="573628357bfb",
        ),
        pytest.param(
            "Find the local minimum value.",
            r"\frac{1}{e}",
            r"- Local minimum value: \( \frac{1}{e} \) at \( x = -1 \)",
            r"- Local minimum value: \( 1-\frac{1}{e} \) at \( x = -1 \)",
            id="090583356edd",
        ),
        pytest.param(
            "Find the value.",
            r"\frac{3}{2}",
            r"(2) \( \frac{3}{2} \)",
            r"(2) \( \frac{5}{2} \)",
            id="e36d1d78cb0b",
        ),
        pytest.param(
            "Find the initial principal.",
            r"\$306,\!956.63",
            r"$$P \approx \$306,\!956.63$$",
            r"$$P \approx \$306,\!956.64$$",
            id="200574286712d293",
        ),
        pytest.param(
            'Find the "Children" attribute for Arnold.',
            "Fred",
            'The value of the attribute "Children" for Arnold is **Fred**.',
            'The value of the attribute "Children" for Arnold is **Freddy**.',
            id="e5a326973748",
        ),
        pytest.param(
            r"Choose: $\textbf{(A)}~30\qquad\textbf{(B)}\ 40$",
            r"\textbf{(B)}\40",
            "40",
            "(A) 40",
            id="f862be9d7d04",
        ),
        pytest.param(
            r"Find the length in feet. Choose: $\textbf{(A)}\ 784\qquad\textbf{(B)}~785$",
            r"\textbf{(A)}\784",
            "784 ft.",
            "784 m.",
            id="72865c4b3854",
        ),
    ],
)
def test_polaris_normalizes_complete_answers(problem, reference, correct, wrong, tmp_path, monkeypatch):
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    contract = {"problem": problem, "answer": reference}
    assert repaired(correct, contract) == 1.0
    assert repaired(wrong, contract) == 0.0


@pytest.mark.parametrize(
    ("problem", "reference", "answer"),
    [
        *(
            ("Find the count.", "63", answer)
            for answer in (
                "Therefore, **63** or **62**.",
                r"Therefore, 62 or \boxed{63}.",
                r"\boxed{62} or \boxed{63}",
                r"62 or $$\boxed{63}$$",
                "62 or\n$$\n63\n$$",
                "The answer is 62 or the result is 63.",
                "The answer is 63. Final answer: 62.",
                "Therefore, **63**...",
                "The answer is 63+",
                r"Earlier we got \boxed{63} but the answer is 62.",
                r"\boxed{63} cm",
                "Therefore, **63** is wrong.",
                "Therefore, **63** is an intermediate value.",
                "Therefore, **63**, **62**.",
                "- **62**\n- **63**",
                "- 63",
                r"- \(63\)",
                "62\n63",
                "(1) **62**\n(2) **63**",
                "<think>Therefore, **63**.",
            )
        ),
        ("Find both roots.", "43", "31 and 43"),
        ("Find both roots.", "43", r"The roots are \(31\) and \(43\)."),
        ("Find all possible values of n.", "n=2", r"n=2 and n=2^{k}-1, k positive integer"),
        ("Answer both parts.", r"\frac{3}{2}", "(1) 1\n" r"(2) \(\frac{3}{2}\)"),
        ("Answer both parts.", r"\frac{3}{2}", r"(2) \(\frac{3}{2}\)"),
        ("Find the value.", r"\frac{3}{2}", "Here are the results.\n(1) 1\n" r"(2) \(\frac{3}{2}\)"),
        (
            "How many vehicles of model A and model B should be built?",
            "12",
            "(1) p0 = 0.9772.\n(2) 5 vehicles of model A, 12 vehicles of model B.",
        ),
        (
            "Find the local minimum and its location.",
            r"\frac{1}{e}",
            r"- Local minimum value: \(\frac{1}{e}\) at \(x=-1\)",
        ),
        ("Find the count.", "63", "The answer is $63$ per hour."),
        ("Find the count.", "63", "The answer is $63$ assuming the alternate condition."),
        ("Find the count.", "63", "The answer is $63$ and $62$."),
        ("Find the value.", "5", r"The answer is not \boxed{5} if x is positive."),
        ("Find the value.", "5", r"The answer is \boxed{5} if \(x>0"),
        ("Find the value.", "5", r"The answer is \boxed{5} if \(x>\)."),
        ("Find the larger root.", "43", "If the first coefficient vanishes, the roots are 31 and 43."),
        ("Find the area.", r"20\sqrt{3} \text{ cm}^2", r"$$20\sqrt{3} \text{feet}^{2}$$"),
        ("How many vehicles are there in total?", "12", "5 vehicles of model A, 12 vehicles of model B."),
        ("Find the gcd for all integers n.", "3", r"\[\begin{cases}3& n\text{ odd}\\1& n\text{ even}\end{cases}\]"),
    ],
)
def test_polaris_rejects_incidental_or_incomplete_answers(problem, reference, answer, tmp_path, monkeypatch):
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    assert repaired(answer, {"problem": problem, "answer": reference}) == 0.0


@pytest.mark.parametrize("reference", [r"\textbf{(D)}~182", r"\textbf{(D)}\ 182", r"\textbf{(D)}"])
def test_polaris_accepts_choice_label_and_value_with_latex_padding(reference, tmp_path, monkeypatch):
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    contract = {"problem": r"Choose: $\textbf{(A)}~181\qquad\textbf{(D)}~182$", "answer": reference}
    assert repaired("182", contract) == 1.0
    assert repaired("D", contract) == 1.0
    assert repaired("**D**", contract) == 1.0
    assert repaired("(D) 182", contract) == 1.0
    assert repaired("(D) **182**", contract) == 1.0
    assert repaired(r"(D) \boxed{182}", contract) == 1.0
    assert repaired("A", contract) == 0.0
    assert repaired("(D) 181", contract) == 0.0
    assert repaired("(D) 182 m", contract) == 0.0
    assert repaired("(D) ****", contract) == 0.0
    assert repaired("(A) 182", contract) == 0.0
    assert repaired("(A) **182**", contract) == 0.0
    assert repaired(r"(A) \boxed{182}", contract) == 0.0


@pytest.mark.parametrize(
    ("choice", "reference"),
    [("~181", "~182"), ("~181", "182"), ("181", "~182")],
)
def test_polaris_inconsistent_tilde_choice_scores_zero(choice, reference, tmp_path, monkeypatch):
    repaired = staged_score(with_final_text_grader(retained_task(), BUILT), tmp_path / "grader", monkeypatch)
    contract = {
        "problem": rf"Choose: $\textbf{{(C)}}180\qquad\textbf{{(D)}}{choice}$",
        "answer": rf"\textbf{{(D)}}{reference}",
    }
    assert repaired("D", contract) == 0.0
    assert repaired("182", contract) == 0.0
