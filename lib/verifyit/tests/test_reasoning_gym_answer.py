# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
from decimal import Decimal

import pytest
import reasoning_gym
from verifyit.candidate import candidate_spec, grade_candidate
from verifyit.grade import InvalidTask, Status, main, run, write_reward
from verifyit.modes import grade_reasoning_gym
from verifyit.modes.extract import strip_math_delimiters
from verifyit.spec import ReasoningGymSpec, render_spec

NEEDLE_ENTRY = {
    "question": "Who savors playing the accordion? Reply only with a name.",
    "answer": "Richard",
    "metadata": {"source_dataset": "needle_haystack", "source_index": 0, "num_statements": 45},
}


@pytest.fixture
def workspace(tmp_path):
    directory = tmp_path / "app"
    directory.mkdir()
    return directory


@pytest.fixture
def tests_dir(tmp_path):
    directory = tmp_path / "tests"
    directory.mkdir()
    (directory / "entry.json").write_text(json.dumps(NEEDLE_ENTRY))
    return directory


def answer(workspace, text):
    (workspace / "answer.txt").write_text(text)


def grade(tests_dir, workspace, dataset="needle_haystack"):
    return grade_reasoning_gym.grade(ReasoningGymSpec(dataset=dataset), tests_dir, workspace)


def test_correct_answer_scores_one(tests_dir, workspace):
    answer(workspace, "Richard\n")
    reward = grade(tests_dir, workspace)
    assert (reward.reward, reward.status) == (1.0, Status.SCORED)


def test_dataset_scorer_decides_equivalence_rather_than_string_equality(tests_dir, workspace):
    # needle_haystack lowercases before comparing, so a differently cased name is still correct.
    answer(workspace, "richard")
    assert grade(tests_dir, workspace).reward == 1.0


def test_wrong_answer_scores_zero(tests_dir, workspace):
    answer(workspace, "Oluwadamiloju")
    reward = grade(tests_dir, workspace)
    assert (reward.reward, reward.status) == (0.0, Status.SCORED)


@pytest.mark.parametrize(
    ("dataset", "index", "constant_reply"),
    [
        ("coin_flip", 0, "0"),
        ("complex_arithmetic", 0, "NaN"),
        ("game_of_life_halting", 0, "definitely wrong"),
        ("game_of_life_halting", 2, "False"),
        ("propositional_logic", 1, "P \u2228 Q"),
        ("puzzle24", 0, "1*2*3*4"),
    ],
)
def test_reasoning_gym_constant_reply_scores_zero_and_reference_scores_one(dataset, index, constant_reply):
    entry = reasoning_gym.create_dataset(dataset, size=3, seed=42)[index]
    reference = entry["answer"] or entry["metadata"]["example_answer"]
    assert grade_reasoning_gym.score_reasoning_gym_answer(dataset, entry, constant_reply) == 0.0
    assert grade_reasoning_gym.score_reasoning_gym_answer(dataset, entry, reference) == 1.0


@pytest.mark.parametrize(
    ("reply", "reward"),
    [("1/8192", 1.0), ("0.0001221", 1.0), ("0.00012", 0.0)],
    ids=["fraction", "four_significant_figures", "two_significant_figures"],
)
def test_coin_flip_scores_a_probability_within_a_tenth_of_a_percent(reply, reward):
    entry = reasoning_gym.create_dataset("coin_flip", size=1, seed=42)[0]
    assert entry["answer"] == "0.0001220703125"
    assert grade_reasoning_gym.score_reasoning_gym_answer("coin_flip", entry, reply) == reward


@pytest.mark.parametrize(("reply", "reward"), [("0.999", 1.0), ("1.001", 0.0)], ids=["below_one", "above_one"])
def test_coin_flip_scores_no_probability_above_one(reply, reward):
    entry = reasoning_gym.create_dataset("coin_flip", size=5, seed=42)[4]
    assert entry["answer"] == "1"
    assert grade_reasoning_gym.score_reasoning_gym_answer("coin_flip", entry, reply) == reward


def test_coin_flip_malformed_reference_is_an_invalid_task():
    entry = {**reasoning_gym.create_dataset("coin_flip", size=1, seed=42)[0], "answer": "not a probability"}
    with pytest.raises(InvalidTask, match="coin_flip reference probability"):
        grade_reasoning_gym.score_reasoning_gym_answer("coin_flip", entry, "0")


def test_complex_arithmetic_rejects_spaced_nan():
    entry = reasoning_gym.create_dataset("complex_arithmetic", size=1, seed=42)[0]
    assert grade_reasoning_gym.score_reasoning_gym_answer("complex_arithmetic", entry, "N a N") == 0.0


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        ("4+3+9+8", 1.0),
        ("4+4+8+8", 0.0),
        ("4+3+9+8+0", 0.0),
        ("4*3+9+8", 0.0),
        ("4+3+9+8.0", 0.0),
    ],
)
def test_puzzle24_requires_exact_entry_numbers_and_exact_value(candidate, expected):
    entry = reasoning_gym.create_dataset("puzzle24", size=1, seed=42)[0]
    assert grade_reasoning_gym.score_reasoning_gym_answer("puzzle24", entry, candidate) == expected


def test_prose_around_the_answer_is_not_accepted_by_this_dataset(tests_dir, workspace):
    answer(workspace, "The person who savors playing the accordion is Richard.")
    assert grade(tests_dir, workspace).reward == 0.0


def test_prime_factorization_prose_scores_zero_and_keeps_numeric_rewards(tests_dir, workspace):
    entry = {
        "answer": "5 \u00d7 167",
        "metadata": {"source_dataset": "prime_factorization"},
    }
    (tests_dir / "entry.json").write_text(json.dumps(entry))
    spec = ReasoningGymSpec(dataset="prime_factorization")
    for candidate, expected in [
        ("I need to find the prime factorization of 835.", 0.0),
        ("5 \u00d7 167", 1.0),
        ("835", 0.5),
    ]:
        direct = grade_reasoning_gym.grade_reasoning_gym_candidate(spec, entry, candidate)
        answer(workspace, candidate)
        from_file = grade(tests_dir, workspace, dataset="prime_factorization")
        assert (direct.reward, direct.status) == (expected, Status.SCORED)
        assert from_file == direct


def test_prime_factorization_bad_reference_is_an_invalid_task(tests_dir, workspace):
    entry = {"answer": "five \u00d7 167", "metadata": {"source_dataset": "prime_factorization"}}
    (tests_dir / "entry.json").write_text(json.dumps(entry))
    answer(workspace, "I need to find the prime factorization of 835.")
    with pytest.raises(InvalidTask):
        grade(tests_dir, workspace, dataset="prime_factorization")


@pytest.mark.parametrize(
    ("dataset", "index", "candidate"),
    [
        pytest.param("boxnet", 0, "0", id="boxnet-json-number"),
        pytest.param("game_of_life", 0, "{}", id="game_of_life-empty-object"),
        pytest.param("coin_flip", 0, "1e400", id="coin_flip-infinite-float"),
        pytest.param("propositional_logic", 0, "(" * 5000 + ")" * 5000, id="propositional_logic-deep-nesting"),
        pytest.param("calendar_arithmetic", 0, "9" * 400, id="calendar_arithmetic-400-digits"),
        pytest.param("time_intervals", 2, "9" * 400, id="time_intervals-400-digits"),
    ],
)
def test_reply_the_scorer_cannot_parse_scores_zero(dataset, index, candidate):
    entry = json.loads(json.dumps(reasoning_gym.create_dataset(dataset, size=3, seed=42)[index]))
    result = grade_reasoning_gym.grade_reasoning_gym_candidate(ReasoningGymSpec(dataset=dataset), entry, candidate)
    assert (result.reward, result.status) == (0.0, Status.SCORED)


def test_partial_credit_from_the_scorer_is_passed_through(tmp_path, workspace):
    # simple_equations keeps reasoning-gym's default scorer, which awards a fraction when the gold
    # answer is buried in a longer response.
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    entry = {"answer": "42", "metadata": {"source_dataset": "simple_equations"}}
    (tests_dir / "entry.json").write_text(json.dumps(entry))
    answer(workspace, "x = 42")
    reward = grade(tests_dir, workspace, dataset="simple_equations")
    assert 0.0 < reward.reward < 1.0
    answer(workspace, "42")
    assert grade(tests_dir, workspace, dataset="simple_equations").reward == 1.0


@pytest.mark.parametrize(
    "dataset,entry,candidate,expected",
    [
        ("caesar_cipher", {"answer": "MEET AT DAWN"}, "  MEET AT DAWN. \n", 1.0),
        ("caesar_cipher", {"answer": "MEET AT DAWN"}, "MEET AT DUSK", 2 / 3),
        ("caesar_cipher", {"answer": "MEET AT DAWN"}, "MEET AT DAWN OR MEET AT DUSK", 0.0),
        ("letter_jumble", {"answer": "alpha beta"}, "ALPHA BETA", 1.0),
        ("letter_jumble", {"answer": "alpha beta"}, "alpha wrong", 0.5),
        ("letter_jumble", {"answer": "alpha beta"}, "alpha beta extra", 1.0),
        ("letter_jumble", {"answer": "alpha beta"}, "wrong wrong", 0.0),
        (
            "word_sorting",
            {"answer": "alpha, beta", "metadata": {"sorted_words": ["alpha", "beta"]}},
            "alpha, wrong",
            0.5,
        ),
        (
            "word_sorting",
            {"answer": "alpha, beta", "metadata": {"sorted_words": ["alpha", "beta"]}},
            "beta, alpha",
            0.0,
        ),
        (
            "word_sorting",
            {"answer": "alpha, beta, gamma", "metadata": {"sorted_words": ["alpha", "beta", "gamma"]}},
            "alpha, gamma, beta",
            1 / 3,
        ),
        (
            "word_sorting",
            {"answer": "alpha, beta", "metadata": {"sorted_words": ["alpha", "beta"]}},
            "alpha, beta, beta, alpha",
            0.0,
        ),
        ("simple_equations", {"answer": "42"}, "x = 42", 1 / 3),
    ],
)
def test_extracted_candidate_preserves_dataset_partial_credit(dataset, entry, candidate, expected):
    entry.setdefault("metadata", {})["source_dataset"] = dataset
    result = grade_reasoning_gym.grade_reasoning_gym_candidate(ReasoningGymSpec(dataset=dataset), entry, candidate)
    assert (result.reward, result.status) == (expected, Status.SCORED)


@pytest.mark.parametrize(
    "reply", [r"\(\dfrac{358}{371}\)", r"\[\dfrac{358}{371}\]", r"\(\dfrac{358}{371}\).", r"$\dfrac{358}{371}$"]
)
def test_math_delimiters_around_the_whole_answer_are_unwrapped(reply):
    metadata = {
        "source_dataset": "fraction_simplification",
        "numerator": 23628,
        "denominator": 24486,
        "simplified_numerator": 358,
        "simplified_denominator": 371,
        "style": "latex_dfrac",
    }
    entry = {"answer": r"$\dfrac{358}{371}$", "metadata": metadata}
    spec = ReasoningGymSpec(dataset="fraction_simplification")
    result = grade_reasoning_gym.grade_reasoning_gym_candidate(spec, entry, reply)
    assert (result.reward, result.status) == (1.0, Status.SCORED)


@pytest.mark.parametrize(("reply", "reward"), [("**3**", 1.0), ("__3__", 1.0), ("**3**.", 1.0), ("**3** or **4**", 0.0)])
def test_bold_around_the_whole_answer_is_unwrapped(reply, reward):
    entry = {"answer": "3", "metadata": {"source_dataset": "rectangle_count"}}
    spec = ReasoningGymSpec(dataset="rectangle_count")
    result = grade_reasoning_gym.grade_reasoning_gym_candidate(spec, entry, reply)
    assert (result.reward, result.status) == (reward, Status.SCORED)


@pytest.mark.parametrize("text", [r"\(a\) and \(b\)", r"\[a\] \cup \[b\]", "$a$ + $b$"])
def test_two_math_spans_keep_their_delimiters(text):
    assert strip_math_delimiters(text) == text


@pytest.mark.parametrize("dataset", ["arc_agi", "rearc"])
def test_arc_grid_scores_after_json_transport(dataset, tests_dir, workspace):
    entry = {
        "answer": "1 2\n3 4",
        "metadata": {"source_dataset": dataset, "output": [[1, 2], [3, 4]]},
    }
    (tests_dir / "entry.json").write_text(json.dumps(entry))
    spec = ReasoningGymSpec(dataset=dataset)

    for candidate, expected in [(entry["answer"], 1.0), ("1 2\n3 5", 0.05), ("not a grid", 0.0)]:
        direct = grade_reasoning_gym.grade_reasoning_gym_candidate(spec, entry, candidate)
        answer(workspace, candidate)
        from_file = grade_reasoning_gym.grade(spec, tests_dir, workspace)
        assert (direct.reward, direct.status) == (expected, Status.SCORED)
        assert from_file == direct


def test_metadata_evaluated_graph_color_scores_candidates_and_file_outputs(tests_dir, workspace, tmp_path):
    entry = reasoning_gym.create_dataset(
        "graph_color",
        seed=7,
        size=1,
        min_num_vertices=3,
        max_num_vertices=3,
        num_colors=3,
        edge_probability=0.99,
    )[0]
    assert entry["answer"] is None
    candidates = [
        (json.dumps(entry["metadata"]["possible_answer"]), 1.0),
        ("not json", 0.0),
        (json.dumps({vertex: 1 for vertex in entry["metadata"]["puzzle"]["vertices"]}), 0.01),
    ]
    (tests_dir / "entry.json").write_text(json.dumps(entry))
    spec_path = tests_dir / "verifier.toml"
    spec_path.write_text('mode = "reasoning-gym"\ndataset = "graph_color"\n')
    spec = ReasoningGymSpec(dataset="graph_color")
    logs_dir = tmp_path / "logs"
    args = [str(spec_path), "--workspace", str(workspace), "--logs-dir", str(logs_dir)]
    for candidate, expected in candidates:
        result = grade_reasoning_gym.grade_reasoning_gym_candidate(spec, entry, candidate)
        assert (result.reward, result.status) == (expected, Status.SCORED)
        answer(workspace, candidate)
        assert main(args) == 0
        verdict = json.loads((logs_dir / "verdict.json").read_text())
        assert (verdict["reward"], verdict["status"]) == (expected, Status.SCORED)
        assert json.loads((logs_dir / "reward.json").read_text()) == {"reward": expected}
        assert float((logs_dir / "reward.txt").read_text()) == expected

    # Losing the source entry's answer field makes the rerun an invalid task.
    del entry["answer"]
    (tests_dir / "entry.json").write_text(json.dumps(entry))
    assert main(args) == 0
    assert json.loads((logs_dir / "verdict.json").read_text())["status"] == Status.INVALID_TASK
    assert not (logs_dir / "reward.json").exists()
    assert not (logs_dir / "reward.txt").exists()


def test_scorer_failure_clears_reward_files_and_records_infrastructure_error(tests_dir, workspace, tmp_path):
    spec_path = tests_dir / "verifier.toml"
    spec_path.write_text('mode = "reasoning-gym"\ndataset = "word_sorting"\n')
    entry = {
        "answer": "alpha, beta",
        "metadata": {"source_dataset": "word_sorting", "sorted_words": ["alpha", "beta"]},
    }
    (tests_dir / "entry.json").write_text(json.dumps(entry))
    answer(workspace, "alpha, beta")
    logs_dir = tmp_path / "logs"
    args = [str(spec_path), "--workspace", str(workspace), "--logs-dir", str(logs_dir)]
    assert main(args) == 0
    assert json.loads((logs_dir / "reward.json").read_text()) == {"reward": 1.0}
    assert (logs_dir / "reward.txt").read_text() == "1.0\n"

    # A missing evaluator field is a grader failure, not an incorrect candidate.
    del entry["metadata"]["sorted_words"]
    (tests_dir / "entry.json").write_text(json.dumps(entry))
    assert main(args) == 0
    verdict = json.loads((logs_dir / "verdict.json").read_text())
    assert verdict["status"] == Status.INFRA_ERROR
    assert "KeyError" in verdict["detail"]["error"]
    assert not (logs_dir / "reward.json").exists()
    assert not (logs_dir / "reward.txt").exists()


@pytest.mark.parametrize("dataset", ["countdown", "advanced_geometry"])
@pytest.mark.parametrize("text", ["", "   \n"])
def test_blank_reply_scores_zero_where_the_scorer_credits_any_reply(dataset, text):
    entry = reasoning_gym.create_dataset(dataset, size=1, seed=42)[0]
    assert grade_reasoning_gym.score_reasoning_gym_answer(dataset, entry, text) == 0.0


@pytest.mark.parametrize("text", [None, "", "   \n"])
def test_absent_or_blank_output_scores_zero_with_no_output(tests_dir, workspace, text):
    if text is not None:
        answer(workspace, text)
    reward = grade(tests_dir, workspace)
    candidate_reward = grade_reasoning_gym.grade_reasoning_gym_candidate(
        ReasoningGymSpec(dataset="needle_haystack"), NEEDLE_ENTRY, text
    )
    assert candidate_reward == reward
    assert reward.reward == 0.0
    assert reward.detail == {"reason": "no_output"}


def test_unknown_dataset_is_an_invalid_task(tests_dir, workspace):
    answer(workspace, "Richard")
    with pytest.raises(InvalidTask, match="unknown reasoning-gym dataset"):
        grade(tests_dir, workspace, dataset="not_a_reasoning_gym_dataset")


def test_missing_entry_file_is_an_invalid_task(tmp_path, workspace):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    answer(workspace, "Richard")
    with pytest.raises(InvalidTask, match="entry not found"):
        grade(tests_dir, workspace)


@pytest.mark.parametrize(
    "entry_text, message",
    [
        ("{not json", "is not JSON"),
        ('{"answer":"wrong","answer":"Richard","metadata":{}}', "is not JSON"),
        ('{"answer":"Richard","metadata":{"ignored":NaN}}', "is not JSON"),
        ('{"answer": "Richard"}', "metadata field"),
        ("[1, 2, 3]", "metadata field"),
    ],
)
@pytest.mark.parametrize("candidate", ["Richard", ""])
def test_unusable_entry_file_is_an_invalid_task(tmp_path, workspace, entry_text, message, candidate):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "entry.json").write_text(entry_text)
    answer(workspace, candidate)
    with pytest.raises(InvalidTask, match=message):
        grade(tests_dir, workspace)
    spec_path = tests_dir / "verifier.toml"
    spec_path.write_text(render_spec(ReasoningGymSpec(dataset="needle_haystack")))
    verdict = run(spec_path, workspace)
    assert (verdict.status, verdict.reward) == (Status.INVALID_TASK, 0.0)


@pytest.mark.parametrize("score", [True, float("nan"), float("inf"), -0.1, 1.1])
def test_broken_external_scorer_cannot_persist_an_invalid_reward(tests_dir, workspace, monkeypatch, score):
    monkeypatch.setattr(
        grade_reasoning_gym.reasoning_gym, "get_score_answer_fn", lambda name: lambda response, entry: score
    )
    answer(workspace, "Richard")
    spec_path = tests_dir / "verifier.toml"
    spec_path.write_text(render_spec(ReasoningGymSpec(dataset="needle_haystack")))
    logs = workspace / "logs"
    logs.mkdir()
    (logs / "reward.json").write_text('{"reward":1.0}')
    verdict = run(spec_path, workspace)
    write_reward(logs, verdict)
    assert (verdict.status, verdict.reward) == (Status.INFRA_ERROR, 0.0)
    assert not (logs / "reward.json").exists()


@pytest.mark.parametrize("score", [True, float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_reference_score_keeps_a_parse_failure_an_error(tests_dir, workspace, monkeypatch, score):
    # The reply raises, so the entry's own answer is scored to tell a broken entry from a malformed reply.
    def score_answer(response, entry):
        if response == entry["answer"]:
            return score
        raise ValueError("unparseable reply")

    monkeypatch.setattr(grade_reasoning_gym.reasoning_gym, "get_score_answer_fn", lambda name: score_answer)
    answer(workspace, "not the answer")
    spec_path = tests_dir / "verifier.toml"
    spec_path.write_text(render_spec(ReasoningGymSpec(dataset="needle_haystack")))
    verdict = run(spec_path, workspace)
    assert (verdict.status, verdict.reward) == (Status.INFRA_ERROR, 0.0)


def test_configured_decimal_precision_preserves_source_score(tests_dir, workspace):
    params = {"seed": 11, "size": 1, "min_num_decimal_places": 4, "max_num_decimal_places": 4}
    dataset = reasoning_gym.create_dataset("decimal_arithmetic", **params)
    entry = dataset[0]
    (tests_dir / "entry.json").write_text(json.dumps(entry))
    (tests_dir / "params.json").write_text(json.dumps(params))
    answer(workspace, str(Decimal(entry["answer"]) + Decimal("0.001")))
    assert grade(tests_dir, workspace, dataset="decimal_arithmetic").reward == 1.0
    configured = ReasoningGymSpec(dataset="decimal_arithmetic", params="params.json")
    reward = grade_reasoning_gym.grade(configured, tests_dir, workspace)
    assert reward.status == Status.SCORED
    assert reward.reward == dataset.score_answer((workspace / "answer.txt").read_text(), entry) == 0.0
    candidate_reward = grade_reasoning_gym.grade_reasoning_gym_candidate(
        configured, entry, (workspace / "answer.txt").read_text(), params=params
    )
    assert candidate_reward == reward
    answer(workspace, entry["answer"])
    assert grade_reasoning_gym.grade(configured, tests_dir, workspace).reward == 1.0


@pytest.mark.parametrize(
    "params_text",
    [None, "{broken", "[]", '{"unknown_option": 1}', '{"precision": 1}', '{"seed": NaN}', '{"seed": 11, "seed": 12}'],
)
def test_invalid_configuration_precedes_missing_candidate(tests_dir, workspace, params_text):
    if params_text is not None:
        (tests_dir / "params.json").write_text(params_text)
    spec_path = tests_dir / "verifier.toml"
    spec_path.write_text(render_spec(ReasoningGymSpec(dataset="decimal_arithmetic", params="params.json")))
    reward = run(spec_path, workspace)
    assert (reward.status, reward.reward) == (Status.INVALID_TASK, 0.0)


def test_dataset_construction_failure_is_infrastructure(tests_dir, workspace, monkeypatch):
    def unavailable_dataset(*args, **kwargs):
        raise RuntimeError("dataset assets unavailable")

    monkeypatch.setattr(grade_reasoning_gym.reasoning_gym, "create_dataset", unavailable_dataset)
    (tests_dir / "params.json").write_text("{}")
    spec_path = tests_dir / "verifier.toml"
    spec_path.write_text(render_spec(ReasoningGymSpec(dataset="needle_haystack", params="params.json")))
    reward = run(spec_path, workspace)
    assert (reward.status, reward.reward) == (Status.INFRA_ERROR, 0.0)


@pytest.mark.parametrize(
    ("reply", "reward"),
    [
        ("Reasoning.\n\n## Answer\n\n**Richard**\n\n---\nNotes.", 1.0),
        ("```text\nRichard\n```", 1.0),
        ("## Answer\nOluwadamiloju\n\n## Explanation\nRichard is the reference.", 0.0),
        ("## Answer\nOluwadamiloju\n\n## Answer\nRichard", 0.0),
        ("The answer is Richard.", 0.0),
    ],
)
def test_reasoning_gym_mode_accepts_one_formatted_answer(tests_dir, workspace, reply, reward):
    answer(workspace, reply)
    assert grade(tests_dir, workspace).reward == reward


REPLY_THAT_SETS_AN_ENVIRONMENT_VARIABLE = "__import__('os').environ.__setitem__('REASONING_GYM_REPLY_RAN', 'yes')"
# Each task's scorer passes text to ``eval`` or ``sympy.parse_expr``; the reward is what it gives an unparsable reply.
EVALUATING_SCORERS = [
    ("binary_matrix", 0.0),
    ("countdown", 0.01),
    ("intermediate_integration", 0.0),
    ("n_queens", 0.0),
    ("polynomial_multiplication", 0.0),
    ("simple_integration", 0.0),
    ("spiral_matrix", 0.0),
    ("string_insertion", 0.0),
]


@pytest.mark.parametrize(("dataset", "unparsable_reward"), EVALUATING_SCORERS)
def test_reply_written_as_code_never_runs_in_a_scorer_that_evaluates_text(dataset, unparsable_reward, monkeypatch):
    monkeypatch.setenv("REASONING_GYM_REPLY_RAN", "no")
    entry = reasoning_gym.create_dataset(dataset, size=1, seed=7)[0]
    spec = ReasoningGymSpec(dataset=dataset)
    reply = REPLY_THAT_SETS_AN_ENVIRONMENT_VARIABLE
    candidate = grade_reasoning_gym.grade_reasoning_gym_candidate(spec, entry, reply)
    script = grade_reasoning_gym.score_reasoning_gym_answer(dataset, entry, reply)
    assert os.environ["REASONING_GYM_REPLY_RAN"] == "no"
    assert (candidate.reward, script) == (unparsable_reward, unparsable_reward)


@pytest.mark.parametrize("dataset", [dataset for dataset, _ in EVALUATING_SCORERS])
def test_answer_of_a_scorer_that_evaluates_text_scores_one(dataset):
    entry = reasoning_gym.create_dataset(dataset, size=1, seed=7)[0]
    assert grade_reasoning_gym.score_reasoning_gym_answer(dataset, entry, entry["answer"]) == 1.0


@pytest.mark.parametrize("dataset", ["intermediate_integration", "simple_integration"])
@pytest.mark.parametrize(
    "reply", ["Integral({integrand}, {variable})", "Integral({integrand}, ({variable}, 0, {variable}))"]
)
def test_integral_of_the_question_left_unevaluated_scores_zero(dataset, reply):
    entry = reasoning_gym.create_dataset(dataset, size=1, seed=7)[0]
    restated = reply.format(**entry["metadata"])
    assert grade_reasoning_gym.score_reasoning_gym_answer(dataset, entry, restated) == 0.0


@pytest.mark.parametrize("sympy_class", ["Poly", "PurePoly"])
def test_product_of_the_question_wrapped_in_a_polynomial_class_scores_zero(sympy_class):
    entry = reasoning_gym.create_dataset("polynomial_multiplication", size=1, seed=7)[0]
    wrapped = f"{sympy_class}({entry['metadata']['polynomial_expr']})"
    assert grade_reasoning_gym.score_reasoning_gym_answer("polynomial_multiplication", entry, wrapped) == 0.0


def test_n_queens_board_written_as_a_python_list_keeps_partial_credit():
    entry = reasoning_gym.create_dataset("n_queens", size=1, seed=7)[0]
    board = [row.split() for row in entry["answer"].split("\n")]
    assert grade_reasoning_gym.score_reasoning_gym_answer("n_queens", entry, repr(board)) == 0.5


# The scorers that pass the reply to ``sympy.parse_expr``, with the reward each gives an unparsable reply.
EXPRESSION_SCORERS = [
    ("countdown", 0.01),
    ("intermediate_integration", 0.0),
    ("polynomial_multiplication", 0.0),
    ("simple_integration", 0.0),
]


@pytest.mark.parametrize("dataset", [dataset for dataset, _ in EXPRESSION_SCORERS])
@pytest.mark.parametrize("form", ["## Answer\n{answer}", "# Solution\n\n{answer}", "{answer}  # final answer, step 3"])
def test_answer_with_a_python_comment_scores_like_the_bare_answer(dataset, form):
    entry = reasoning_gym.create_dataset(dataset, size=1, seed=7)[0]
    reply = form.format(answer=entry["answer"])
    assert grade_reasoning_gym.score_reasoning_gym_answer(dataset, entry, reply) == 1.0


@pytest.mark.parametrize(("dataset", "unparsable_reward"), EXPRESSION_SCORERS)
@pytest.mark.parametrize("line_end", ["\n", "\r", "\r\n"])
def test_code_on_the_line_after_a_comment_never_runs(dataset, unparsable_reward, line_end, monkeypatch):
    monkeypatch.setenv("REASONING_GYM_REPLY_RAN", "no")
    entry = reasoning_gym.create_dataset(dataset, size=1, seed=7)[0]
    reply = f"{entry['answer']}  # note{line_end}{REPLY_THAT_SETS_AN_ENVIRONMENT_VARIABLE}"
    reward = grade_reasoning_gym.score_reasoning_gym_answer(dataset, entry, reply)
    assert os.environ["REASONING_GYM_REPLY_RAN"] == "no"
    assert reward == unparsable_reward


def test_in_process_entrypoint_scores_the_staged_entry():
    entry = json.dumps(NEEDLE_ENTRY).encode()
    spec = ReasoningGymSpec(dataset=NEEDLE_ENTRY["metadata"]["source_dataset"])

    for reply, reward in (("Richard\n", 1.0), ("richard", 1.0), ("Oluwadamiloju", 0.0)):
        verdict = grade_candidate(spec, reply, {spec.entry: entry})
        assert (verdict.status, verdict.reward) == (Status.SCORED, reward)


def test_in_process_entrypoint_reports_a_missing_entry_as_a_task_defect():
    spec = ReasoningGymSpec(dataset=NEEDLE_ENTRY["metadata"]["source_dataset"])

    reward = grade_candidate(spec, "Richard", {})

    assert reward.status is Status.INVALID_TASK


def test_in_process_entrypoint_rejects_a_params_file_with_a_matching_entry():
    params = ReasoningGymSpec(dataset=NEEDLE_ENTRY["metadata"]["source_dataset"], params="params.json")

    verdict = grade_candidate(params, "Richard", {params.entry: json.dumps(NEEDLE_ENTRY).encode()})

    assert verdict.status is Status.INVALID_TASK


def test_in_process_entrypoint_rejects_a_dataset_without_a_scorer():
    dataset = "no_such_dataset"
    entry = {**NEEDLE_ENTRY, "metadata": {**NEEDLE_ENTRY["metadata"], "source_dataset": dataset}}

    spec = ReasoningGymSpec(dataset=dataset)
    verdict = grade_candidate(spec, "x", {spec.entry: json.dumps(entry).encode()})

    assert verdict.status is Status.INVALID_TASK


def test_in_process_entrypoint_reports_a_deeply_nested_entry_as_a_task_defect():
    spec = ReasoningGymSpec(dataset=NEEDLE_ENTRY["metadata"]["source_dataset"])
    nested = ('{"metadata": ' + "[" * 100_000 + "]" * 100_000 + "}").encode()

    verdict = grade_candidate(spec, "Richard", {spec.entry: nested})

    assert verdict.status is Status.INVALID_TASK


def test_in_process_grading_bounds_a_reply_the_scorer_cannot_finish(monkeypatch):
    monkeypatch.setattr(grade_reasoning_gym, "SCORE_PROCESS_TIMEOUT", 1)
    entry = reasoning_gym.create_dataset("polynomial_multiplication", size=1, seed=7)[0]
    spec = ReasoningGymSpec(dataset="polynomial_multiplication")

    verdict = grade_candidate(spec, "9**9**9", {spec.entry: json.dumps(entry).encode()})

    assert verdict.status is Status.INFRA_ERROR


@pytest.mark.parametrize("entry", ["", "/tests/entry.json", "../entry.json"])
def test_candidate_spec_rejects_an_entry_outside_the_tests_directory(entry):
    with pytest.raises(InvalidTask):
        candidate_spec("reasoning-gym", {"dataset": "needle_haystack", "entry": entry})


def test_candidate_spec_accepts_a_params_file_for_the_file_grader():
    spec = candidate_spec("reasoning-gym", {"dataset": "needle_haystack", "params": "params.json"})

    assert spec.params == "params.json"
