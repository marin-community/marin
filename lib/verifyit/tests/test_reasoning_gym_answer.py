# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
from decimal import Decimal

import pytest
import reasoning_gym
from verifyit.grade import InvalidTask, Status, main, run, write_reward
from verifyit.modes import grade_reasoning_gym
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
        ("propositional_logic", 1, "Q \u2228 \u00acQ"),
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


@pytest.mark.parametrize(
    ("reply", "reward"),
    [
        ("P \u2228 Q", 1.0),  # Entailed by the premise P, though not the recorded example (Q \u2228 P).
        ("(Q \u2228 P)", 1.0),  # The recorded example itself.
        ("Q", 0.0),  # Not entailed: P true with Q false satisfies the premises.
        ("Q \u2228 \u00acQ", 0.0),  # A tautology is trivial.
        ("P \u2227 P", 0.0),  # A restatement of the premise conjunction, which simplifies to P.
        ("definitely wrong", 0.0),  # Prose is not a formula.
        ("(" * 5000 + ")" * 5000, 0.0),  # Malformed formula.
    ],
    ids=["entailed", "example", "not_entailed", "tautology", "restatement", "prose", "malformed"],
)
def test_propositional_logic_scores_entailed_non_trivial_conclusions(reply, reward):
    entry = reasoning_gym.create_dataset("propositional_logic", size=3, seed=42)[1]
    assert grade_reasoning_gym.score_reasoning_gym_answer("propositional_logic", entry, reply) == reward


def test_propositional_logic_vacuous_entailment_from_contradictory_premises_stays_sound():
    entry = {
        "answer": None,
        "metadata": {
            "source_dataset": "propositional_logic",
            "premises": ["P", "\u00acP"],
            "variables": ["P", "Q"],
            "example_answer": "Q",
        },
    }
    grade = grade_reasoning_gym.score_reasoning_gym_answer
    # Contradictory premises entail everything; only trivial conclusions fail.
    assert grade("propositional_logic", entry, "Q") == 1.0
    assert grade("propositional_logic", entry, "P \u2227 \u00acP") == 0.0  # Restates the contradiction.
    assert grade("propositional_logic", entry, "Q \u2228 \u00acQ") == 0.0  # Tautology.


def test_propositional_logic_missing_premises_is_an_invalid_task():
    entry = {"answer": None, "metadata": {"source_dataset": "propositional_logic"}}
    with pytest.raises(InvalidTask, match="premise formulas"):
        grade_reasoning_gym.score_reasoning_gym_answer("propositional_logic", entry, "Q")


@pytest.mark.parametrize(
    ("reply", "reward"),
    [("4.0", 1.0), ("4", 1.0), ("04", 1.0), ("5", 0.0), ("", 0.0)],
    ids=["decimal", "integer", "leading_zero", "wrong", "empty"],
)
def test_simple_geometry_scores_equal_values_across_notations(reply, reward):
    entry = reasoning_gym.create_dataset("simple_geometry", size=3, seed=128)[0]
    assert entry["answer"] == "4"
    assert grade_reasoning_gym.score_reasoning_gym_answer("simple_geometry", entry, reply) == reward


def test_numeric_equivalence_accepts_a_fraction_for_a_decimal_reference():
    entry = {"answer": "0.5", "metadata": {"source_dataset": "number_sequence"}}
    assert grade_reasoning_gym.score_reasoning_gym_answer("number_sequence", entry, "1/2") == 1.0
    assert grade_reasoning_gym.score_reasoning_gym_answer("number_sequence", entry, "1/3") == 0.0


def test_numeric_equivalence_reads_one_literal_from_a_wrapped_reply():
    entry = {"answer": "42", "metadata": {"source_dataset": "simple_equations"}}
    grade = grade_reasoning_gym.score_reasoning_gym_answer
    assert grade("simple_equations", entry, "x = 42") == 1.0
    assert grade("simple_equations", entry, "The answer is 42.") == 1.0
    assert grade("simple_equations", entry, "42 and 43") == 0.0  # Two literals are ambiguous.


def test_base_conversion_non_decimal_reference_keeps_the_pinned_scorer():
    entry = {"answer": "35b", "metadata": {"source_dataset": "base_conversion"}}
    # The hexadecimal reference is not a decimal literal, so the pinned scorer scores it.
    assert grade_reasoning_gym.score_reasoning_gym_answer("base_conversion", entry, "35b") == 1.0


@pytest.mark.parametrize(
    ("reply", "reward"),
    [
        ("Let me see your tongue.", 1.0),
        ("Let me see your tongue", 1.0),  # Missing trailing period.
        ("Let me see your tongue. ", 1.0),  # Trailing space after the period.
        ("let me see your tongue.", 21 / 22),  # One wrong character keeps per-character credit.
        ("Let me see your tongue??", 1.0),  # Different trailing punctuation.
        ("A completely different sentence", 0.0),
        ("", 0.0),
    ],
    ids=["exact", "missing_period", "trailing_space", "case_error", "other_punctuation", "wrong", "empty"],
)
def test_emoji_mystery_ignores_trailing_punctuation(reply, reward):
    entries = reasoning_gym.create_dataset("emoji_mystery", size=5, seed=417)
    entry = entries[4]
    assert entry["answer"] == "Let me see your tongue."
    assert grade_reasoning_gym.score_reasoning_gym_answer("emoji_mystery", entry, reply) == pytest.approx(reward)


@pytest.mark.parametrize(
    ("dataset", "seed", "wrong_reply"),
    [
        ("tsumego", 42, "definitely wrong"),
        ("advanced_geometry", 42, "definitely wrong"),
        ("cryptarithm", 42, "A=0,B=1,C=2,D=3,E=4,F=5,G=6,H=7"),
        ("gsm_symbolic", 42, "999"),
        ("power_function", 42, "definitely wrong"),
        ("rush_hour", 42, "definitely wrong"),
        ("rubiks_cube", 42, "definitely wrong"),
        ("countdown", 42, "definitely wrong"),
        ("calendar_arithmetic", 0, "Monday"),  # Weekday tasks pay 0.1 for a wrong weekday.
    ],
)
def test_wrong_answer_floor_datasets_score_wrong_replies_zero(dataset, seed, wrong_reply):
    entries = reasoning_gym.create_dataset(dataset, size=5, seed=seed)
    index = 0 if dataset != "calendar_arithmetic" else 1
    entry = entries[index]
    if dataset == "calendar_arithmetic":
        assert entry["metadata"]["task"] == "weekday_of_date" and entry["answer"] == "Friday"
    pinned = reasoning_gym.create_dataset(dataset, size=5, seed=seed).score_answer(wrong_reply, entry)
    # The pinned scorer pays a floor for this wrong reply; the repair zeroes it.
    assert 0.0 < pinned < 1.0
    assert grade_reasoning_gym.score_reasoning_gym_answer(dataset, entry, wrong_reply) == 0.0


def test_tsumego_wrong_move_scores_zero_not_the_format_floor():
    entry = reasoning_gym.create_dataset("tsumego", size=3, seed=42)[0]
    grade = grade_reasoning_gym.score_reasoning_gym_answer
    wrong_move = "Z9"
    assert entry["answer"] != wrong_move
    assert grade("tsumego", entry, wrong_move) == 0.0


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
    # word_sorting keeps reasoning-gym's default scorer, which awards a fraction when the gold
    # answer is buried in a longer response.
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    entry = {"answer": "a, b, c", "metadata": {"source_dataset": "word_sorting", "sorted_words": ["a", "b", "c"]}}
    (tests_dir / "entry.json").write_text(json.dumps(entry))
    answer(workspace, "a, wrong")
    reward = grade(tests_dir, workspace, dataset="word_sorting")
    assert 0.0 < reward.reward < 1.0
    answer(workspace, "a, b, c")
    assert grade(tests_dir, workspace, dataset="word_sorting").reward == 1.0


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
        ("simple_equations", {"answer": "42"}, "x = 42", 1.0),
    ],
)
def test_extracted_candidate_preserves_dataset_partial_credit(dataset, entry, candidate, expected):
    entry.setdefault("metadata", {})["source_dataset"] = dataset
    result = grade_reasoning_gym.grade_reasoning_gym_candidate(ReasoningGymSpec(dataset=dataset), entry, candidate)
    assert (result.reward, result.status) == (expected, Status.SCORED)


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
        (json.dumps({vertex: 1 for vertex in entry["metadata"]["puzzle"]["vertices"]}), 0.0),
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
    # The pinned scorer's 0.01 floor for a reply it cannot parse is a wrong-answer floor: 0.
    ("countdown", 0.0),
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


def test_n_queens_board_written_as_a_python_list_keeps_partial_credit():
    entry = reasoning_gym.create_dataset("n_queens", size=1, seed=7)[0]
    board = [row.split() for row in entry["answer"].split("\n")]
    assert grade_reasoning_gym.score_reasoning_gym_answer("n_queens", entry, repr(board)) == 0.5


# The scorers that pass the reply to ``sympy.parse_expr``, with the reward each gives an unparsable reply.
EXPRESSION_SCORERS = [
    # The pinned scorer's 0.01 floor for a reply it cannot parse is a wrong-answer floor: 0.
    ("countdown", 0.0),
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
