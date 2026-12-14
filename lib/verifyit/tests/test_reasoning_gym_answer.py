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
        ("puzzle24", 0, "1*2*3*4"),
    ],
)
def test_reasoning_gym_constant_reply_scores_zero_and_reference_scores_one(dataset, index, constant_reply):
    entry = reasoning_gym.create_dataset(dataset, size=3, seed=42)[index]
    reference = entry["answer"] or entry["metadata"]["example_answer"]
    assert grade_reasoning_gym.score_reasoning_gym_answer(dataset, entry, constant_reply) == 0.0
    assert grade_reasoning_gym.score_reasoning_gym_answer(dataset, entry, reference) == 1.0


def test_propositional_logic_reference_and_constant_reply():
    # Row 4 of the seed-42 data: the premises are P, (P → Q) written as ((P \u2228 P) ↔ (Q ∧ P)),
    # and P, and the stored example (Q ∧ Q) is a conclusion that combines them. A disjunction over
    # an entailed atom does not.
    entry = reasoning_gym.create_dataset("propositional_logic", size=5, seed=42)[4]
    score = grade_reasoning_gym.score_reasoning_gym_answer
    assert score("propositional_logic", entry, "P \u2228 Q") == 0.0
    assert score("propositional_logic", entry, entry["metadata"]["example_answer"]) == 1.0


def propositional_entry(premises, variables, example_answer):
    return {
        "answer": None,
        "metadata": {
            "source_dataset": "propositional_logic",
            "premises": premises,
            "variables": variables,
            "example_answer": example_answer,
        },
    }


def test_propositional_logic_chains_operators_like_the_generator():
    # The pinned generator's parser chains every binary operator left-associatively, so
    # "P → R → S" reads ((P → R) → S): with P forced false and S free it is not entailed.
    entry = propositional_entry(["¬(P ∧ Q)", "Q"], ["P", "Q", "R", "S"], "(P ∧ Q)")
    assert grade_reasoning_gym.score_reasoning_gym_answer("propositional_logic", entry, "P → R → S") == 0.0


def test_propositional_logic_scores_a_conclusion_that_combines_the_premises():
    entry = propositional_entry(["P", "Q"], ["P", "Q"], "(P ∧ Q)")
    assert grade_reasoning_gym.score_reasoning_gym_answer("propositional_logic", entry, "P ∧ Q") == 1.0


def test_propositional_logic_scores_equivalent_spellings_of_one_conclusion():
    # Round 12 of #11653: a reply equivalent to the stored example in a different text form is
    # still correct, and the same conclusion may commute or use a different but equivalent operator.
    entry = propositional_entry(["(P \u2228 (Q ∧ R))"], ["P", "Q", "R"], "(R \u2228 P)")
    score = grade_reasoning_gym.score_reasoning_gym_answer
    assert score("propositional_logic", entry, "P \u2228 R") == 1.0
    assert score("propositional_logic", entry, "(R \u2228 P)") == 1.0
    entry = propositional_entry(["(¬P \u2228 (Q ∧ R))"], ["P", "Q", "R"], "(¬P \u2228 Q)")
    assert score("propositional_logic", entry, "P → Q") == 1.0
    assert score("propositional_logic", entry, "(¬P \u2228 Q)") == 1.0
    entry = propositional_entry(["(P → (Q ↔ S))", "P"], ["P", "Q", "S"], "(Q ↔ S)")
    assert score("propositional_logic", entry, "(Q ↔ S)") == 1.0
    assert score("propositional_logic", entry, "(S ↔ Q)") == 1.0


def test_propositional_logic_rejects_the_disjunction_exploit():
    # The original exploit reported in #11653: a disjunction naming an atom the premises entail.
    # Row 0 of the generator's own task seed has the premises R and Q and the example (Q ↔ R).
    entry = propositional_entry(["R", "Q"], ["P", "Q", "R"], "(Q ↔ R)")
    score = grade_reasoning_gym.score_reasoning_gym_answer
    for reply in ["P \u2228 Q", "Q \u2228 R", "R \u2228 P"]:
        assert score("propositional_logic", entry, reply) == 0.0


def test_propositional_logic_rejects_premise_restatements_and_subset_conclusions():
    score = grade_reasoning_gym.score_reasoning_gym_answer
    # Round 9 of #11653: the premises carry one atom, so every valid conclusion follows from a
    # single premise and no reply carries inference signal.
    entry = propositional_entry(["P", "P", "P", "((P → Q) \u2228 (Q → P))"], ["P", "Q"], "(Q \u2228 P)")
    for reply in ["P", "(P \u2228 Q)", "(Q → P)"]:
        assert score("propositional_logic", entry, reply) == 0.0
    # Round 7 of #11653: the stored example restates the premise S, while the model's reply
    # combines both premises.
    entry = propositional_entry(["(Q ↔ P)", "S"], ["P", "Q", "R", "S"], "(S \u2228 S)")
    assert score("propositional_logic", entry, "(S \u2228 S)") == 0.0
    assert score("propositional_logic", entry, "(Q ↔ P) ∧ S") == 1.0
    # The second round-7 row from #11653: the stored example restates the premise (Q → P).
    entry = propositional_entry(["(Q → P)", "P", "(P \u2228 P)", "Q"], ["P", "Q"], "(¬Q \u2228 P)")
    for reply in ["P", "(¬Q \u2228 P)", "P \u2228 Q"]:
        assert score("propositional_logic", entry, reply) == 0.0


def test_propositional_logic_rejects_a_tautology():
    entry = propositional_entry(["P", "Q"], ["P", "Q"], "(P ∧ Q)")
    assert grade_reasoning_gym.score_reasoning_gym_answer("propositional_logic", entry, "P \u2228 ¬P") == 0.0


def test_propositional_logic_rejects_every_reply_when_the_premises_are_contradictory():
    # From premises no assignment satisfies, every formula follows, so no reply carries signal.
    entry = propositional_entry(["P", "¬P"], ["P", "Q"], "(Q ↔ P)")
    score = grade_reasoning_gym.score_reasoning_gym_answer
    for reply in ["P ∧ Q", "P", "P ∧ ¬P", "Q → P"]:
        assert score("propositional_logic", entry, reply) == 0.0


@pytest.mark.parametrize(
    "reply",
    ["", "   ", "p", "PQ", "P + Q", "1", "The answer is P", "P.", "Z", "definitely wrong"],
)
def test_propositional_logic_fails_closed_on_unparseable_or_foreign_replies(reply):
    entry = propositional_entry(["P", "Q"], ["P", "Q"], "(P ∧ Q)")
    assert grade_reasoning_gym.score_reasoning_gym_answer("propositional_logic", entry, reply) == 0.0


@pytest.mark.parametrize(
    ("premises", "variables", "example_answer", "message"),
    [
        (["P"], ["P"], None, "example answer"),
        (["P"], ["P"], "  ", "example answer"),
        (None, ["P"], "P", "premise formulas"),
        ([], ["P"], "P", "premise formulas"),
        (["not a formula"], ["P"], "P", "premise is not a propositional formula"),
        (["Z"], ["P"], "P", "atom outside the entry's atom list"),
        (["P"], None, "P", "atom list"),
        (["P"], ["p"], "P", "atom list"),
    ],
)
def test_propositional_logic_malformed_entries_are_invalid_tasks(premises, variables, example_answer, message):
    entry = propositional_entry(premises, variables, example_answer)
    with pytest.raises(InvalidTask, match=message):
        grade_reasoning_gym.score_reasoning_gym_answer("propositional_logic", entry, "P")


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
