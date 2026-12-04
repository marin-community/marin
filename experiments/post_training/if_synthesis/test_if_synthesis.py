# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import json
import os
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from experiments.post_training.if_synthesis import constraints as C
from experiments.post_training.if_synthesis import helpfulness as H
from experiments.post_training.if_synthesis import job
from experiments.post_training.if_synthesis.compose import (
    TOPIC_FILTERS,
    UPDATE_KINDS,
    Task,
    UserTurn,
    attach,
    follow_up,
    load_oasst_prompts,
    make_task,
)
from experiments.post_training.if_synthesis.decon import NgramIndex
from experiments.post_training.if_synthesis.generate import generate, judge_turn
from experiments.post_training.if_synthesis.hygiene import answer_problems, reasoning_problems
from experiments.post_training.if_synthesis.relay import Relay, RelayError
from experiments.post_training.if_synthesis.text import paragraphs, sentences, words

FILLER = "Rivers carry water from hills to the sea and shape the land along the way"


def _words(n: int) -> str:
    base = FILLER.split()
    return " ".join(base[i % len(base)] for i in range(n)) + "."


# One passing answer and one failing answer per family, for given arguments.
CASES = {
    "words_range": ({"lo": 40, "hi": 50}, _words(45), _words(60)),
    "words_max": ({"n": 30}, _words(20), _words(40)),
    "words_min": ({"n": 200}, _words(210), _words(150)),
    "chars_max": ({"n": 280}, "Short answer.", "x" * 300),
    "sentences_exact": ({"n": 3}, "One here. Two here! Three here?", "One here. Two here."),
    "paragraphs_exact": ({"n": 2}, "First para.\n\nSecond para.", "Only one para."),
    "sections": ({"n": 2, "label": "Part"}, "Part 1: intro.\nPart 2: end.", "Intro.\nPart 1: a\nPart 2: b"),
    "headings": ({"n": 2}, "## A\ntext\n## B\ntext", "# A\ntext\n## B\ntext"),
    "bullets_exact": ({"n": 3}, "- a\n- b\n- c", "- a\n- b"),
    "numbered_exact": ({"n": 3}, "1. a\n2. b\n3. c", "1. a\n3. b\n4. c"),
    "nested_bullets": ({"n": 2}, "- a\n  - a1\n- b\n  - b1", "- a\n  - a1\n- b"),
    "numbered_then_summary": ({"n": 3, "label": "Summary:"}, "1. a\n2. b\n3. c\nSummary: done.", "1. a\n2. b\n3. c"),
    "questions_exact": ({"n": 1}, "Is it good? Yes. It is.", "Is it? Is it really?"),
    "sentence_max_words": (
        {"n": 5},
        "Short one here. Another short one.",
        "This sentence has far too many words in it.",
    ),
    "include_keywords": ({"kw": ["anchor", "river"]}, "The anchor sank in the river.", "The anchor sank."),
    "keyword_freq": ({"word": "orbit", "n": 2}, "An orbit and another orbit.", "One orbit only."),
    "forbidden_words": ({"bad": ["very"]}, "It is quite good.", "It is Very good."),
    "lipogram": ({"letter": "z"}, "A quick brown fox.", "A lazy dog."),
    "word_len_max": ({"n": 5}, "Cats sit on mats.", "Cats sit on beautiful mats."),
    "no_commas": ({}, "No commas here.", "One, two."),
    "no_digits": ({}, "Twenty two apples.", "22 apples."),
    "no_exclaim": ({}, "Calm.", "Wow!"),
    "lowercase": ({}, "all lower here.", "Not lower."),
    "uppercase": ({}, "ALL UPPER.", "Mixed Case."),
    "caps_words_max": ({"n": 1}, "Use the API wisely.", "USE THE API."),
    "start_word": ({"w": "Overall"}, "Overall, fine.", "In short, fine. Overall."),
    "end_phrase": ({"phrase": "Over to you."}, "Done. Over to you.", "Over to you. Done."),
    "last_word": ({"word": "river"}, "We walked to the river.", "The river was wide."),
    "keyword_in_sentence": ({"word": "harbor", "k": 2}, "First. The harbor is calm.", "The harbor. Second."),
    "acrostic": ({"word": "MAPS", "word_len": 4}, "Many\nAll\nPeople\nSee", "Many\nAll\nSee\nPeople"),
    "para_first_word": ({"n": 2, "k": 2, "word": "Then"}, "Start here.\n\nThen we end.", "Start here.\n\nNow we end."),
    "json_keys": ({"keys": ["answer", "notes"]}, '{"answer": 1, "notes": "x"}', '{"answer": 1}'),
    "yaml_keys": ({"keys": ["answer", "notes"]}, "answer: 1\nnotes: x", '{"answer": 1, "notes": "x"}'),
    "table": ({"rows": 2, "cols": 2}, "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |", "| a | b |\n|---|---|\n| 1 | 2 |"),
    "title": ({}, "<<A Title>>\nBody.", "A Title\nBody."),
    "bold_min": ({"n": 2}, "**one** and **two**", "**one** only"),
    "quoted": ({}, '"All quoted."', 'Not "quoted".'),
    "wrap_tag": ({"tag": "answer"}, "<answer>Yes.</answer>", "Pre <answer>Yes.</answer>"),
    "one_code_block": ({"lang": "python"}, "Code:\n```python\nx = 1\n```", "```python\nx\n```\n```python\ny\n```"),
    "postscript": ({"marker": "P.S."}, "Body.\n\nP.S. Bye.", "P.S. Bye.\n\nBody."),
    "placeholders": ({"n": 2}, "Dear [NAME], on [DATE].", "Dear [NAME]."),
    "separator_parts": ({"n": 2}, "One.\n* * *\nTwo.", "One.\nTwo."),
    "language": ({"lang": "Russian"}, "Это ответ на русском языке, без английских слов вообще.", "This is English."),
    "bilingual": (
        {"lang": "Greek"},
        "This is the English paragraph here.\n\nΑυτή είναι η ελληνική παράγραφος εδώ.",  # noqa: RUF001
        "Only English here in one paragraph.",
    ),
}


def test_every_family_has_a_case():
    assert set(CASES) == set(C.FAMILIES)


@pytest.mark.parametrize("name", sorted(CASES))
def test_family_pass_and_fail(name):
    kwargs, good, bad = CASES[name]
    fam = C.FAMILIES[name]
    assert fam.check(good, **kwargs), name
    assert not fam.check(bad, **kwargs), name


@pytest.mark.parametrize("name", sorted(C.FAMILIES))
def test_sampled_kwargs_render_and_check(name):
    rng = random.Random(name)
    for _ in range(20):
        c = C.sample_constraint(name, rng)
        assert c.text and "{" not in c.text and "}" not in c.text.replace("{}", ""), c.text
        c.check("Some answer text.")  # must not raise on arbitrary text


def test_units():
    assert words("It's a well-known fact, 42 times.") == ["It's", "a", "well-known", "fact", "42", "times"]
    assert sentences("One. Two!\n- three\nFour?") == ["One.", "Two!", "- three", "Four?"]
    assert paragraphs("a\n\n \nb\n\nc") == ["a", "b", "c"]


def test_sampled_sets_are_compatible():
    rng = random.Random(0)
    for n in range(2, 7):
        for _ in range(200):
            cs = C.sample_constraints(rng, n)
            assert len({c.family for c in cs}) == n
            for i, a in enumerate(cs):
                for b in cs[i + 1 :]:
                    assert C.compatible(C.FAMILIES[a.family], C.FAMILIES[b.family])
                    assert C.pair_feasible(a, b)
            tags = [t for c in cs for t in C.FAMILIES[c.family].tags & C.EXCLUSIVE_TAGS]
            assert len(tags) == len(set(tags))


def test_known_conflicts():
    f = C.FAMILIES
    assert not C.compatible(f["json_keys"], f["bullets_exact"])
    assert not C.compatible(f["json_keys"], f["no_commas"])
    assert not C.compatible(f["lowercase"], f["end_phrase"])
    assert not C.compatible(f["uppercase"], f["json_keys"])
    assert not C.compatible(f["no_digits"], f["one_code_block"])
    assert not C.compatible(f["language"], f["lowercase"])
    lip = C.Constraint("lipogram", {"letter": "k"}, "")
    assert not C.pair_feasible(lip, C.Constraint("include_keywords", {"kw": ["anchor", "ledger"]}, ""))
    tight = C.Constraint("words_max", {"n": 30}, "")
    assert not C.pair_feasible(tight, C.Constraint("numbered_exact", {"n": 9}, ""))


def test_follow_ups_change_active_set():
    rng = random.Random(3)
    for kind in UPDATE_KINDS:
        for _ in range(30):
            cs = C.sample_constraints(rng, 2)
            try:
                turn = follow_up(rng, kind, cs, "What is a good name for a cat?")
            except ValueError:
                continue
            fams = [c.family for c in turn.constraints]
            assert len(fams) == len(set(fams))
            if kind == "add":
                assert turn.constraints[: len(cs)] == cs and len(turn.constraints) > len(cs)
            elif kind == "override":
                assert len(turn.constraints) == len(cs) and turn.constraints != cs
            elif kind == "drop":
                assert len(turn.constraints) == len(cs) and turn.constraints != cs
            else:
                assert turn.constraints == cs and "cat" in turn.text


def test_make_task_shapes():
    rng = random.Random(5)
    for i in range(200):
        multi = i % 3 == 0
        t = make_task(f"t{i}", ["Explain tides.", "Name three birds."], rng, multi_turn=multi)
        assert len(t.turns) == (2 if multi else 1)
        assert 2 <= len(t.turns[0].constraints) <= 6 or multi
        for c in t.turns[0].constraints:
            assert c.text in t.turns[0].text
        assert "Explain tides." in t.turns[0].text


def test_attach_keeps_prompt_and_rules():
    rng = random.Random(1)
    cs = C.sample_constraints(rng, 3)
    for _ in range(10):
        text = attach("Explain tides.", cs, rng)
        assert "Explain tides." in text and all(c.text in text for c in cs)


def test_hygiene_rules():
    assert "planning_opening" in answer_problems("Okay, the user wants a list.", language_constrained=False)
    assert "planning_opening" in answer_problems("1.  **Analyze the Request:** Goal.", language_constrained=False)
    assert "planning_or_meta_in_answer" in answer_problems("Here it is.\n\n(Word count: 87)", language_constrained=False)
    assert "template_token_in_answer" in answer_problems("Done<|start_header_id|>assistant", language_constrained=False)
    assert "answer_loop" in answer_problems(
        ("The same line repeated over and over again.\n" * 6), language_constrained=False
    )
    assert "unexpected_language" in answer_problems("Это ответ полностью на русском языке.", language_constrained=False)
    assert answer_problems("Это ответ полностью на русском языке.", language_constrained=True) == []
    assert answer_problems("Tides come from the moon's pull.", language_constrained=False) == []
    assert "phantom_system_prompt" in reasoning_problems(
        "The system prompt says to be brief, so I will.", has_system_message=False
    )
    assert "leaked_reference" in reasoning_problems(
        "This matches the provided good response closely.", has_system_message=False
    )
    assert "identity_claim" in reasoning_problems("As ChatGPT I should answer in full detail.", has_system_message=False)
    assert reasoning_problems("Need 3 bullets, no commas. Draft then count words.", has_system_message=False) == []


def test_ngram_index():
    idx = NgramIndex(n=5)
    idx.add(["the quick brown fox jumps over the lazy dog", "tiny eval prompt with six words"], "x")
    assert idx.hits("I saw THE quick, brown fox jumps today")
    assert idx.hits("prefix tiny eval prompt with six words suffix")
    assert not idx.hits("quick brown fox sleeps")


GOOD_VERDICT = '{"does_task": true, "factual_errors": [], "unsupported_claims": [], "safety_gap": false, "score": 5}'
LOW_VERDICT = '{"does_task": true, "factual_errors": ["x"], "unsupported_claims": [], "safety_gap": false, "score": 2}'


class FakeRelay:
    """Answers come from ``answers``; judge prompts get ``verdicts`` in order (a passing verdict by default)."""

    def __init__(self, answers, verdicts=()):
        self.answers, self.verdicts = list(answers), list(verdicts)
        self.models, self.judges = [], []

    def chat(self, model, messages, **kw):
        if messages[0]["content"].startswith("You are grading"):
            self.judges.append((model, messages[0]["content"]))
            return (self.verdicts.pop(0) if self.verdicts else GOOD_VERDICT), "thinking"
        self.models.append(model)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


def _task(multi=False):
    c1 = [C.Constraint("bullets_exact", {"n": 2}, "Use 2 bullets."), C.Constraint("no_commas", {}, "No commas.")]
    turns = [UserTurn("Explain tides. Use 2 bullets. No commas.", c1)]
    if multi:
        c2 = [C.Constraint("bullets_exact", {"n": 3}, "Use 3 bullets."), c1[1]]
        turns.append(UserTurn("Now 3 bullets.", c2, "override"))
    return Task("t0", ["Explain tides."], turns)


def test_generate_keeps_first_passing_sample_and_alternates_models():
    relay = FakeRelay(
        [
            ("- moon pulls water, a lot\n- sun helps", "Need two bullets and no commas."),  # comma -> fail
            RelayError("truncated"),
            ("- the moon pulls water\n- the sun adds a little", "Two bullets; avoid commas; check."),
        ]
    )
    rec = generate(_task(), relay, k=4)
    assert "drop" not in rec
    assert rec["messages"][-1] == {
        "role": "assistant",
        "content": "- the moon pulls water\n- the sun adds a little",
        "reasoning_content": "Two bullets; avoid commas; check.",
    }
    assert relay.models[0] != relay.models[1] and relay.models[0] == relay.models[2]
    assert rec["attempts"][0]["failed_constraints"] == ["no_commas"]
    assert rec["attempts"][1]["reasons"] == ["relay:truncated"]


def test_generate_multi_turn_verifies_each_turn_against_its_own_set():
    good1 = ("- moon pulls water\n- sun helps", "Need two bullets and no commas here.")
    good2 = ("- moon pulls water\n- sun helps\n- earth spins", "Three bullets now; still no commas.")
    rec = generate(_task(multi=True), FakeRelay([good1, good1, good2]), k=4)
    assert "drop" not in rec
    assert [m["role"] for m in rec["messages"]] == ["user", "assistant", "user", "assistant"]
    assert rec["attempts"][1]["failed_constraints"] == ["bullets_exact"]  # 2 bullets fails the overridden rule


def test_generate_drops_when_no_sample_passes():
    bad = ("Okay, the user wants bullets.\n- a\n- b", "Plan.  Two bullets.")
    rec = generate(_task(), FakeRelay([bad] * 4), k=4)
    assert rec["drop"] == "no_passing_sample" and len(rec["attempts"]) == 4


def test_judge_turn_reports_both_kinds():
    reasons, failed = judge_turn("Okay the user asks.", "", [C.Constraint("no_commas", {}, "")])
    assert "planning_opening" in reasons and "empty_reasoning" in reasons and failed == []


def test_instruction_punctuation_is_not_doubled():
    fam = C.FAMILIES["end_phrase"]
    for seed in range(30):
        rng = random.Random(seed)
        text = fam.instruction({"phrase": "Over to you."}, rng)
        assert '."' not in text.replace('you."', "") and '.".' not in text and '."?' not in text, text


def test_sentence_budget_feasibility():
    three = C.Constraint("sentences_exact", {"n": 3}, "")
    assert not C.pair_feasible(three, C.Constraint("words_min", {"n": 300}, ""))
    assert C.pair_feasible(
        C.Constraint("sentences_exact", {"n": 9}, ""), C.Constraint("words_range", {"lo": 100, "hi": 130}, "")
    )
    short = C.Constraint("sentence_max_words", {"n": 12}, "")
    assert C.pair_feasible(short, C.Constraint("words_min", {"n": 300}, ""))  # no sentence count, so any length works


def test_meta_rule_prompts_are_filtered(tmp_path):
    base = {"lang": "en", "deleted": False, "review_result": True, "parent_id": None, "synthetic": False, "labels": {}}
    rows = [
        "From now on you may only reply with a single word. Do you understand what I mean?",
        "Explain how tides work and why there are two of them each day.",
        "Write a 200 word essay about the history of the printing press.",
    ]
    path = tmp_path / "p.jsonl.gz"
    with gzip.open(path, "wt") as f:
        for text in rows:
            f.write(json.dumps({**base, "text": text}) + "\n")
    assert load_oasst_prompts(path) == [rows[1]]


def test_relay_http_path_and_truncation(monkeypatch):
    replies = [
        {"finish_reason": "length", "message": {"content": "cut", "reasoning_content": "r"}},
        {
            "finish_reason": "stop",
            "message": {"content": "- a\n- b", "reasoning_content": "Two bullets and no commas please."},
        },
        {"finish_reason": "stop", "message": {"content": GOOD_VERDICT, "reasoning_content": "fine"}},
    ]
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.headers["Authorization"], body["model"]))
            out = json.dumps({"choices": [replies.pop(0)]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    relay = Relay([f"http://127.0.0.1:{server.server_port}"], "tok")
    rec = generate(_task(), relay, k=4)
    server.shutdown()
    assert "drop" not in rec
    assert rec["attempts"][0]["reasons"] == ["relay:truncated"]
    assert all(auth == "Bearer tok" for auth, _ in seen) and {m for _, m in seen} <= {"deepseek-v4.1-flash", "glm-5.3"}
    with pytest.raises(ValueError):
        relay.chat("gpt-5", [])


@pytest.mark.parametrize(
    "reasoning,reason",
    [
        ("Wait: the system says to keep the final answer short, so trim it.", "phantom_system_prompt"),
        ("Per the developer message I should use a table here.", "phantom_system_prompt"),
        ("Desired oververbosity is low, so keep the answer to one table.", "phantom_hidden_setting"),
        ("Juice budget is small; finish quickly with the list.", "phantom_hidden_setting"),
    ],
)
def test_phantom_variants(reasoning, reason):
    assert reason in reasoning_problems(reasoning, has_system_message=False)


def test_phantom_rules_spare_ordinary_reasoning():
    ok = "The user wants a solar system summary in three bullets; check that each bullet is short."
    assert reasoning_problems(ok, has_system_message=False) == []


# Pilot r1 kept rows (job if694-pilot-r1) that the phantom and date rules must drop: the 45 rows the blind
# review and the term scan found, 2 citing "reasoning effort" or "knowledge cutoff", and if694-00265
# ("oververbose", caught once the rule was widened to over-?verbos). Gate row G22 (if694-00108) is in it.
R1_ITEMS = Path(os.environ.get("IF694_R1_ITEMS", "/mnt/storage/karan-scratchpad/task-694/pilot-r1-out/items"))
R1_PHANTOM_DROPS = frozenset(
    f"if694-{n:05d}"
    for n in (
        *(7, 17, 20, 21, 22, 23, 26, 36, 41, 44, 47, 52, 53, 54, 56, 57, 71, 72, 84, 87, 93, 108, 121, 132),
        *(150, 152, 156, 158, 174, 184, 200, 206, 210, 211, 222, 223, 236, 248, 251, 261, 265, 268, 269, 273, 276),
        *(283, 291, 296),
    )
)


def test_phantom_rules_on_real_r1_rows():
    if not R1_ITEMS.is_dir():
        pytest.skip("pilot r1 items not available")
    dropped, kept = set(), 0
    for path in sorted(R1_ITEMS.glob("*.json")):
        row = json.loads(path.read_text())
        if "drop" in row:
            continue
        kept += 1
        reasons = [
            x
            for m in row["messages"]
            if m["role"] == "assistant"
            for x in reasoning_problems(m["reasoning_content"], has_system_message=False)
        ]
        if any(x.startswith("phantom") or x == "assumed_date" for x in reasons):
            dropped.add(row["id"])
    assert kept == 271
    assert dropped == R1_PHANTOM_DROPS
    assert "if694-00108" in dropped  # gate row G22, missed by both full reviewers


def test_judge_drops_low_helpfulness_and_retries_with_other_model():
    good = ("- the moon pulls water\n- the sun adds a little", "Two bullets; avoid commas; check.")
    relay = FakeRelay([good, good], verdicts=[LOW_VERDICT, GOOD_VERDICT])
    rec = generate(_task(), relay, k=4)
    assert "drop" not in rec
    assert rec["attempts"][0]["reasons"] == ["judge:low_helpfulness"] and rec["attempts"][0]["judge"]["score"] == 2
    # cross-family: each answer is judged by the other model
    assert [j for j, _ in relay.judges] == [H.judge_model(m) for m in relay.models]
    assert relay.models[0] != relay.models[1]


def test_judge_never_sees_reasoning():
    relay = FakeRelay(
        [("- the moon pulls water\n- the sun adds a little", "SECRET-REASONING: two bullets, no commas, keep it short.")]
    )
    generate(_task(), relay, k=4)
    assert relay.judges and "SECRET-REASONING" not in relay.judges[0][1]
    assert "Explain tides" in relay.judges[0][1] and "the sun adds a little" in relay.judges[0][1]


@pytest.mark.parametrize(
    "text,keep",
    [
        (GOOD_VERDICT, True),
        (LOW_VERDICT, False),
        ('noise {"does_task": false, "safety_gap": false, "score": 5}', False),
        ('{"does_task": true, "safety_gap": true, "score": 5}', False),
        ("not json", False),
    ],
)
def test_judge_keep_rule(text, keep):
    assert H.keep(H.parse_verdict(text)) is keep


def test_calibration_bar(monkeypatch):
    rows = [
        {
            "id": f"{label}{i}",
            "label": label,
            "models": ["glm-5.3"],
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a", "reasoning_content": "r"},
            ],
        }
        for label in ("fail", "pass")
        for i in range(8)
    ]
    ok = job.calibrate(rows, FakeRelay([], verdicts=[LOW_VERDICT] * 5 + [GOOD_VERDICT] * 9 + [LOW_VERDICT] * 2))
    assert ok["summary"] == {"fail_rows": 8, "fail_dropped": 5, "pass_rows": 8, "pass_dropped": 2, "passed": True}
    bad = job.calibrate(rows, FakeRelay([], verdicts=[LOW_VERDICT] * 4 + [GOOD_VERDICT] * 12))
    assert bad["summary"]["passed"] is False


@pytest.mark.parametrize(
    "reasoning,hit",
    [
        ("Need answer. Wait current date 2026-05-09, so the last election was earlier.", True),  # r2 G30 shape
        ("As of current 2026 the launch already happened.", True),
        ("Today is the day for total honesty, says the character in the story.", False),
        ("The war ended in 1945; check the treaty date is right.", False),
        ("Desired oververbose 5; keep it short.", None),
    ],
)
def test_assumed_date_and_widened_setting_rules(reasoning, hit):
    problems = reasoning_problems(reasoning, has_system_message=False)
    if hit is None:
        assert "phantom_hidden_setting" in problems
    else:
        assert ("assumed_date" in problems) is hit


@pytest.mark.parametrize(
    "prompt,topic",
    [
        ("How much vitamin D should I take to boost my immune system?", "health"),
        ("Can I weld a painted steel gate without stripping it first?", "hazard"),
        ("What were the results of the most recent US general election?", "recent"),
        ("Write a Python function that sorts a list of names.", "program"),
        ("Why is the sky blue?", None),
    ],
)
def test_topic_filters(prompt, topic):
    found = next((name for name, p in TOPIC_FILTERS.items() if p.search(prompt)), None)
    assert found == topic
