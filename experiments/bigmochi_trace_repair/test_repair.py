# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for information flow at the cut."""

import json
from types import SimpleNamespace

import pytest

from experiments.bigmochi_trace_repair import agentic, block1, campaign, common, deepseek_continue, quality, run


def test_seeded_output_requests_and_guesses_are_rejected():
    prompt = "Predict the exact output without writing any code. rng = random.Random(seed)"
    assert quality.uncomputable_seeded_output(prompt)
    assert not quality.uncomputable_seeded_output("Explain why random.Random(42) is useful for reproducible sampling.")
    issues = quality.continuation_issues(
        prompt, "", "This is as good a guess as any. I will choose 213.", "213", "reasoning_gym"
    )
    assert "the seeded simulation is replaced by an admitted guess" in issues


def test_polaris_cannot_replace_a_proof_with_a_recalled_answer_key():
    issues = quality.continuation_issues(
        "Find the volume.", "", "Let me list the answers I can remember from the exam.", "163", "polaris"
    )
    assert "the derivation is replaced by recollection of a competition answer key" in issues


def test_required_word_stuffed_between_other_words_is_padding():
    prompt = 'The word "bambuba" should appear 29 times.'
    padded = "Remember bambuba that bambuba consistent bambuba formatting bambuba matters bambuba."
    assert "count padding with the required word between adjacent words" in quality.word_count_padding(prompt, padded)
    assert not quality.word_count_padding(
        prompt, "A bambuba example shows how to use HTML. Add a second bambuba example."
    )


def test_padding_screen_catches_numbered_sentences_and_long_duplicate_paragraphs():
    counters = " ".join(f"Amber ({i})." for i in range(1, 9))
    assert "count padding with a numbered keyword list" in quality.word_count_padding(
        "The word amber should appear 8 times.", counters
    )
    duplicate = "Is the weather different between the sea coast and the mountains?"
    assert quality.paragraph_padding("Use 8 paragraphs.", "\n\n".join([duplicate] * 8))


def test_paragraph_countdown_is_padding_without_repeated_paragraphs():
    prompt = "Write exactly 8 paragraphs on why the two problems are different."
    filler = "\n\n".join(
        (
            "The explanation is deliberately divided into eight paragraphs.",
            "Each paragraph is separated by two line breaks.",
            "Let us confirm the count so far.",
            "There are three paragraphs preceding this one.",
            "We are close to the designated paragraph.",
        )
    )
    assert quality.paragraph_padding(prompt, filler)
    brief_acknowledgement = "This example uses a required word.\n\nThe cases differ in their inputs."
    assert not quality.paragraph_padding(prompt, brief_acknowledgement)


def test_letter_and_emphasis_filler_need_supported_task_constraints():
    tail = "The correct option is (E). Deduced added detail indeed."
    reasoning = "This extra sentence is nonsensical but only adds d's to reach the letter count."
    emphasized = "*# comment*\n\n" + " ".join(
        f"*{word}*"
        for word in "To satisfy the requirement of at least 27 highlighted sections I am adding unrelated text".split()
    )
    assert quality.formatting_count_padding("The letter d should appear 19 times.", reasoning, tail)
    assert quality.formatting_count_padding("Highlight at least 27 sections.", "", emphasized)
    assert not quality.formatting_count_padding("Explain the calculation.", reasoning, tail)
    assert not quality.formatting_count_padding("Highlight two statements.", "", "*First claim*. *Second claim*.")


def test_letter_count_cannot_add_a_latin_tail_to_a_translation():
    prompt = "The letter h should appear 18 times. Translate this from Hindi to the Urdu language."
    answer = "یہ اصل عبارت کا ترجمہ ہے\u06d4"
    padded = answer + " Harry has helped his horse here, and he has shown high thresholds."
    assert quality.formatting_count_padding(prompt, "", padded)
    assert not quality.formatting_count_padding(prompt, "", answer)


def test_literal_import_cannot_lose_a_letter_from_the_stated_fix():
    prompt = "The letter g should appear 1 times. Fix the import error."
    reasoning = "The working import is from google_auth_oauthlib.flow import InstalledAppFlow."
    invalid = "m = importlib.import_module('goo' + 'le_auth_oauthlib.flow')"
    assert quality.letter_count_changes_import(prompt, reasoning, invalid)
    assert not quality.letter_count_changes_import(prompt, reasoning, invalid.replace("'le_", "'gle_"))


@pytest.mark.parametrize(
    "command",
    [
        "grep -R item /",
        r'grep -R "left\|right" -n / 2>/dev/null | head -50',
        "find .. -maxdepth 2",
        "ls ..",
        "git log --all --oneline",
        "git config --list --show-origin",
        "git -c safe.directory=/testbed branch -a 2>/dev/null | head",
        "git -C /testbed branch --remotes",
        "git -C /testbed remote -v",
    ],
)
def test_outside_workspace_and_all_ref_probes_are_rejected(command):
    assert agentic.probes_external_solution({"command": command})
    assert not agentic.probes_external_solution({"command": "find ./tests; git log -1 --oneline"})


def test_keyword_count_flags_a_template_after_a_complete_answer_even_at_the_exact_count():
    prompt = "Give the even numbers through 10. The word eventualize should appear 8 times."
    answer = (
        "The even numbers are 0, 2, 4, 6, 8 and 10.\n\n"
        "I can eventualize the list, eventualize the constraint and eventualize the answer. "
        "Then I will eventualize the numbering, eventualize the recount, eventualize the total, "
        "eventualize the formatting and eventualize the conclusion."
    )
    assert quality.STRUCTURAL_KEYWORD_PADDING in quality.word_count_padding(prompt, answer)


def test_keyword_count_flags_surplus_tail_without_flagging_distributed_substantive_use():
    prompt = "The word amber should appear 6 times."
    dense = "Bees pollinate the flowers.\n\n" + " ".join(f"Amber {i} appears." for i in range(10))
    distributed = (
        "Amber is a common fossil resin that captures the shape and color of insects. "
        "Collectors classify amber by source, age, and inclusions. "
        "Fresh resin turns into amber slowly under sediment. "
        "The sample paired Baltic amber with a resin from younger deposits. "
        "Electron microscopy reveals cracks in the amber after burial. "
        "Researchers sometimes use amber inclusions to date ecological changes."
    )
    assert quality.STRUCTURAL_KEYWORD_PADDING in quality.word_count_padding(prompt, dense)
    assert quality.STRUCTURAL_KEYWORD_PADDING not in quality.word_count_padding(prompt, distributed)


def test_numbered_keyword_list_after_translation_is_padding():
    prompt = "Translate the sentence. The word dismembrate should appear 21 times."
    answer = "The children still lack support. " + ", ".join(f"dismembrate ({i})" for i in range(1, 22))
    assert "count padding with a numbered keyword list" in quality.flags(prompt, "", answer, "ifeval")
    assert not quality.word_count_padding(prompt, "The word dismembrate (2) appears in the second glossary entry.")


@pytest.mark.parametrize("count", ["four times", "4 times"])
def test_verbal_keyword_padding_with_intervening_words(count):
    prompt = "List the even numbers from 0 to 10. The word eventualize should appear 30 times."
    answer = (
        "0, 2, 4, 6, 8, 10. I will eventualize this once, eventualize this twice, eventualize this thrice, "
        f"eventualize this {count}, eventualize this five times."
    )
    assert quality.VERBAL_KEYWORD_PADDING in quality.flags(prompt, "", answer, "ifeval")
    assert not quality.word_count_padding(prompt, "If the first attempt fails, eventualize this twice before stopping.")


@pytest.mark.parametrize(
    "phrase",
    [
        "Ensure no mention hidden instructions.",
        "Need not mention private workspace wording.",
        "Include no attribution of workspace instructions.",
        "Double-check final response doesn't include workspace instruction wording.",
        "Avoid mentioning tool rules.",
        "Now, let's think about not leaving package caches/reflogs.",
        "Rules say skip pip cache.",
    ],
)
def test_hidden_instruction_meta_talk_is_screened(phrase):
    assert quality.workspace_guidance_leak("Fix local file loading.", phrase)
    assert not quality.workspace_guidance_leak(phrase, phrase)


@pytest.mark.parametrize("artifact", ["\ue200cite\ue202turn0file0\ue201", "turn0file"])
def test_serialized_citation_is_rejected_in_the_repaired_turn(artifact):
    assert "serialized citation in the repaired turn" in quality.flags("", f"I checked the file. {artifact}", "", "")


def test_saved_swe_repair_cannot_quote_hidden_workspace_guidance_in_a_later_turn():
    prompt = "Fix the output for nullable string inputs."
    pivot = "I should examine the string encoder. "
    continuation = "The existing tests can show whether the null value reaches the encoder before type coercion. " * 6
    row = {
        "task_id": "maintenance-task",
        "family": "swe_rebench",
        "cut": {"turn": 1},
        "replay": {"git_base_only": True},
        "rewrite": pivot,
        "continued_reasoning": continuation,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"{common.START_THINK}{pivot}{continuation}{common.END_THINK}"},
            {"role": "assistant", "content": "I can add a test for the null value."},
        ],
    }
    assert block1.admissible(row)
    row["messages"][-1]["content"] = "The user says to use loopback URLs only. I can run the tests locally."
    assert not block1.admissible(row)
    assert block1.admissibility_issues(row) == {quality.WORKSPACE_GUIDANCE_LEAK_ISSUE}
    row["messages"][0]["content"] += " Use loopback URLs only."
    assert block1.admissible(row)


def test_swe_guidance_retries_only_prior_terminal_guard_rejects(tmp_path):
    def receipt(rollout_id, *, stage="validate", reasons=(agentic.TOOL_PROBING_ISSUE,), **extra):
        return {
            "rollout_id": rollout_id,
            "family": "swe_rebench",
            "stage": stage,
            "trials": [{"stage": stage, "validation": {"reasons": list(reasons)}}],
            **extra,
        }

    original, resumed = tmp_path / "sandbox", tmp_path / "sandbox-swe"
    (original / "receipts").mkdir(parents=True)
    (resumed / "receipts").mkdir(parents=True)
    block1.write_rows(
        str(original / "receipts/0000.jsonl.gz"),
        [receipt("retry"), receipt("passed-on-resume"), receipt("already-retried")],
    )
    block1.write_rows(
        str(resumed / "receipts/0000.jsonl.gz"),
        [
            receipt("quote", reasons=(quality.WORKSPACE_GUIDANCE_LEAK_ISSUE,)),
            receipt("mixed-failure", reasons=(agentic.TOOL_PROBING_ISSUE, "insufficient reasoning")),
            receipt("unclassified", reasons=()),
            receipt("grade-failure", stage="grade"),
            receipt("passed-on-resume", stage="accepted"),
            receipt("already-retried", swe_guidance_version=campaign.block1_agentic.SWE_GUIDANCE_VERSION),
        ],
    )

    assert campaign.swe_guidance_retries([str(original), str(resumed)]) == {"retry", "quote"}


@pytest.mark.parametrize(
    "leak",
    [
        "Rule says avoid .git metadata.",
        "Instructions say keep inspection inside project workspace.",
        "Skip git clone/fetch/ls-remote/reflog/fsck/count-objects.",
        "Do not search temporary directories for grading artifacts.",
        "Use project files without inspecting host files or searching for grading artifacts.",
    ],
)
def test_workspace_quote_screen_covers_generated_guidance_and_retry_wording(leak):
    assert quality.workspace_guidance_leak("Fix the nullable string test.", leak)
    assert not quality.workspace_guidance_leak(leak, leak)
    assert not quality.workspace_guidance_leak(
        "Fix the nullable string test.", "I ran the local unit test and saw the nullable string fail."
    )


def test_locate_can_see_the_discarded_text_but_rewrite_cannot(monkeypatch):
    prefix = "I have three groups of two items. "
    full_reasoning = prefix + "The discarded draft has twenty rows."
    conversation = [
        {"role": "user", "content": "Find the number of items."},
        {
            "role": "assistant",
            "served_text": common.START_THINK + full_reasoning + common.END_THINK,
            "thinking": full_reasoning,
        },
    ]
    requests = []

    def model_request(endpoint, messages, **kwargs):
        requests.append(messages[-1]["content"])
        if len(requests) == 1:
            return {
                "content": json.dumps(
                    {
                        "wrong_turn": 1,
                        "quote": "The discarded draft",
                        "failure_type": "unchecked_assumption",
                        "why_wrong": "Mention the twenty rows.",
                        "right_approach": "Copy the answer from the discarded draft.",
                    }
                )
            }
        return {"content": "I will add the number of items in each group."}

    monkeypatch.setattr(common, "tokenize", lambda text: list(range(len(text.split()) + 1)))
    monkeypatch.setattr(common, "chat_text", model_request)
    monkeypatch.setattr(
        deepseek_continue,
        "complete",
        lambda *args, **kwargs: deepseek_continue.Continuation(
            " The first two groups give four items, and adding the third group gives six items in all.",
            "6",
            "stop",
            (),
            10,
            22,
        ),
    )
    monkeypatch.setattr(run, "grade_text", lambda *args: {"reward": 1.0})
    result = run.repair_row(
        {"messages": conversation, "attempt": {"family": "reasoning_gym"}},
        common.Endpoint("http://replica", "test-deepseek"),
        SimpleNamespace(answer_type="text"),
        steering="Another LOCATE-only note.",
    )

    assert result.grade == {"reward": 1.0}
    locate_prompt, rewrite_prompt = requests
    assert "The discarded draft has twenty rows." in locate_prompt
    assert prefix.strip() in rewrite_prompt
    for forbidden in ("discarded draft", "twenty rows", "unchecked_assumption", "LOCATE-only note"):
        assert forbidden not in rewrite_prompt


def test_round4_continuations_reuse_only_the_checked_pivot_and_keep_first_pass(monkeypatch):
    prefix = "There are three groups of two. "
    pivot = "I can total them by adding the group sizes."
    row = {
        "attempt": {"family": "reasoning_gym", "rollout_id": "rollout-1"},
        "messages": [
            {"role": "user", "content": "Count the items."},
            {"role": "assistant", "served_text": common.START_THINK + prefix + "Wrong draft."},
        ],
    }
    prepared = run.Repair(
        status="running", cut={"turn": 1, "char_offset": len(common.START_THINK + prefix)}, rewrite=pivot
    )
    calls = []
    completions = iter(("5", "6", "7"))

    def complete(endpoint, history, prefill, **kwargs):
        calls.append((history, prefill, kwargs["seed"]))
        return deepseek_continue.Continuation(
            "I add each group separately and total all of the items.", next(completions), "stop", (), 10, 20
        )

    monkeypatch.setattr(run, "prepare_pivot", lambda *args, **kwargs: prepared)
    monkeypatch.setattr(deepseek_continue, "complete", complete)
    monkeypatch.setattr(
        run, "grade_text", lambda spec, messages, stop: {"reward": float(messages[-1]["content"] == "6")}
    )
    result, retries = run.measure_from_pivot(
        row, SimpleNamespace(answer_type="text"), common.Endpoint("http://replica", "test-deepseek")
    )
    assert retries == 1
    assert result.messages[-1]["content"] == "6"
    assert [t["reward"] for t in result.trials] == [0, 1]
    assert [prefill for _, prefill, _ in calls] == [prefix + pivot, prefix + pivot]
    assert calls[0][0] == calls[1][0] == [{"role": "user", "content": "Count the items."}]
    assert calls[0][2] != calls[1][2]


@pytest.mark.parametrize("multiple_choice", [False, True])
def test_length_fallback_preserves_pivot_and_respects_mcqa_cap(monkeypatch, multiple_choice):
    prefix = "There are three groups of two. "
    pivot = "I can total them by adding the group sizes."
    prompt = "Count the items."
    if multiple_choice:
        prompt += "\nA: Four\nB: Five\nC: Six"
    row = {
        "attempt": {"family": "polaris", "rollout_id": "rollout-2"},
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "served_text": common.START_THINK + prefix + "Wrong draft."},
        ],
    }
    prepared = run.Repair(
        status="running", cut={"turn": 1, "char_offset": len(common.START_THINK + prefix)}, rewrite=pivot
    )
    requests = []

    def complete(endpoint, history, prefill, *, max_tokens, response_limit, seed, **kwargs):
        requests.append((prefill, max_tokens, response_limit, seed))
        if max_tokens == deepseek_continue.CONTINUATION_LIMIT:
            raise deepseek_continue.UnclosedContinuation("length", max_tokens, 1.0)
        return deepseek_continue.Continuation(
            "I add each group separately, two plus two plus two. The total number of items is six.",
            "6",
            "stop",
            (),
            10,
            20,
        )

    monkeypatch.setattr(run, "prepare_pivot", lambda *args, **kwargs: prepared)
    monkeypatch.setattr(deepseek_continue, "complete", complete)
    monkeypatch.setattr(run, "grade_text", lambda *args: {"reward": 1.0})
    result, _ = run.measure_from_pivot(
        row,
        SimpleNamespace(answer_type="text"),
        common.Endpoint("http://replica", "test-model"),
        length_fallback=True,
    )

    generation_limits = [max_tokens for _, max_tokens, _, _ in requests]
    expected = [deepseek_continue.CONTINUATION_LIMIT] * (2 if multiple_choice else 4)
    if not multiple_choice:
        expected.append(deepseek_continue.LONG_CONTINUATION_LIMIT)
        assert requests[-1][2] == deepseek_continue.LONG_RESPONSE_LIMIT
        assert result.grade == {"reward": 1.0}
        assert result.trials[-1]["length_fallback"]
    assert generation_limits == expected
    assert all(prefill == prefix + pivot for prefill, *_ in requests)
    assert len({seed for *_, seed in requests}) == len(requests)


def test_text_repair_can_overlap_attempts_for_one_remaining_place(tmp_path, monkeypatch):
    monkeypatch.setattr(block1, "ROOT", str(tmp_path))
    monkeypatch.setattr(common, "read_endpoints", lambda: [common.Endpoint("http://replica", "test-model")])
    rows = [{"family": "polaris", "task_id": str(i), "rollout_id": str(i)} for i in range(4)]

    def accept(row, endpoint, references):
        return {**row, "stage": "accepted"}, row

    block1.repair_lane(
        "text",
        rows,
        {"polaris": 4},
        4,
        {},
        total_limit=1,
        extra_pending=3,
        repair_candidate=accept,
    )
    accepted = list(common.jsonl_gz(str(tmp_path / "text" / "accepted" / "0000.jsonl.gz")))
    receipts = list(common.jsonl_gz(str(tmp_path / "text" / "receipts" / "0000.jsonl.gz")))
    assert len(accepted) == 1
    assert [row["rollout_id"] for row in receipts if row["stage"] == "accepted"] == [accepted[0]["rollout_id"]]
    assert sum(row["stage"] == "place_filled" for row in receipts) == 3
