# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from urllib.parse import parse_qs, urlsplit

from marina.journeys import Journey
from playwright.sync_api import expect


def test_incorrect_sample_can_be_opened_and_shared_with_its_grading_evidence(journey: Journey) -> None:
    journey.visit("/inspect")
    page = journey.page
    expect(page).to_have_url(re.compile(r"/runs\?.*\bstatus=succeeded"))
    search = page.get_by_role("searchbox", name="Search runs", exact=True)
    search.fill("native-fixture-mmlu")
    search.press("Enter")
    page.get_by_role("link", name="Samples for mmlu", exact=True).click()
    expect(page).to_have_url(re.compile(r"/runs/native-fixture-mmlu/samples(?:\?|$)"))
    expect(page.get_by_role("button", name=re.compile(r"^all\s*\(3\)$", re.IGNORECASE))).to_be_visible()
    page.get_by_role("button", name=re.compile(r"^incorrect\s*\(1\)$", re.IGNORECASE)).click()
    journey.sees("1 of 1").sees("doc 1")
    journey.sees("Which option is correct for question 1?").sees("score 0").sees("picked A, gold B")
    expect(page.get_by_text("model pick", exact=True)).to_be_visible()
    expect(page.get_by_text("target", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Next", exact=True)).to_be_disabled()
    journey.shoot("incorrect-sample")

    query = parse_qs(urlsplit(page.url).query)
    assert query["task"] == ["mmlu"]
    assert query["filter"] == ["incorrect"]
    page.reload(wait_until="domcontentloaded")
    journey.sees("Which option is correct for question 1?").sees("score 0")


def test_agent_transcript_links_a_step_and_shows_scoring_and_metadata(journey: Journey) -> None:
    journey.visit("/runs/snowball-2026.07.20-aime/samples?task=aime&filter=all&i=0")
    page = journey.page
    journey.sees("I'll compute it step by step and run the check.").sees("3 steps")
    call = page.get_by_role("region", name="Tool call edit_file", exact=True)
    expect(call).to_contain_text("path=answer.txt")
    expect(call).to_contain_text("edited answer.txt")
    expect(page.get_by_text("The task needs one multiplication")).not_to_be_visible()
    page.get_by_text(re.compile(r"Reasoning · \d+ chars")).click()
    expect(page.get_by_text("The task needs one multiplication")).to_be_visible()

    page.get_by_role("searchbox", name="Search transcript", exact=True).fill("final answer")
    journey.sees("1 of 3 steps")
    expect(page.get_by_text("I'll compute it step by step")).not_to_be_visible()
    page.get_by_role("searchbox", name="Search transcript", exact=True).fill("")
    page.get_by_role("article").get_by_role("link", name="Step 2", exact=True).click()
    expect(page).to_have_url(re.compile(r"[?&]step=2(?:&|$)"))
    journey.shoot("agent-transcript")

    page.get_by_role("tab", name="Scoring", exact=True).click()
    expect(page).to_have_url(re.compile(r"[?&]tab=scoring(?:&|$)"))
    journey.sees("Grader output").sees("primary")
    verifier = page.locator("section").filter(has_text="Verifier output")
    expect(verifier.get_by_role("listitem").filter(has_text="test_answer_matches")).to_contain_text("PASSED")
    expect(verifier).to_contain_text("reward: 1.0")
    expect(verifier).to_contain_text("No stderr: not written by this trial.")
    journey.shoot("agent-scoring")

    page.get_by_role("tab", name="Metadata", exact=True).click()
    journey.sees("Dataset row").sees("task_id")
    page.reload(wait_until="domcontentloaded")
    journey.sees("Dataset row")


def test_curated_generation_sample_shows_its_conversation_with_reasoning_apart(journey: Journey) -> None:
    journey.visit("/runs/native-fixture-gsm8k-0shot/samples?task=gsm8k-0shot&filter=all&i=0")
    page = journey.page
    journey.sees("Solve problem 0. Give the final answer.").sees("The answer is 42.").sees("2 steps")
    reasoning = page.get_by_text(re.compile(r"Reasoning · \d+ chars"))
    expect(page.get_by_text("adding the terms")).to_be_hidden()
    reasoning.click()
    expect(page.get_by_text("adding the terms")).to_be_visible()
    expect(page.get_by_text("Extracted", exact=True)).to_be_visible()
    journey.shoot("curated-generation-sample")


def test_curated_sample_without_a_recorded_conversation_keeps_its_grading_and_answer(journey: Journey) -> None:
    journey.visit("/runs/native-fixture-gsm8k-0shot/samples?task=gsm8k-0shot&filter=all&i=2")
    journey.sees("doc 2").sees("score 1").sees("42")
    expect(journey.page.get_by_text("Extracted", exact=True)).to_be_visible()
    expect(journey.page.get_by_text("Target", exact=True)).to_be_visible()
