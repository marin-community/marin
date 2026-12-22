# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Walk the source queue: two queues, priority edits, check-off, add and reorder."""

import re
from pathlib import Path

from marina.applets import parse_applet_manifest
from marina.journeys import Journey
from playwright.sync_api import expect

APP = Path(__file__).resolve().parents[1]


def open_queue(journey: Journey) -> None:
    manifest = parse_applet_manifest((APP / "applet.toml").read_bytes())
    journey.page.goto(f"{journey.origin}/a/{manifest.applet_id}/")
    expect(journey.page.locator("#rows-rl tr").first).to_be_visible()


def row_of(journey: Journey, kind: str, name: str):
    return journey.page.locator(f"#rows-{kind} tr", has_text=name).first


def select_sft(journey: Journey) -> None:
    journey.page.locator("#tab-sft").click()
    expect(journey.page.locator("#panel-sft")).to_be_visible()


def test_both_queues_have_their_own_tab(journey: Journey) -> None:
    open_queue(journey)
    expect(journey.page.locator("#panel-rl")).to_be_visible()
    expect(journey.page.locator("#panel-sft")).to_be_hidden()
    expect(journey.page.locator("#count-rl")).not_to_have_text("—")
    journey.sees("RL queue").sees("SFT queue").shoot("rl-queue")

    select_sft(journey)
    expect(journey.page.locator("#panel-rl")).to_be_hidden()
    expect(journey.page.locator("#rows-sft tr").first).to_be_visible()
    # SFT sources are ordered, not prioritized.
    expect(journey.page.locator("#rows-sft select.priority-select")).to_have_count(0)
    journey.shoot("sft-queue")


def test_priority_edit_records_a_reason_and_history(journey: Journey) -> None:
    open_queue(journey)
    journey.page.get_by_label("Find").first.fill("FWeindel NL2Bash")
    row = row_of(journey, "rl", "FWeindel NL2Bash")
    expect(row).to_be_visible()
    expect(row.locator("select.priority-select")).to_have_value("P0")

    row.locator("select.priority-select").select_option("P1")
    expect(row_of(journey, "rl", "FWeindel NL2Bash").locator("select.priority-select")).to_have_value("P1")

    row = row_of(journey, "rl", "FWeindel NL2Bash")
    row.get_by_role("button", name="Edit").click()
    panel = journey.page.locator("tr[data-edit]")
    panel.get_by_label("Why that priority").fill("terminal tool use with a converter already in progress")
    panel.get_by_role("button", name="Save").click()
    row = row_of(journey, "rl", "FWeindel NL2Bash")
    expect(row.locator("div.source-detail", has_text="terminal tool use")).to_be_visible()

    row.get_by_role("button", name="History").click()
    expect(journey.page.locator("tr[data-history] .history-list")).to_contain_text("reprioritize")


def test_unsure_rows_carry_a_review_flag_that_a_person_can_clear(journey: Journey) -> None:
    open_queue(journey)
    journey.page.get_by_label("Find").first.fill("qa-abstention")
    row = row_of(journey, "rl", "qa-abstention")
    expect(row.locator(".review-flag")).to_be_visible()
    row.get_by_role("button", name="Reviewed").click()
    expect(row_of(journey, "rl", "qa-abstention").locator(".review-flag")).to_have_count(0)


def test_checking_off_records_who_and_when(journey: Journey) -> None:
    open_queue(journey)
    journey.page.get_by_label("Find").first.fill("pafitis:hardmath")
    row = row_of(journey, "rl", "pafitis:hardmath")
    expect(row.locator(".badge.state-in_progress")).to_be_visible()

    row.get_by_role("button", name="Check off").click()
    row = row_of(journey, "rl", "pafitis:hardmath")
    expect(row.locator(".badge.state-ingested")).to_be_visible()
    expect(row).to_contain_text("Ingested")
    expect(row.locator("td").nth(3)).to_contain_text("by ")

    row.get_by_role("button", name="Reopen").click()
    row = row_of(journey, "rl", "pafitis:hardmath")
    expect(row.locator(".badge.state-not_started")).to_be_visible()


def test_adding_a_source_appends_it_to_its_queue(journey: Journey) -> None:
    open_queue(journey)
    select_sft(journey)
    journey.page.locator("summary", has_text="Add a source").click()
    journey.page.get_by_label("Source name").fill("Journey example traces")
    journey.page.get_by_label("Kind").select_option(label="SFT")
    journey.page.get_by_label("Source link").fill("https://huggingface.co/datasets/example/traces")
    journey.page.get_by_label("Queue owner").fill("journey")
    journey.click("Add to queue")
    expect(journey.page.locator("#add-feedback")).to_contain_text("Added Journey example traces")

    row = row_of(journey, "sft", "Journey example traces")
    expect(row).to_be_visible()
    expect(row).to_contain_text("added by hand")


def test_edit_panel_saves_owner_and_notes(journey: Journey) -> None:
    open_queue(journey)
    journey.page.get_by_label("Find").first.fill("MiMo-V2.6-RL-oss__music")
    row = row_of(journey, "rl", "MiMo-V2.6-RL-oss__music")
    row.get_by_role("button", name="Edit").click()
    journey.shoot("edit-panel")
    panel = journey.page.locator("tr[data-edit]")
    panel.get_by_label("Owner", exact=True).fill("data-team")
    panel.get_by_label("Notes", exact=True).fill("general lane owns the MiMo subset")
    panel.get_by_role("button", name="Save").click()
    row = row_of(journey, "rl", "MiMo-V2.6-RL-oss__music")
    expect(row).to_contain_text("data-team")
    row.get_by_role("button", name="History").click()
    expect(journey.page.locator("tr[data-history] .history-list")).to_contain_text("edit")


def test_ordering_by_priority_rewrites_the_queue(journey: Journey) -> None:
    open_queue(journey)
    journey.click("Order by priority")
    expect(journey.page.locator("#footer")).to_contain_text("Queue order now follows priority")
