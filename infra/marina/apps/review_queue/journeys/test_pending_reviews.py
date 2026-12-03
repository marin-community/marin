# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from marina.applets import parse_applet_manifest
from marina.journeys import Journey
from playwright.sync_api import expect

STATUS_PILL = ".status-pill"
PULL_URL = "https://github.com/marin-community/marin/pull/"


def pull(
    number: int,
    day: int,
    requested: tuple[str, ...],
    reviewed: tuple[tuple[str, bool, int], ...] = (),
    *,
    approved_by: tuple[str, ...] = (),
) -> dict:
    return {
        "number": number,
        "title": f"PR {number}",
        "html_url": f"{PULL_URL}{number}",
        "created_at": f"2026-11-{day:02d}T00:00:00Z",
        "updated_at": "2026-11-30T00:00:00Z",
        "requested_reviewers": [{"login": login} for login in requested],
        "reviewed_reviewers": [
            {"login": login, "changes_since_review": changed, "submitted_at": f"2026-11-{reviewed_day:02d}T00:00:00Z"}
            for login, changed, reviewed_day in reviewed
        ],
        "requested_teams": [],
        "activity": {login.lower(): "approved" if login in approved_by else "feedback" for login, _, _ in reviewed},
        "lines": 42,
    }


def open_queue(journey: Journey, pulls: list[dict]) -> str:
    manifest = parse_applet_manifest((Path(__file__).resolve().parents[1] / "applet.toml").read_bytes())
    base = f"{journey.origin}/a/{manifest.applet_id}/"
    snapshot = {
        "prs": pulls,
        "stats": {},
        "refreshed_at": "2026-12-01T00:00:00Z",
        "history_days": 7,
        "sync": {"completed": len(pulls), "total": len(pulls), "history_discovered": True},
    }
    page = journey.page
    page.route("**/v/*/api/queue", lambda route: route.fulfill(json=snapshot))
    page.route("**/v/*/api/sync", lambda route: route.fulfill(json={"retry_in": 3600}))

    page.goto(f"{base}#reviewer=alice")
    return base


def test_personal_queue_prioritizes_pending_reviews(journey: Journey) -> None:
    pulls = [
        pull(1, 19, (), (("Alice", True, 25), ("Bob", False, 26)), approved_by=("Bob",)),
        pull(2, 18, ("Alice",), (("Alice", False, 27),)),
        pull(3, 20, (), (("Alice", False, 22),)),
        pull(4, 19, ("Bob",)),
        pull(5, 21, ("Alice",)),
        pull(6, 12, (), (("Alice", False, 24),)),
        pull(7, 17, (), (("Alice", True, 28),), approved_by=("Alice",)),
    ]
    open_queue(journey, pulls)
    page = journey.page
    personal = page.get_by_role("region", name="Personal queue")
    active = personal.get_by_role("list", name="Needs review")
    reviewed = personal.get_by_role("list", name="Reviewed")
    links = active.get_by_role("link")
    order = ["#5 PR 5", "#1 PR 1", "#2 PR 2", "#7 PR 7", "#6 PR 6", "#3 PR 3"]
    pills = ["Needs review", "Updated", "Re-requested", "Approved", "Reviewed", "Reviewed"]
    expect(personal.get_by_role("heading", name=re.compile(r"\b3 pending\b"))).to_be_visible()
    expect(links).to_have_text(order[:3])
    expect(reviewed).to_have_count(0)
    personal.get_by_text("Reviewed (3)", exact=True).click()
    expect(reviewed.get_by_role("link")).to_have_text(order[3:])
    expect(personal.locator(STATUS_PILL)).to_have_text(pills)
    expect(links.first).to_have_attribute("href", f"{PULL_URL}5")

    workload = page.get_by_role("region", name="Reviewer workload")
    workload.get_by_role("button", name="Alice", exact=False).filter(has_text="View PRs").click()
    open_prs = workload.locator("#prs-alice")
    expect(open_prs.get_by_role("link")).to_have_text(order)
    expect(open_prs.locator(STATUS_PILL)).to_have_text(pills)
    expect(open_prs.locator(".pr-row").nth(1).locator("time").last).to_have_attribute("datetime", "2026-11-25T00:00:00Z")

    pulls[0] = pull(1, 19, (), (("Alice", False, 29),))
    page.get_by_role("button", name="Refresh", exact=True).click()
    expect(personal.get_by_role("heading", name=re.compile(r"\b2 pending\b"))).to_be_visible()
    expect(links).to_have_text(["#5 PR 5", "#2 PR 2"])
    expect(reviewed.get_by_role("link")).to_have_text(["#1 PR 1", "#7 PR 7", "#6 PR 6", "#3 PR 3"])
    expect(personal.locator(STATUS_PILL)).to_have_text(
        ["Needs review", "Re-requested", "Reviewed", "Approved", "Reviewed", "Reviewed"]
    )

    pulls[-1]["requested_reviewers"] = [{"login": "Alice"}]
    page.get_by_role("button", name="Refresh", exact=True).click()
    expect(personal.get_by_role("heading", name=re.compile(r"\b3 pending\b"))).to_be_visible()
    expect(links).to_have_text(["#5 PR 5", "#2 PR 2", "#7 PR 7"])
    pills = ["Needs review", "Re-requested", "Re-requested", "Reviewed", "Reviewed", "Reviewed"]
    expect(personal.locator(STATUS_PILL)).to_have_text(pills)
    expect(open_prs.locator(STATUS_PILL)).to_have_text(pills)


def test_snooze_keyboard_selection_preserves_focus_and_can_be_undone(journey: Journey) -> None:
    page = journey.page
    open_queue(journey, [pull(1, 19, ("Alice",)), pull(2, 20, ("Alice",))])
    personal = page.get_by_role("region", name="Personal queue")
    active = personal.get_by_role("list", name="Needs review")
    snoozed = personal.get_by_role("list", name="Snoozed")
    first = active.get_by_label("Snooze PR #1", exact=True)
    second = active.get_by_label("Snooze PR #2", exact=True)
    day = personal.get_by_role("button", name="Snooze for 1 day")

    first.focus()
    first.press("Enter")
    page.keyboard.press("Tab")
    expect(day).to_be_focused()
    day.press("Escape")
    expect(day).to_have_count(0)
    expect(first).to_be_focused()

    first.press("Enter")
    page.keyboard.press("Tab")
    page.keyboard.press("Enter")
    expect(second).to_be_focused()
    expect(active.get_by_role("link")).to_have_text(["#2 PR 2"])
    expect(snoozed).to_have_count(0)
    personal.get_by_role("button", name="Undo").click()
    expect(active.get_by_role("link")).to_have_text(["#1 PR 1", "#2 PR 2"])
    expect(first).to_be_focused()


def test_snoozes_survive_reload_and_expire_per_reviewer(journey: Journey) -> None:
    page = journey.page
    page.clock.install(time=datetime(2026, 12, 1, 12, tzinfo=UTC))
    open_queue(journey, [pull(1, 19, ("Alice", "Bob")), pull(2, 20, ("Alice",))])
    personal = page.get_by_role("region", name="Personal queue")
    active = personal.get_by_role("list", name="Needs review")
    snoozed = personal.get_by_role("list", name="Snoozed")
    first = active.get_by_label("Snooze PR #1", exact=True)
    second = active.get_by_label("Snooze PR #2", exact=True)
    day = personal.get_by_role("button", name="Snooze for 1 day")
    week = personal.get_by_role("button", name="Snooze for 1 week")

    first.click()
    day.click()
    second.click()
    week.click()
    page.reload()
    expect(personal.get_by_role("heading", name="@alice · 0 pending")).to_be_visible()
    expect(snoozed).to_have_count(0)
    personal.get_by_text("Snoozed (2)", exact=True).click()
    expect(snoozed.get_by_role("link")).to_have_text(["#1 PR 1", "#2 PR 2"])
    expect(snoozed.locator("time").first).to_have_attribute("datetime", re.compile(r"^2026-12-02T12:"))
    expect(snoozed.locator("time").last).to_have_attribute("datetime", re.compile(r"^2026-12-08T12:"))

    reviewer = personal.get_by_role("combobox", name="GitHub handle")
    reviewer.fill("Bob")
    reviewer.press("Enter")
    expect(active.get_by_role("link")).to_have_text(["#1 PR 1"])
    reviewer.fill("Alice")
    reviewer.press("Enter")
    expect(personal.get_by_role("heading", name="@alice · 0 pending")).to_be_visible()
    personal.get_by_text("Snoozed (2)", exact=True).click()

    page.clock.fast_forward(timedelta(days=1) // timedelta(milliseconds=1))
    expect(active.get_by_role("link")).to_have_text(["#1 PR 1"])
    expect(snoozed.get_by_role("link")).to_have_text(["#2 PR 2"])
    snoozed.get_by_role("button", name="Unsnooze PR #2").click()
    expect(active.get_by_role("link")).to_have_text(["#1 PR 1", "#2 PR 2"])
    expect(personal.get_by_text(re.compile(r"^Snoozed \("))).to_have_count(0)


def test_personal_queue_remembers_selected_reviewer(journey: Journey) -> None:
    base = open_queue(journey, [pull(1, 21, ("Alice",)), pull(2, 19, ("Bob",))])
    page = journey.page
    personal = page.get_by_role("region", name="Personal queue")
    links = personal.get_by_role("link")
    expect(links).to_have_text(["#1 PR 1"])

    reviewer = personal.get_by_role("combobox", name="GitHub handle")
    reviewer.fill("@Bob")
    personal.get_by_role("button", name="Show queue").click()
    expect(page).to_have_url(f"{base}#reviewer=bob")
    page.reload()
    expect(reviewer).to_have_value("bob")
    expect(links).to_have_text(["#2 PR 2"])

    page.goto(f"{base}#reviewer=alice")
    expect(links).to_have_text(["#1 PR 1"])
