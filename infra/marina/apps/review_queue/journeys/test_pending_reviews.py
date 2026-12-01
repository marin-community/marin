# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from marina.journeys import Journey
from playwright.sync_api import expect

APPLET_ID = "e7b980b8-4e26-4729-a2ca-0e21ed3b8544"
PULL_URL = "https://github.com/marin-community/marin/pull/"


def pull(number: int, day: int, requested: tuple[str, ...], reviewed: tuple[str, ...] = ()) -> dict:
    return {
        "number": number,
        "title": f"PR {number}",
        "html_url": f"{PULL_URL}{number}",
        "created_at": f"2026-11-{day:02d}T00:00:00Z",
        "requested_reviewers": [{"login": login} for login in requested],
        "reviewed_reviewers": [{"login": login} for login in reviewed],
        "requested_teams": [],
        "activity": {},
        "lines": 42,
    }


def test_stable_reviewer_bookmark_keeps_pending_queue_across_reload(journey: Journey) -> None:
    base = f"{journey.origin}/a/{APPLET_ID}/"
    pulls = [pull(1, 29, ("Alice",)), pull(2, 24, ("Alice",), ("Alice",)), pull(3, 20, (), ("Alice",))]
    snapshot = {
        "prs": pulls,
        "stats": {},
        "refreshed_at": "2026-12-01T00:00:00Z",
        "history_days": 7,
        "sync": {"completed": 3, "total": 3, "history_discovered": True},
    }
    page = journey.page
    page.route("**/v/*/api/queue", lambda route: route.fulfill(json=snapshot))
    page.route("**/v/*/api/sync", lambda route: route.fulfill(json={"retry_in": 3600}))

    bookmark = f"{base}#reviewer=alice"
    page.goto(bookmark)
    pending = page.get_by_role("region", name="Pending reviews")
    links = pending.get_by_role("link")
    expect(links).to_have_text(["#2 PR 2", "#1 PR 1"])
    expect(links.first).to_have_attribute("href", f"{PULL_URL}2")
    expect(page).to_have_url(bookmark)

    pulls.pop(0)
    page.get_by_role("button", name="Refresh", exact=True).click()
    expect(links).to_have_text(["#2 PR 2"])

    reviewer = pending.get_by_role("combobox", name="GitHub handle")
    reviewer.fill("@Bob")
    pending.get_by_role("button", name="Show queue").click()
    expect(page).to_have_url(f"{base}#reviewer=bob")
    page.reload()
    expect(reviewer).to_have_value("bob")
    expect(pending.get_by_text("No open PRs awaiting review from @bob.")).to_be_visible()

    page.goto(bookmark)
    expect(links).to_have_text(["#2 PR 2"])
