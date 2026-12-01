# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from marina.applets import parse_applet_manifest
from marina.journeys import Journey
from playwright.sync_api import expect

PULL_URL = "https://github.com/marin-community/marin/pull/"


def pull(number: int, day: int, requested: tuple[str, ...], reviewed: tuple[tuple[str, bool], ...] = ()) -> dict:
    return {
        "number": number,
        "title": f"PR {number}",
        "html_url": f"{PULL_URL}{number}",
        "created_at": f"2026-11-{day:02d}T00:00:00Z",
        "requested_reviewers": [{"login": login} for login in requested],
        "reviewed_reviewers": [{"login": login, "changes_since_review": changed} for login, changed in reviewed],
        "requested_teams": [],
        "activity": {},
        "lines": 42,
    }


def test_stable_reviewer_bookmark_keeps_pending_queue_across_reload(journey: Journey) -> None:
    manifest = parse_applet_manifest((Path(__file__).resolve().parents[1] / "applet.toml").read_bytes())
    base = f"{journey.origin}/a/{manifest.applet_id}/"
    pulls = [
        pull(1, 29, ("Alice",), (("Alice", True),)),
        pull(2, 24, ("Alice",), (("Alice", False),)),
        pull(3, 20, (), (("Alice", False),)),
        pull(4, 19, ("Bob",)),
    ]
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

    bookmark = f"{base}#reviewer=alice"
    page.goto(bookmark)
    pending = page.get_by_role("region", name="Pending reviews")
    links = pending.get_by_role("link")
    expect(links).to_have_text(["#2 PR 2", "#1 PR 1"])
    expect(links.first).to_have_attribute("href", f"{PULL_URL}2")
    rows = pending.get_by_role("listitem")
    unchanged = rows.filter(has=page.get_by_role("link", name="#2 PR 2", exact=True))
    changed = rows.filter(has=page.get_by_role("link", name="#1 PR 1", exact=True))
    expect(unchanged.get_by_text("Unchanged since review", exact=True)).to_be_visible()
    expect(changed.get_by_text("Changed since review", exact=True)).to_be_visible()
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
    expect(links).to_have_text(["#4 PR 4"])

    page.goto(bookmark)
    expect(links).to_have_text(["#2 PR 2"])
