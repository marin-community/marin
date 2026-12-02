# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from datetime import UTC, datetime

import httpx
from sqlalchemy import Connection, bindparam, create_engine, text
from sqlalchemy.dialects.postgresql import JSONB

from infra.marina.apps.review_queue import app

PULL_URL = "https://github.com/marin-community/marin/pull/"


def test_author_reply_does_not_assign_the_author_to_their_own_pull_request():
    # GitHub can store a reply to review feedback as a COMMENTED review.
    timeline = [
        {
            "event": "review_requested",
            "requested_reviewer": {"login": "Reviewer"},
            "created_at": "2026-11-24T15:00:00Z",
        },
        {
            "event": "reviewed",
            "state": "changes_requested",
            "user": {"type": "User", "login": "Reviewer"},
            "submitted_at": "2026-11-24T17:00:00Z",
        },
        {
            "event": "reviewed",
            "state": "commented",
            "user": {"type": "User", "login": "Author"},
            "submitted_at": "2026-11-24T17:05:00Z",
        },
    ]

    assert [(fact["login"], fact["response_hours"]) for fact in app.review_facts(timeline, "author")] == [
        ("reviewer", 2.0)
    ]


def test_history_discovers_later_pages_and_keeps_unmodified_prs(monkeypatch):
    cutoff = datetime(2026, 11, 19, tzinfo=UTC)

    def pull(number, day):
        return {
            "number": number,
            "title": f"PR {number}",
            "html_url": f"{PULL_URL}{number}",
            "created_at": "2026-11-18T09:00:00Z",
            "updated_at": f"2026-11-{day}T01:00:00Z",
            "head": {"sha": f"head-{number}"},
            "draft": False,
            "requested_reviewers": [],
            "requested_teams": [],
        }

    pages = [[pull(1, 26)], [pull(2, 24), pull(3, 18)]]
    visited = []

    async def github_get(_client, path, **params):
        assert path == "pulls" and params["state"] == "all" and params["sort"] == "updated"
        page = params["page"]
        visited.append(page)
        links = {"Link": '<https://api.github.com/pulls?page=2>; rel="next"'} if page == 1 else {}
        return httpx.Response(200, headers=links, json=pages[page - 1])

    monkeypatch.setattr(app, "github_get", github_get)
    initial = asyncio.run(app.recent_prs(None, [], cutoff, cutoff))
    assert [pr["number"] for pr in initial] == [1, 2]

    visited.clear()
    pages[0] = [pull(4, 26), pull(5, 25)]
    incremental = asyncio.run(app.recent_prs(None, initial, cutoff, datetime(2026, 11, 26, tzinfo=UTC)))
    assert [pr["number"] for pr in incremental] == [1, 4, 2]
    assert visited == [1]


def test_activity_distinguishes_other_humans_feedback_and_approval():
    def event(login, kind, state=None, user_type="User"):
        return {
            "event": kind,
            "state": state,
            "user": {"login": login, "type": user_type},
            "submitted_at": "2026-11-24T17:00:00Z",
        }

    timeline = [
        event("Author", "commented"),
        event("lint-bot", "reviewed", "approved", "Bot"),
        event("Commenter", "commented"),
        event("Approver", "reviewed", "approved"),
        event("Approver", "commented"),
        event("RaisedIssue", "reviewed", "approved"),
        event("RaisedIssue", "reviewed", "changes_requested"),
        event("Dismissed", "reviewed", "approved"),
        event("Dismissed", "reviewed", "dismissed"),
        event("PendingReviewer", "reviewed", "pending"),
    ]

    assert app.review_activity(timeline, "author") == {
        "commenter": "feedback",
        "approver": "approved",
        "raisedissue": "feedback",
        "dismissed": "feedback",
    }


def test_sync_backfills_review_commits_for_cached_open_pull(database_url: str) -> None:
    number = 12228
    now = datetime.now(UTC)
    updated = now.isoformat()
    pull = {
        "number": number,
        "title": "Example PR",
        "html_url": f"{PULL_URL}{number}",
        "created_at": updated,
        "updated_at": updated,
        "head": {"sha": "current"},
        "draft": False,
        "requested_reviewers": [{"login": "Alice"}, {"login": "Bob"}],
        "requested_teams": [],
        "user": {"login": "Author"},
        "additions": 7,
        "deletions": 3,
    }

    def review(login: str, commit: str) -> dict:
        return {
            "event": "reviewed",
            "state": "commented",
            "user": {"type": "User", "login": login},
            "submitted_at": updated,
            "commit_id": commit,
        }

    def github(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/repos/marin-community/marin/")
        return httpx.Response(
            200,
            json={
                "pulls": [pull],
                f"pulls/{number}": pull,
                f"issues/{number}/timeline": [
                    review("Alice", "previous"),
                    review("Bob", "previous"),
                    review("Alice", "current"),
                ],
            }[path],
        )

    async def sync(connection: Connection) -> None:
        transport = httpx.MockTransport(github)
        async with httpx.AsyncClient(base_url=app.REPO_API, transport=transport) as client:
            await app.sync_prs(connection, client, connection.execute(app.READ_SNAPSHOT).one())

    engine = create_engine(database_url)
    try:
        with engine.begin() as connection:
            app.migrate(connection)
            legacy_pull = app.pr_summary(pull)
            del legacy_pull["head_sha"]
            connection.execute(
                text(
                    "UPDATE queue_snapshot SET refreshed_at = :now, history_since = :cutoff, open_prs = :pulls"
                ).bindparams(bindparam("pulls", type_=JSONB)),
                {"now": now, "cutoff": now - app.HISTORY_WINDOW, "pulls": [legacy_pull]},
            )
            legacy_review = {"login": "alice", "submitted_at": updated, "response_hours": None, "response_at": None}
            connection.execute(
                text(
                    """
                    INSERT INTO review_metadata (number, updated_at, lines, reviews, activity)
                    VALUES (:number, :updated, 10, :reviews, '{}')
                """
                ).bindparams(bindparam("reviews", type_=JSONB)),
                {"number": number, "updated": updated, "reviews": [legacy_review]},
            )
            asyncio.run(sync(connection))
            snapshot = app.queue_payload(connection)
            assert snapshot["prs"][0]["reviewed_reviewers"] == [
                {"login": "alice", "submitted_at": updated, "changes_since_review": False},
                {"login": "bob", "submitted_at": updated, "changes_since_review": True},
            ]
    finally:
        engine.dispose()
