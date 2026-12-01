# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime

import pytest

from scripts.ops import pr_review_reminders as reminders


def timeline_event(kind, timestamp, *, requested=None, user=None, user_type="User", body=None):
    return dict(event=kind, timestamp=timestamp, requested=requested, user=user, user_type=user_type, body=body)


def test_monday_digest_keeps_only_due_reviewers_and_active_internal_prs(monkeypatch):
    friday = "2026-11-20T18:00:00Z"
    thursday = "2026-11-19T23:00:00Z"
    monday = datetime.fromisoformat("2026-11-23T18:00:00Z")
    pull = dict(
        number=10,
        title="Fix <queue> & wakeups",
        draft=False,
        created_at=thursday,
        updated_at="2026-11-20T18:01:00Z",
        author="member",
        author_type="User",
        reviewers=["early", "requested-again", "commenter", "reviewer", "inline", "committer"],
    )
    pulls = [
        pull,
        dict(pull, number=11, draft=True),
        dict(pull, number=12, author="external"),
        dict(pull, number=13, created_at=friday),
        dict(pull, number=14, reviewers=[]),
        dict(pull, number=15, updated_at="2026-11-16T17:59:59Z"),
    ]

    timeline = [
        timeline_event("review_requested", thursday, requested="early"),
        timeline_event("commented", "2026-11-20T16:00:00Z", user="early"),
        timeline_event("review_requested", friday, requested="requested-again"),
        timeline_event("commented", friday, user="commenter"),
        timeline_event("reviewed", friday, user="reviewer"),
        timeline_event("commented", pull["updated_at"], user="member"),
    ]

    responses = {
        "pulls?state=open&sort=updated&direction=desc": pulls,
        "issues/10/timeline": timeline,
        "pulls/10/comments": [{"user": "inline", "user_type": "User", "body": "Feedback", "timestamp": friday}],
        "pulls/10/commits": [timeline_event("committed", friday, user="committer")],
    }
    monkeypatch.setattr(reminders, "records", lambda endpoint, _fields: responses[endpoint])
    monkeypatch.setattr(reminders, "has_write_access", lambda login: login == "member")
    (line,) = reminders.reminder_lines(monday)
    assert "<https://github.com/marin-community/marin/pull/10|#10>" in line
    assert "Fix &lt;queue&gt; &amp; wakeups" in line
    assert "2d 23h" in line
    assert "early (3d 2h)" in line
    assert len(line.splitlines()) == 1
    assert all(name not in line for name in pull["reviewers"] if name != "early")


@pytest.mark.parametrize(
    ("request_type", "commit_actor", "review_due"),
    [
        ("Bot", None, False),
        ("User", None, True),
        ("Bot", ("author", "User"), True),
        ("Bot", (None, None), True),
        ("Bot", ("automation[bot]", "Bot"), False),
    ],
    ids=["bot-rerequest", "human-rerequest", "author-commit", "unlinked-commit", "bot-commit"],
)
def test_digest_requires_human_activity_after_review(monkeypatch, request_type, commit_actor, review_due):
    pull = dict(
        number=12228,
        title="Run evaluations against an API",
        draft=False,
        created_at="2026-11-24T21:05:39Z",
        updated_at="2026-11-26T04:00:00Z",
        author="author",
        author_type="User",
        reviewers=["reviewer"],
    )
    responses = {
        "pulls?state=open&sort=updated&direction=desc": [pull],
        "issues/12228/timeline": [
            timeline_event("review_requested", "2026-11-24T21:05:41Z", requested="reviewer"),
            timeline_event("reviewed", "2026-11-25T21:43:04Z", user="reviewer"),
            timeline_event(
                "review_requested",
                "2026-11-26T01:14:31Z",
                requested="reviewer",
                user="requester",
                user_type=request_type,
            ),
            timeline_event("commented", "2026-11-26T03:00:00Z", user="automation[bot]", user_type="Bot"),
            timeline_event("commented", "2026-11-26T04:00:00Z", user="author", body="🤖 Checks passed"),
        ],
        "pulls/12228/comments": [],
        "pulls/12228/commits": [],
    }
    if commit_actor is not None:
        login, actor_type = commit_actor
        responses["pulls/12228/commits"] = [
            timeline_event("committed", "2026-11-26T02:00:00Z", user=login, user_type=actor_type)
        ]
    monkeypatch.setattr(reminders, "records", lambda endpoint, _fields: responses[endpoint])
    monkeypatch.setattr(reminders, "has_write_access", lambda login: True)

    lines = list(reminders.reminder_lines(datetime.fromisoformat("2026-11-27T18:00:00Z")))
    if review_due:
        (line,) = lines
        assert "reviewer (1d 16h)" in line
    else:
        assert lines == []


def test_digest_lists_only_the_reviewers_with_new_human_activity(monkeypatch):
    pull = dict(
        number=10,
        title="Update the queue",
        draft=False,
        created_at="2026-11-23T18:00:00Z",
        updated_at="2026-11-26T08:00:00Z",
        author="author",
        author_type="User",
        reviewers=["Alice", "Bob"],
    )
    timeline = [
        timeline_event("reviewed", "2026-11-24T18:00:00Z", user="bob"),
        timeline_event("commented", "2026-11-25T18:00:00Z", user="author", body="Fixed the race."),
        timeline_event("reviewed", "2026-11-26T06:00:00Z", user="alice"),
        timeline_event("review_requested", pull["updated_at"], requested="Alice"),
        timeline_event("review_requested", pull["updated_at"], requested="Bob", user="author"),
    ]
    responses = {
        "pulls?state=open&sort=updated&direction=desc": [pull],
        "issues/10/timeline": timeline,
        "pulls/10/comments": [],
        "pulls/10/commits": [],
    }
    monkeypatch.setattr(reminders, "records", lambda endpoint, _fields: responses[endpoint])
    monkeypatch.setattr(reminders, "has_write_access", lambda login: True)

    (line,) = reminders.reminder_lines(datetime.fromisoformat("2026-11-30T18:00:00Z"))
    assert "Waiting on Bob (4d 10h)" in line
    assert "Alice" not in line
    assert "Human activity 4d 10h ago" in line


def test_digest_does_not_count_bot_activity_as_recent_work(monkeypatch):
    old = "2026-11-06T07:33:20Z"
    recent = "2026-11-30T08:24:00Z"
    pull = dict(
        number=10948,
        title="Select inference executors",
        draft=False,
        created_at=old,
        updated_at=recent,
        author="author",
        author_type="User",
        reviewers=["reviewer"],
    )
    responses = {
        "pulls?state=open&sort=updated&direction=desc": [pull],
        "issues/10948/timeline": [
            timeline_event("review_requested", old, requested="reviewer"),
            timeline_event("commented", recent, user="github-actions[bot]", user_type="Bot"),
            dict(timeline_event("reviewed", recent, user="agent-operator"), review_id=1, state="commented"),
        ],
        "pulls/10948/comments": [
            dict(timeline_event("inline_comment", recent, user="agent-operator", body="🤖 Automated note"), review_id=1),
        ],
        "pulls/10948/commits": [timeline_event("committed", old, user="author")],
    }
    monkeypatch.setattr(reminders, "records", lambda endpoint, _fields: responses[endpoint])
    monkeypatch.setattr(reminders, "has_write_access", lambda login: True)

    assert list(reminders.reminder_lines(datetime.fromisoformat("2026-11-30T18:00:00Z"))) == []


def test_digest_splits_at_pr_boundaries_only_when_needed():
    lines = [f"<https://github.com/marin-community/marin/pull/{number}|#{number}>  reviewer" for number in range(100)]
    parts = reminders.messages(lines)
    assert len(parts) == 2
    assert all(len(part.encode()) <= 4000 for part in parts)
    assert all(
        "<https://applets.marina.oa.dev/a/e7b980b8-4e26-4729-a2ca-0e21ed3b8544/|" in part.splitlines()[0]
        for part in parts
    )
    assert [line for part in parts for line in part.splitlines()[1:]] == lines
    assert reminders.messages([]) == []
