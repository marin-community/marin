# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the Slack digest for outstanding Marin review requests."""

import argparse
import json
import subprocess
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from functools import cache
from html import escape
from textwrap import shorten
from typing import NamedTuple
from zoneinfo import ZoneInfo

REPO = "marin-community/marin"
REVIEW_APPLET = "https://applets.marina.oa.dev/a/e7b980b8-4e26-4729-a2ca-0e21ed3b8544/"
PACIFIC = ZoneInfo("America/Los_Angeles")
SLACK_LIMIT = 4000
AGENT_MARKER = "🤖"


class ReviewWait(NamedTuple):
    since: datetime | None  # GitHub may omit the request time.
    activity_at: datetime


def records(endpoint: str, fields: str) -> list[dict]:
    """Return the jq projection of every record from a repository-relative REST endpoint."""
    separator = "&" if "?" in endpoint else "?"
    result = subprocess.run(
        [
            "gh",
            "api",
            f"repos/{REPO}/{endpoint}{separator}per_page=100",
            "--paginate",
            "--jq",
            f".[] | {fields} | @json",
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return [json.loads(line) for line in result.stdout.splitlines()]


@cache
def has_write_access(login: str) -> bool:
    result = subprocess.run(
        ["gh", "api", f"repos/{REPO}/collaborators/{login}/permission", "--jq", ".permission"],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip() in {"admin", "maintain", "write"}


def previous_weekday(now: datetime) -> datetime:
    cutoff = now.astimezone(PACIFIC) - timedelta(days=1)
    while cutoff.weekday() >= 5:
        cutoff -= timedelta(days=1)
    return cutoff


def elapsed(start: datetime, now: datetime) -> str:
    hours = max(0, (now - start) // timedelta(hours=1))
    days, hours = divmod(hours, 24)
    if days:
        return f"{days}d {hours}h" if hours else f"{days}d"
    return f"{hours}h" if hours else "under 1h"


def is_automated(event: dict) -> bool:
    return (
        event["user_type"] == "Bot"
        or (event["user"] or "").lower().endswith("[bot]")
        or (event["body"] or "").lstrip().startswith(AGENT_MARKER)
    )


def human_login(event: dict, author: str) -> str | None:
    if is_automated(event):
        return None
    login = event["user"]
    if event.get("event") == "committed" and not login:
        # An unlinked commit still updates the author's branch.
        return author.casefold()
    return login.casefold() if login and event["user_type"] == "User" else None


def review_events(number: int) -> Iterable[dict]:
    timeline = records(
        f"issues/{number}/timeline",
        'select(.event == "review_requested" or .event == "commented" or .event == "reviewed") | '
        "(.user // .actor) as $actor | "
        "{event, review_id: .id, state, user: $actor.login, user_type: $actor.type, body,"
        " requested: .requested_reviewer.login,"
        ' timestamp: (if .event == "reviewed" then .submitted_at else .created_at end)}',
    )
    comments = records(
        f"pulls/{number}/comments",
        "{review_id: .pull_request_review_id, user: .user.login, user_type: .user.type, body, timestamp: .created_at}",
    )
    automated_reviews = {comment.get("review_id") for comment in comments if is_automated(comment)} - {
        comment.get("review_id") for comment in comments if not is_automated(comment)
    }
    automated_reviews.discard(None)
    for event in timeline:
        # Agents can submit a comment-only review with a blank body and marked inline notes.
        if (
            event.get("review_id") in automated_reviews
            and event["event"] == "reviewed"
            and event.get("state") == "commented"
            and not (event["body"] or "").strip()
        ):
            continue
        yield event
    yield from comments
    yield from records(
        f"pulls/{number}/commits",
        '{event: "committed", user: (.author.login // .committer.login),'
        ' user_type: (if .committer.type == "Bot" then "Bot" else (.author.type // .committer.type) end),'
        " body: null, timestamp: .commit.committer.date}",
    )


def overdue_reviews(
    events: Iterable[dict],
    author: str,
    opened_at: datetime,
    reviewers: list[str],
    cutoff: datetime,
    active_since: datetime,
) -> dict[str, ReviewWait]:
    """Return overdue requests with recent human activity for that reviewer to see."""
    requests: dict[str, datetime] = {}
    human_requests: dict[str, datetime] = {}
    reviews: dict[str, datetime] = {}
    activity = {author.casefold(): opened_at}
    for event in events:
        if not event["timestamp"]:
            continue
        when = datetime.fromisoformat(event["timestamp"])
        kind = event.get("event")
        actor = human_login(event, author)
        if kind == "review_requested":
            login = event["requested"]
            if login:
                handle = login.casefold()
                requests[handle] = max(requests.get(handle, when), when)
                if actor and actor != handle:
                    human_requests[handle] = max(human_requests.get(handle, when), when)
            continue
        if actor is None:
            continue
        activity[actor] = max(activity.get(actor, when), when)
        if kind == "reviewed":
            reviews[actor] = max(reviews.get(actor, when), when)

    waits = {}
    for reviewer in reviewers:
        handle = reviewer.casefold()
        requested = requests.get(handle)
        since = max((when for when in (requested, activity.get(handle)) if when is not None), default=None)
        if since is not None and since >= cutoff:
            continue
        other_activity = max((when for who, when in activity.items() if who != handle), default=opened_at)
        latest_activity = max(other_activity, human_requests.get(handle, opened_at))
        reviewed = reviews.get(handle)
        if latest_activity >= active_since and (reviewed is None or latest_activity > reviewed):
            waits[reviewer] = ReviewWait(since if requested is not None else None, latest_activity)
    return waits


def reminder_lines(now: datetime) -> Iterable[str]:
    cutoff = previous_weekday(now)
    stale = now - timedelta(days=7)
    pulls = records(
        "pulls?state=open&sort=updated&direction=desc",
        "{number, title, draft, updated_at, created_at, author: .user.login, author_type: .user.type,"
        ' reviewers: [.requested_reviewers[] | select(.type == "User") | .login]}',
    )
    lines = []
    for pull in pulls:
        updated = datetime.fromisoformat(pull["updated_at"])
        if updated < stale:
            break
        opened_at = datetime.fromisoformat(pull["created_at"])
        if pull["draft"] or not pull["reviewers"] or opened_at >= cutoff:
            continue
        if pull["author_type"] != "User" or not has_write_access(pull["author"]):
            continue
        waits = overdue_reviews(
            review_events(pull["number"]), pull["author"], opened_at, pull["reviewers"], cutoff, stale
        )
        if not waits:
            continue
        reviewers = []
        for login in sorted(waits, key=str.casefold):
            since = waits[login].since
            age = elapsed(since, now) if since is not None else "request time unavailable"
            reviewers.append(f"{login} ({age})")
        number = pull["number"]
        title = escape(shorten(pull["title"], width=110, placeholder="…"), quote=False)
        activity_at = max(wait.activity_at for wait in waits.values())
        lines.append(
            (
                activity_at,
                f"• <https://github.com/{REPO}/pull/{number}|#{number}> {title}"
                f" · Human activity {elapsed(activity_at, now)} ago · Waiting on {', '.join(reviewers)}",
            )
        )
    for _, line in sorted(lines, key=lambda entry: entry[0], reverse=True):
        yield line


def messages(lines: Iterable[str]) -> list[str]:
    parts = []
    header = f"*Marin PRs waiting for review* · <{REVIEW_APPLET}|Review applet>"
    message = header
    for line in lines:
        if len(f"{message}\n{line}".encode()) > SLACK_LIMIT:
            parts.append(message)
            message = header
        message += f"\n{line}"
    if message != header:
        parts.append(message)
    return parts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", required=True, type=datetime.fromisoformat, help="Loom scheduled_at with UTC offset")
    now = parser.parse_args().as_of
    if now.tzinfo is None:
        parser.error("--as-of requires a UTC offset")
    print(json.dumps(messages(reminder_lines(now.astimezone(UTC)))))
