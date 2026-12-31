# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the Slack digest for outstanding Marin review requests."""

import argparse
import json
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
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
BOT = "Bot"
REVIEW_REQUESTED = "review_requested"
REVIEWED = "reviewed"


@dataclass(frozen=True)
class ReviewEvent:
    timestamp: str | None
    user: str | None
    user_type: str | None
    body: str | None
    event: str | None = None
    requested: str | None = None
    review_id: int | None = None
    state: str | None = None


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


def is_automated(event: ReviewEvent) -> bool:
    return (
        event.user_type == BOT
        or (event.user or "").lower().endswith("[bot]")
        or (event.body or "").lstrip().startswith(AGENT_MARKER)
    )


def human_login(event: ReviewEvent, author: str) -> str | None:
    if is_automated(event):
        return None
    login = event.user
    if event.event == "committed" and not login:
        # An unlinked commit still updates the author's branch.
        return author.casefold()
    return login.casefold() if login and event.user_type == "User" else None


def review_events(number: int) -> Iterable[ReviewEvent]:
    timeline = records(
        f"issues/{number}/timeline",
        f'select(.event == "{REVIEW_REQUESTED}" or .event == "commented" or .event == "{REVIEWED}") | '
        "(.user // .actor) as $actor | "
        "{event, review_id: .id, state, user: $actor.login, user_type: $actor.type, body,"
        " requested: .requested_reviewer.login,"
        f' timestamp: (if .event == "{REVIEWED}" then .submitted_at else .created_at end)}}',
    )
    comments = [
        ReviewEvent(**comment)
        for comment in records(
            f"pulls/{number}/comments",
            "{review_id: .pull_request_review_id, user: .user.login, user_type: .user.type,"
            " body, timestamp: .created_at}",
        )
    ]
    automated_reviews = {comment.review_id for comment in comments if is_automated(comment)} - {
        comment.review_id for comment in comments if not is_automated(comment)
    }
    automated_reviews.discard(None)
    for item in timeline:
        event = ReviewEvent(**item)
        # Agents can submit a comment-only review with a blank body and marked inline notes.
        if (
            event.review_id in automated_reviews
            and event.event == REVIEWED
            and event.state == "commented"
            and not (event.body or "").strip()
        ):
            continue
        yield event
    yield from comments
    commits = records(
        f"pulls/{number}/commits",
        '{event: "committed", user: (.author.login // .committer.login),'
        f' user_type: (if .committer.type == "{BOT}" then .committer.type else (.author.type // .committer.type) end),'
        " body: null, timestamp: .commit.committer.date}",
    )
    yield from (ReviewEvent(**commit) for commit in commits)


def overdue_reviews(
    events: Iterable[ReviewEvent],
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
        if not event.timestamp:
            continue
        when = datetime.fromisoformat(event.timestamp)
        actor = human_login(event, author)
        if event.event == REVIEW_REQUESTED:
            login = event.requested
            if login:
                handle = login.casefold()
                requests[handle] = max(requests.get(handle, when), when)
                if actor and actor != handle:
                    human_requests[handle] = max(human_requests.get(handle, when), when)
            continue
        if actor is None:
            continue
        activity[actor] = max(activity.get(actor, when), when)
        if event.event == REVIEWED:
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


def format_reminder(number: int, title: str, waits: dict[str, ReviewWait], now: datetime) -> tuple[datetime, str]:
    reviewers = []
    for login in sorted(waits, key=str.casefold):
        since = waits[login].since
        age = elapsed(since, now) if since is not None else "request time unavailable"
        reviewers.append(f"{login} ({age})")
    title = escape(shorten(title, width=110, placeholder="…"), quote=False)
    activity_at = max(wait.activity_at for wait in waits.values())
    return (
        activity_at,
        f"• <https://github.com/{REPO}/pull/{number}|#{number}> {title}"
        f" · Human activity {elapsed(activity_at, now)} ago · Waiting on {', '.join(reviewers)}",
    )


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
        if waits:
            lines.append(format_reminder(pull["number"], pull["title"], waits, now))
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
