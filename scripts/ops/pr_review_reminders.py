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
from zoneinfo import ZoneInfo

REPO = "marin-community/marin"
REVIEW_APPLET = "https://applets.marina.oa.dev/a/e7b980b8-4e26-4729-a2ca-0e21ed3b8544/"
PACIFIC = ZoneInfo("America/Los_Angeles")
SLACK_LIMIT = 4000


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


def overdue_since(number: int, author: str, reviewers: list[str], cutoff: datetime) -> dict[str, datetime | None]:
    """Return overdue review waits while the latest human activity leaves review pending."""
    latest: dict[str, datetime | None] = dict.fromkeys(reviewers)
    requested = set()
    review_authors = set(reviewers)
    activity: dict[str, datetime] = {}

    def record_wait(login: str, timestamp: datetime) -> None:
        if login in latest:
            previous = latest[login]
            if previous is None or timestamp > previous:
                latest[login] = timestamp

    def record_activity(event: dict) -> None:
        login = event["user"]
        timestamp = event["timestamp"]
        if not login or not timestamp or event["user_type"] != "User" or (event["body"] or "").lstrip().startswith("🤖"):
            return
        when = datetime.fromisoformat(timestamp)
        activity[login] = max(activity.get(login, when), when)
        record_wait(login, when)
        if event.get("event") == "reviewed":
            review_authors.add(login)

    timeline = records(
        f"issues/{number}/timeline",
        "{event, user: .user.login, user_type: .user.type, body, requested: .requested_reviewer.login,"
        ' timestamp: (if .event == "reviewed" then .submitted_at else (.updated_at // .created_at) end)}',
    )
    for event in timeline:
        if event["event"] == "review_requested" and event["requested"] and event["timestamp"]:
            requested.add(event["requested"])
            record_wait(event["requested"], datetime.fromisoformat(event["timestamp"]))
        elif event["event"] in {"commented", "reviewed"}:
            record_activity(event)
    if all(when and when >= cutoff for when in latest.values()):
        return {}
    for comment in records(
        f"pulls/{number}/comments", "{user: .user.login, user_type: .user.type, body, timestamp: .updated_at}"
    ):
        record_activity(comment)
    for commit in records(
        f"pulls/{number}/commits",
        "{user: .author.login, user_type: .author.type, body: null, timestamp: .commit.committer.date}",
    ):
        record_activity(commit)

    review_authors.discard(author)
    # A review request sets the wait clock. Only substantive activity changes whose turn it is.
    if activity and max(activity, key=lambda login: (activity[login], login in review_authors)) in review_authors:
        return {}

    return {
        login: when if login in requested else None for login, when in latest.items() if when is None or when < cutoff
    }


def reminder_lines(now: datetime) -> Iterable[str]:
    cutoff = previous_weekday(now)
    stale = now - timedelta(days=7)
    pulls = records(
        "pulls?state=open&sort=updated&direction=desc",
        "{number, title, draft, updated_at, created_at, author: .user.login, author_type: .user.type,"
        ' reviewers: [.requested_reviewers[] | select(.type == "User") | .login]}',
    )
    for pull in pulls:
        updated = datetime.fromisoformat(pull["updated_at"])
        if updated < stale:
            break
        if pull["draft"] or not pull["reviewers"] or datetime.fromisoformat(pull["created_at"]) >= cutoff:
            continue
        if pull["author_type"] != "User" or not has_write_access(pull["author"]):
            continue
        waits = overdue_since(pull["number"], pull["author"], pull["reviewers"], cutoff)
        if waits:
            reviewers = []
            for login in sorted(waits, key=str.casefold):
                since = waits[login]
                age = elapsed(since, now) if since is not None else "request time unavailable"
                reviewers.append(f"{login} ({age})")
            number = pull["number"]
            title = escape(shorten(pull["title"], width=110, placeholder="…"), quote=False)
            yield (
                f"• <https://github.com/{REPO}/pull/{number}|#{number}> {title}"
                f" · Updated {elapsed(updated, now)} ago · Waiting on {', '.join(reviewers)}"
            )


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
