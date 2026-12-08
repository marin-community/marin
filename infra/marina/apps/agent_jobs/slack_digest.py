# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the Slack digest of open Request for Tokens jobs."""

import argparse
import json
import tomllib
from datetime import datetime
from html import escape
from pathlib import Path
from textwrap import shorten
from typing import NamedTuple
from zoneinfo import ZoneInfo

import yaml
from marina.client import marina_request, marina_token_provider

APPLETS_ORIGIN = "https://applets.marina.oa.dev"
APPLET_ID = tomllib.loads(Path(__file__).with_name("applet.toml").read_text())["applet_id"]
BOARD_PATH = f"/a/{APPLET_ID}/"
BOARD = APPLETS_ORIGIN + BOARD_PATH
WATCH = "request-for-tokens"
LOOM_STACK = Path(__file__).parents[3] / "loom" / "Pulumi.marin-loom.yaml"
DIGEST_JOBS = 5
MAX_PAGES = 20


class Job(NamedTuple):
    id: int
    title: str
    size: str
    issue_url: str | None
    limited: bool  # some providers or models must not run the job


class Board(NamedTuple):
    open_jobs: list[Job]  # oldest first
    in_progress: int
    completed: int
    sizes: list[str]  # smallest first: a job's size is shown as its position here, in coins


class Schedule(NamedTuple):
    """The days the watch runs, read from its cron line so the rotation follows a schedule change."""

    weekdays: list[int]  # Monday is 0
    timezone: ZoneInfo


def cron_weekdays(cron: str) -> list[int]:
    """Return the weekdays of a weekly cron line such as "0 10 * * 1,4" or "0 9 * * 1-5", Monday as 0."""
    _, _, day_of_month, month, day_of_week = cron.split()
    if (day_of_month, month) != ("*", "*"):
        raise ValueError(f"The digest rotation needs a weekly cron schedule, not {cron!r}")
    days: set[int] = set()
    for part in day_of_week.replace("*", "0-6").split(","):
        first, _, last = part.partition("-")
        days.update(range(int(first), int(last or first) + 1))
    # Cron counts Sunday as 0 or 7 and Monday as 1.
    return sorted({(day - 1) % 7 for day in days})


def read_schedule() -> Schedule:
    watch = yaml.safe_load(LOOM_STACK.read_text())["config"]["marin-loom:watches"][WATCH]
    return Schedule(cron_weekdays(watch["cron"]), ZoneInfo(watch["timezone"]))


def read_board() -> Board:
    """Read every open job, the board's counts and the size scale."""
    provider = marina_token_provider()
    form = marina_request(APPLETS_ORIGIN, "GET", BOARD_PATH + "api/job-form", token_provider=provider)
    assert isinstance(form, dict)
    sizes = [option["size"] for option in form["sizes"]]
    jobs: list[Job] = []
    before = None
    for _ in range(MAX_PAGES):
        params = {"status": "open"} | ({"before": before} if before is not None else {})
        page = marina_request(APPLETS_ORIGIN, "GET", BOARD_PATH + "api/jobs", params=params, token_provider=provider)
        assert isinstance(page, dict)
        jobs += [
            Job(
                job["id"],
                job["title"],
                job["size"],
                job["issue_url"],
                bool(job["excluded_providers"] or job["excluded_models"]),
            )
            for job in page["jobs"]
        ]
        before = page["next_cursor"]
        if before is None:
            counts = page["counts"]
            return Board(sorted(jobs), counts["claimed"], counts["done"], sizes)
    raise RuntimeError(f"Request for Tokens still had open jobs after {MAX_PAGES} pages")


def occurrence_index(as_of: datetime, schedule: Schedule) -> int:
    """Count the scheduled runs up to and including the one at `as_of`, from a fixed origin."""
    day = as_of.astimezone(schedule.timezone).date()
    weeks = (day.toordinal() - day.weekday()) // 7
    return weeks * len(schedule.weekdays) + sum(weekday <= day.weekday() for weekday in schedule.weekdays)


def digest_jobs(board: Board, occurrence: int) -> list[Job]:
    """Choose the jobs to show, smallest first.

    A board with more jobs than fit keeps one place for its oldest small job.
    The other places are a window on the rest of the oldest-first list. Each
    occurrence moves the window by its own length, so every open job is shown
    in turn.
    """
    smallest = board.sizes[0]
    jobs = board.open_jobs
    chosen: list[Job] = []
    if len(jobs) > DIGEST_JOBS:
        chosen = [job for job in jobs if job.size == smallest][:1]
        jobs = [job for job in jobs if job not in chosen]
    places = min(DIGEST_JOBS - len(chosen), len(jobs))
    start = occurrence * places
    chosen += [jobs[(start + offset) % len(jobs)] for offset in range(places)]
    return sorted(chosen, key=lambda job: (board.sizes.index(job.size), job.id))


def job_line(job: Job, sizes: list[str]) -> str:
    title = escape(shorten(job.title, width=110, placeholder="…"), quote=False)
    parts = [f"{':coin:' * (sizes.index(job.size) + 1)} <{BOARD}#job-{job.id}|{title}>", job.size]
    if job.issue_url:
        repository, _, number = job.issue_url.split("/")[-3:]
        parts.append(f"<{job.issue_url}|{repository}#{number}>")
    if job.limited:
        parts.append("model limits")
    return "• " + " · ".join(parts)


def messages(board: Board, occurrence: int) -> list[str]:
    """Return the Slack messages to post: one digest, or none when no job is open."""
    if not board.open_jobs:
        return []
    count = len(board.open_jobs)
    lines = [
        f"*Request for Tokens: {count} open {'job' if count == 1 else 'jobs'}.* Have spare quota? Pick one up.",
        *(job_line(job, board.sizes) for job in digest_jobs(board, occurrence)),
        f"<{BOARD}|See more jobs> · {board.in_progress} in progress, {board.completed} completed",
    ]
    return ["\n".join(lines)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", required=True, type=datetime.fromisoformat, help="Loom scheduled_at with UTC offset")
    occurrence = occurrence_index(parser.parse_args().as_of, read_schedule())
    print(json.dumps(messages(read_board(), occurrence)))
