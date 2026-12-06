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

from marina.client import marina_request, marina_token_provider

APPLETS_ORIGIN = "https://applets.marina.oa.dev"
APPLET_ID = tomllib.loads(Path(__file__).with_name("applet.toml").read_text())["applet_id"]
BOARD_PATH = f"/a/{APPLET_ID}/"
BOARD = APPLETS_ORIGIN + BOARD_PATH
# Smallest first: a job's size is shown as its position here, in coins.
SIZES = ("small", "medium", "large", "huge")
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


def read_board() -> Board:
    """Read every open job and the board's counts."""
    provider = marina_token_provider()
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
            return Board(sorted(jobs), counts["claimed"], counts["done"])
    raise RuntimeError(f"Request for Tokens still had open jobs after {MAX_PAGES} pages")


def occurrence_index(as_of: datetime) -> int:
    """Index half-weeks starting on Monday and Thursday, the days the watch runs.

    Two runs inside one half-week get the same index, so a different schedule needs a different index.
    """
    day = as_of.date()
    return (day.toordinal() - day.weekday()) // 7 * 2 + (day.weekday() >= 3)


def digest_jobs(open_jobs: list[Job], as_of: datetime) -> list[Job]:
    """Choose the jobs to show, smallest first.

    Each occurrence starts its window further along the oldest-first list, so
    a board with more jobs than fit shows different ones over time. A small
    job, when one is open, takes the last place of a window that has none.
    """
    if len(open_jobs) <= DIGEST_JOBS:
        chosen = list(open_jobs)
    else:
        start = occurrence_index(as_of) * DIGEST_JOBS % len(open_jobs)
        chosen = [open_jobs[(start + offset) % len(open_jobs)] for offset in range(DIGEST_JOBS)]
        small = [job for job in open_jobs if job.size == SIZES[0]]
        if small and not any(job.size == SIZES[0] for job in chosen):
            chosen[-1] = small[0]
    return sorted(chosen, key=lambda job: (SIZES.index(job.size), job.id))


def job_line(job: Job) -> str:
    title = escape(shorten(job.title, width=110, placeholder="…"), quote=False)
    parts = [f"{':coin:' * (SIZES.index(job.size) + 1)} <{BOARD}#job-{job.id}|{title}>", job.size]
    if job.issue_url:
        repository, _, number = job.issue_url.split("/")[-3:]
        parts.append(f"<{job.issue_url}|{repository}#{number}>")
    if job.limited:
        parts.append("model limits")
    return "• " + " · ".join(parts)


def messages(board: Board, as_of: datetime) -> list[str]:
    """Return the Slack messages to post: one digest, or none when no job is open."""
    if not board.open_jobs:
        return []
    count = len(board.open_jobs)
    lines = [
        f"*Request for Tokens: {count} open {'job' if count == 1 else 'jobs'}.* Have spare quota? Pick one up.",
        *(job_line(job) for job in digest_jobs(board.open_jobs, as_of)),
        f"<{BOARD}|See more jobs> · {board.in_progress} in progress, {board.completed} completed",
    ]
    return ["\n".join(lines)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", required=True, type=datetime.fromisoformat, help="Loom scheduled_at with UTC offset")
    print(json.dumps(messages(read_board(), parser.parse_args().as_of)))
