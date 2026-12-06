# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timedelta
from itertools import pairwise

from infra.marina.apps.agent_jobs import slack_digest as digest

MONDAY = datetime.fromisoformat("2026-12-07T18:00:00+00:00")


def job(job_id: int, size: str = "medium", **fields) -> digest.Job:
    return digest.Job(job_id, fields.get("title", f"Job {job_id}"), size, fields.get("issue_url"), False)


def test_digest_links_each_job_and_ends_with_see_more_jobs():
    jobs = [
        job(1, "huge", title="Audit <traces> & labels", issue_url="https://github.com/marin-community/marin/issues/42"),
        digest.Job(2, "Review licensed data", "small", None, True),
    ]
    [message] = digest.messages(digest.Board(jobs, in_progress=3, completed=4), MONDAY)
    header, small, huge, footer = message.split("\n")

    assert "2 open jobs" in header
    # Smallest job first, one coin per size step.
    assert small == f"• :coin: <{digest.BOARD}#job-2|Review licensed data> · small · model limits"
    assert huge == (
        f"• :coin::coin::coin::coin: <{digest.BOARD}#job-1|Audit &lt;traces&gt; &amp; labels> · huge"
        " · <https://github.com/marin-community/marin/issues/42|marin#42>"
    )
    assert footer.startswith(f"<{digest.BOARD}|See more jobs>")
    assert "3 in progress" in footer and "4 completed" in footer


def test_empty_board_posts_nothing():
    assert digest.messages(digest.Board([], in_progress=2, completed=5), MONDAY) == []


def test_twice_weekly_runs_rotate_through_a_long_board_and_keep_a_small_job():
    jobs = [job(1, "small"), *(job(job_id) for job_id in range(2, 13))]
    runs = [MONDAY + timedelta(days=7 * week + day) for week in range(6) for day in (0, 3)]
    shown = [{chosen.id for chosen in digest.digest_jobs(jobs, run)} for run in runs]

    assert all(len(ids) == digest.DIGEST_JOBS and 1 in ids for ids in shown)
    assert all(earlier != later for earlier, later in pairwise(shown))
    assert set().union(*shown) == set(range(1, 13))
