# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timedelta
from itertools import pairwise
from zoneinfo import ZoneInfo

from infra.marina.apps.agent_jobs import slack_digest as digest

SIZES = ["small", "medium", "large", "huge"]
MONDAY = datetime.fromisoformat("2026-12-07T18:00:00+00:00")


def job(job_id: int, size: str = "medium", **fields) -> digest.Job:
    return digest.Job(job_id, fields.get("title", f"Job {job_id}"), size, fields.get("issue_url"), False)


def board(jobs: list[digest.Job]) -> digest.Board:
    return digest.Board(jobs, in_progress=3, completed=4, sizes=SIZES)


def test_digest_links_each_job_and_ends_with_see_more_jobs():
    jobs = [
        job(1, "huge", title="Audit <traces> & labels", issue_url="https://github.com/marin-community/marin/issues/42"),
        digest.Job(2, "Review licensed data", "small", None, True),
    ]
    [message] = digest.messages(board(jobs), occurrence=0)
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
    assert digest.messages(board([]), occurrence=0) == []


def test_every_job_is_shown_in_turn_beside_the_reserved_small_job():
    # Ten jobs with one small job: the case where a fixed window of five would never reach job 10.
    jobs = [job(1, "small"), *(job(job_id) for job_id in range(2, 11))]
    shown = [{chosen.id for chosen in digest.digest_jobs(board(jobs), occurrence)} for occurrence in range(40, 46)]

    assert all(len(ids) == digest.DIGEST_JOBS and 1 in ids for ids in shown)
    assert all(earlier != later for earlier, later in pairwise(shown))
    assert set().union(*shown) == set(range(1, 11))


def test_a_board_without_a_small_job_rotates_through_all_jobs():
    jobs = [job(job_id) for job_id in range(1, 11)]
    shown = [{chosen.id for chosen in digest.digest_jobs(board(jobs), occurrence)} for occurrence in (7, 8)]

    assert shown[0] | shown[1] == set(range(1, 11))


def test_each_scheduled_run_gets_the_next_occurrence():
    pacific = ZoneInfo("America/Los_Angeles")
    weekdays_at_ten = [MONDAY.astimezone(pacific) + timedelta(days=day) for day in range(14) if day % 7 < 5]

    twice_weekly = digest.Schedule([0, 3], pacific)
    runs = [run for run in weekdays_at_ten if run.weekday() in twice_weekly.weekdays]
    indexes = [digest.occurrence_index(run, twice_weekly) for run in runs]
    assert [later - earlier for earlier, later in pairwise(indexes)] == [1, 1, 1]

    every_weekday = digest.Schedule([0, 1, 2, 3, 4], pacific)
    indexes = [digest.occurrence_index(run, every_weekday) for run in weekdays_at_ten]
    assert [later - earlier for earlier, later in pairwise(indexes)] == [1] * 9


def test_cron_weekdays_count_from_monday():
    assert digest.cron_weekdays("0 10 * * 1,4") == [0, 3]
    assert digest.cron_weekdays("0 9 * * 1-5") == [0, 1, 2, 3, 4]
    assert digest.cron_weekdays("0 9 * * 0,6") == [5, 6]
    assert digest.cron_weekdays("0 9 * * *") == list(range(7))


def test_the_watch_schedule_is_one_the_rotation_can_follow():
    assert digest.read_schedule().weekdays
