# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import random
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from click.testing import CliRunner

from scripts.ci import wait_for

PR_URL = "https://github.com/marin-community/marin/pull/123"


def test_ci_source_unsupported_gh_json_flag_exits_with_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gh = tmp_path / "gh"
    gh.write_text("#!/bin/sh\nprintf '%s\\n' 'unknown flag: --json' >&2\nexit 1\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")

    result = CliRunner().invoke(
        wait_for.main,
        [
            "--repo",
            "marin-community/marin",
            "--timeout",
            "1s",
            "--initial-interval",
            "0.001s",
            "--max-interval",
            "0.001s",
            "--jitter",
            "0",
            "github.ci 123",
        ],
    )

    assert result.exit_code == 1
    assert "unknown flag: --json" in result.output


def test_ci_source_waits_for_checks_after_gh_reports_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gh = tmp_path / "gh"
    gh.write_text(
        r"""#!/bin/sh
counter="$(dirname "$0")/counter"
count=0
if [ -e "$counter" ]; then
  count=$(cat "$counter")
fi
count=$((count + 1))
printf '%s\n' "$count" > "$counter"
if [ "$count" -le 5 ]; then
  printf '%s\n' "no checks reported on the 'topic' branch" >&2
  exit 1
fi
printf '%s\n' '[{"name":"unit","bucket":"pass","state":"SUCCESS"}]'
"""
    )
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")

    result = CliRunner().invoke(
        wait_for.main,
        [
            "--repo",
            "marin-community/marin",
            "--timeout",
            "5s",
            "--initial-interval",
            "0.001s",
            "--max-interval",
            "0.001s",
            "--jitter",
            "0",
            "github.ci 123",
        ],
    )

    assert result.exit_code == 0
    assert json.loads(result.output)["result"]["conclusion"] == "success"


def _pr_snapshot(
    *,
    state: str = "OPEN",
    mergeable: str = "MERGEABLE",
    review_decision: str | None = "REVIEW_REQUIRED",
    is_draft: bool = False,
) -> wait_for.PrSnapshot:
    return wait_for.PrSnapshot(
        state=state,
        mergeable=mergeable,
        review_decision=review_decision,
        is_draft=is_draft,
        url=PR_URL,
    )


def _pr_source(monkeypatch: pytest.MonkeyPatch, snapshots: Iterator[wait_for.PrSnapshot]) -> wait_for.PrSource:
    monkeypatch.setattr(wait_for, "gh_pr_snapshot", lambda _pr, _repo: next(snapshots))
    return wait_for.PrSource(wait_for.parse_spec("github.pr 123"), "marin-community/marin")


@pytest.mark.parametrize(
    ("before", "after", "reasons"),
    [
        (_pr_snapshot(), _pr_snapshot(state="MERGED"), ["merged"]),
        (_pr_snapshot(), _pr_snapshot(state="CLOSED"), ["closed"]),
        (_pr_snapshot(mergeable="UNKNOWN"), _pr_snapshot(mergeable="CONFLICTING"), ["conflicted"]),
        (_pr_snapshot(is_draft=True), _pr_snapshot(is_draft=False), ["ready_for_review"]),
        (
            _pr_snapshot(review_decision="REVIEW_REQUIRED"),
            _pr_snapshot(review_decision="APPROVED"),
            ["review_decision"],
        ),
        (
            _pr_snapshot(review_decision="APPROVED"),
            _pr_snapshot(review_decision="CHANGES_REQUESTED"),
            ["review_decision"],
        ),
        (
            _pr_snapshot(mergeable="UNKNOWN", review_decision="REVIEW_REQUIRED", is_draft=True),
            _pr_snapshot(mergeable="CONFLICTING", review_decision="APPROVED", is_draft=False),
            ["conflicted", "ready_for_review", "review_decision"],
        ),
    ],
    ids=["merged", "closed", "conflicted", "ready-for-review", "approved", "changes-requested", "simultaneous"],
)
def test_pr_source_actionable_transition_returns_before_and_after(
    monkeypatch: pytest.MonkeyPatch,
    before: wait_for.PrSnapshot,
    after: wait_for.PrSnapshot,
    reasons: list[str],
) -> None:
    source = _pr_source(monkeypatch, iter((before, after)))

    assert source.check() is None
    assert source.check() == {
        "reasons": reasons,
        "before": before.payload(),
        "after": after.payload(),
    }


def test_pr_source_non_actionable_mergeability_change_does_not_fire(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _pr_source(
        monkeypatch,
        iter(
            (
                _pr_snapshot(mergeable="UNKNOWN"),
                _pr_snapshot(mergeable="MERGEABLE"),
            )
        ),
    )

    assert source.check() is None
    assert source.check() is None


@pytest.mark.parametrize(
    ("snapshot", "reason"),
    [(_pr_snapshot(state="MERGED"), "merged"), (_pr_snapshot(mergeable="CONFLICTING"), "conflicted")],
)
def test_pr_source_actionable_initial_state_fires(
    monkeypatch: pytest.MonkeyPatch, snapshot: wait_for.PrSnapshot, reason: str
) -> None:
    source = _pr_source(monkeypatch, iter((snapshot,)))

    assert source.check() == {
        "reasons": [reason],
        "before": None,
        "after": snapshot.payload(),
    }


def test_significant_comment_filter_ignores_exact_loom_placeholder_and_fires_after_edit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    placeholder = wait_for.GhRecord(
        id=1,
        author=wait_for.LOOM_BOT,
        body="Working on this in loom: https://loom.oa.dev/s/qhb71pit",
        url="https://github.com/marin-community/marin/pull/123#issuecomment-1",
        state=None,
        kind="issue_comment",
    )
    finding = wait_for.GhRecord(
        id=placeholder.id,
        author=placeholder.author,
        body="The timeout path exits before writing the final event payload.",
        url=placeholder.url,
        state=None,
        kind=placeholder.kind,
    )
    responses = iter(([], [], [placeholder], [], [finding], []))
    monkeypatch.setattr(wait_for, "gh_api_list", lambda _repo, _path, *, kind: next(responses))
    source = wait_for.CommentSource(
        wait_for.parse_spec("github.pr_comment 123"),
        "marin-community/marin",
        ignore_authors=set(),
        comment_filter=wait_for.CommentFilter.SIGNIFICANT,
    )

    assert source.check() is None
    assert source.check() is None
    assert source.check() == {
        "comments": [
            {
                "author": wait_for.LOOM_BOT,
                "body": finding.body,
                "url": finding.url,
                "kind": "issue_comment",
                "significance": "concern",
            }
        ]
    }


def test_loom_placeholder_text_from_human_remains_significant() -> None:
    body = "Working on this in loom: https://loom.oa.dev/s/qhb71pit"

    assert wait_for.classify_significance(body, "human-reviewer") is wait_for.Significance.CONCERN


@pytest.mark.parametrize("author", [wait_for.LOOM_BOT, wait_for.WEAVER_USER])
def test_known_review_bot_clean_review_is_not_significant(author: str) -> None:
    body = """## Code review

No issues found. Checked for bugs and AGENTS.md compliance.

<!-- marin-correctness-review -->"""

    assert wait_for.classify_significance(body, author) is wait_for.Significance.CLEAN


@pytest.mark.parametrize(
    ("security", "result", "expected"),
    [
        ("clear", "clean", wait_for.Significance.CLEAN),
        ("clear", "incomplete", wait_for.Significance.CONCERN),
        ("clear", "findings", wait_for.Significance.CONCERN),
        ("incomplete", "incomplete", wait_for.Significance.CONCERN),
        ("blocked", "findings", wait_for.Significance.CONCERN),
    ],
)
def test_loom_overview_does_not_clear_unfinished_or_actionable_reviews(
    security: str, result: str, expected: wait_for.Significance
) -> None:
    body = f"""🤖 Holistic review

No correctness issues found.
SECURITY: {security.upper()}

<!-- marin-review-result:{result} -->
<!-- marin-security-verdict:{security} -->
<!-- marin-holistic-review:{'a' * 40} -->"""

    assert wait_for.classify_significance(body, wait_for.LOOM_BOT) is expected


def test_unmarked_incomplete_review_wakes_monitor() -> None:
    body = "No findings. SECURITY: INCOMPLETE. Unable to verify role bindings."

    assert wait_for.classify_significance(body, wait_for.LOOM_BOT) is wait_for.Significance.CONCERN


def test_authenticated_author_uses_loom_bot_for_installation_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        wait_for.subprocess,
        "run",
        lambda *_args, **_kwargs: wait_for.subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout="",
            stderr="gh: Resource not accessible by integration (HTTP 403)\n",
        ),
    )

    assert wait_for.authenticated_author(in_loom_session=True) == wait_for.LOOM_BOT


class _FakeClock:
    """A monotonic clock that only advances when a wait blocks."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


class _AdvancingEvent:
    """Stands in for ``threading.Event``: blocking moves the fake clock instead of sleeping."""

    def __init__(self, clock: _FakeClock) -> None:
        self._clock = clock

    def wait(self, timeout: float | None = None) -> bool:
        self._clock.now += timeout or 0.0
        return False

    def clear(self) -> None:
        pass

    def set(self) -> None:
        pass


def _install_fake_clock(monkeypatch: pytest.MonkeyPatch, clock: _FakeClock) -> None:
    monkeypatch.setattr(wait_for, "Event", lambda: _AdvancingEvent(clock))
    monkeypatch.setattr(wait_for.time, "monotonic", clock.monotonic)


class _RecordingSource(wait_for.Source):
    """Records when the selector polls it; fires on the given check."""

    def __init__(self, clock: _FakeClock, *, fire_on: int | None = None) -> None:
        super().__init__(wait_for.parse_spec("poll true"))
        self._clock = clock
        self._fire_on = fire_on
        self.checks: list[float] = []

    def check(self) -> dict | None:
        self.checks.append(self._clock.now)
        if self._fire_on is not None and len(self.checks) >= self._fire_on:
            return {"polled_at": self.checks[-1]}
        return None


class _RateLimitedSource(wait_for.Source):
    """Rejected under a rate limit for a while, then reports a result."""

    def __init__(self, *, rejections: int) -> None:
        super().__init__(wait_for.parse_spec("poll true"))
        self._rejections = rejections
        self.calls = 0

    def check(self) -> dict | None:
        self.calls += 1
        if self.calls <= self._rejections:
            raise wait_for.GhRateLimited("secondary rate limit", retry_after=0.05)
        return {"calls": self.calls}


def test_identity_probe_reads_the_graphql_viewer(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_gh(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="benfeuer\n", stderr="")

    monkeypatch.setattr(wait_for.subprocess, "run", fake_gh)

    assert wait_for.authenticated_user() == "benfeuer"
    assert "graphql" in calls[0]
    assert "user" not in calls[0]


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("gh: You have exceeded a secondary rate limit. (HTTP 403)\nretry-after: 42", 42.0),
        ("gh: API rate limit exceeded for user ID 1. (HTTP 403)\nx-ratelimit-reset: 1700000030", 30.0),
        ("gh: You have exceeded a secondary rate limit. Please try again in 25 seconds. (HTTP 403)", 25.0),
        (
            "gh: You have exceeded a secondary rate limit. Please wait a few minutes before you try again. (HTTP 403)",
            60.0,
        ),
    ],
    ids=["retry-after", "quota-reset", "message-hint", "default"],
)
def test_rate_limit_delay_follows_the_advertised_delay(message: str, expected: float) -> None:
    assert wait_for.rate_limit_delay(message, now=1_700_000_000.0) == expected


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("gh: You have exceeded a secondary rate limit. (HTTP 403)", True),
        ("gh: API rate limit exceeded for user ID 1. (HTTP 403)", True),
        ("gh: HTTP 429: Too Many Requests (https://api.github.com/user)", True),
        ("gh: Resource not accessible by integration (HTTP 403)", False),
        ("gh: Not Found (HTTP 404)", False),
    ],
    ids=["secondary", "primary", "throttled", "installation", "not-found"],
)
def test_rate_limit_rejection_detection(message: str, expected: bool) -> None:
    assert wait_for.is_rate_limit_rejection(message) is expected


def test_rate_limited_arm_outlives_the_source_error_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock()
    _install_fake_clock(monkeypatch, clock)
    rejections = wait_for.MAX_SOURCE_ERRORS + 1
    source = _RateLimitedSource(rejections=rejections)

    result = wait_for.select_loop(
        [source],
        deadline=None,
        backoff=wait_for.BackoffConfig(initial=1.0, maximum=1.0, factor=2.0, jitter=0.0),
    )

    assert result["event"] == "poll"
    assert result["result"] == {"calls": rejections + 1}
    # Each rejection waits the advertised delay (clamped to at least a second)
    # rather than counting against the source-error budget.
    assert clock.now >= rejections


def test_arms_first_poll_at_spread_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock()
    _install_fake_clock(monkeypatch, clock)
    monkeypatch.setattr(wait_for, "random", random.Random(0))
    interval = 10.0
    sources = [_RecordingSource(clock, fire_on=2) for _ in range(3)]

    wait_for.select_loop(
        sources,
        deadline=None,
        backoff=wait_for.BackoffConfig(initial=interval, maximum=interval, factor=1.0, jitter=0.0),
    )

    first_polls = [source.checks[0] for source in sources]
    assert all(0.0 <= poll < interval for poll in first_polls)
    assert len(set(first_polls)) == len(sources)


def test_startup_probe_waits_out_a_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    logged = {"attempts": 0}

    def probe() -> str:
        logged["attempts"] += 1
        if logged["attempts"] == 1:
            raise wait_for.GhRateLimited("secondary rate limit", retry_after=30.0)
        return "benfeuer"

    slept: list[float] = []
    monkeypatch.setattr(wait_for.time, "sleep", slept.append)

    login = wait_for.retry_rate_limited(
        probe,
        backoff=wait_for.BackoffConfig(initial=1.0, maximum=300.0, factor=2.0, jitter=0.0),
        deadline=None,
    )

    assert login == "benfeuer"
    assert len(slept) == 1
    assert 30.0 <= slept[0] <= 36.0


def test_pr_view_rate_limit_does_not_end_the_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A proxy in front of `gh` reports the rejected read with its Retry-After header.
    gh = tmp_path / "gh"
    gh.write_text(
        r"""#!/bin/sh
counter="$(dirname "$0")/counter"
count=0
if [ -e "$counter" ]; then
  count=$(cat "$counter")
fi
count=$((count + 1))
printf '%s\n' "$count" > "$counter"
if [ "$count" -le 1 ]; then
  printf '%s\n' 'gh: You have exceeded a secondary rate limit. (HTTP 403)' >&2
  printf '%s\n' 'retry-after: 1' >&2
  exit 1
fi
printf '%s\n' '{"state":"MERGED","mergeable":"MERGEABLE","reviewDecision":null,"isDraft":false,"url":"https://github.com/marin-community/marin/pull/123"}'
"""
    )
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")

    result = CliRunner().invoke(
        wait_for.main,
        [
            "--repo",
            "marin-community/marin",
            "--timeout",
            "10s",
            "--initial-interval",
            "0.001s",
            "--max-interval",
            "0.001s",
            "--jitter",
            "0",
            "github.pr 123",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "rate limited" in result.output
    assert json.loads(result.output.strip().splitlines()[-1])["result"]["reasons"] == ["merged"]
