# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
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
