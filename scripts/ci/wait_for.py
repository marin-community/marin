#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Block until the first of several events fires — a ``select`` over shell
predicates, GitHub PR state, and Iris jobs.

Each event is ``<kind> <arg>``. The general kind is an arbitrary shell predicate;
the built-in kinds cover common PR and Iris waits without shell parsing:

    poll <shell command>    fires when the command exits 0
    github.ci <PR>          fires the moment any check fails, else when all checks pass
    github.pr <PR>          fires on terminal, conflict, review-decision, or ready state
    github.pr_comment <PR>  fires on a new comment that raises a real code concern
    github.review <PR>      fires on a decisive review, or one whose body raises a concern
    iris.job <job-id>       fires when an Iris job reaches a terminal state (in-task only)

``github.pr`` snapshots the PR's state, mergeability, review decision, and draft
status. It fires when the PR merges or closes, becomes conflicted, its review
decision changes, or a draft becomes ready for review. The payload names every
reason that fired and includes the complete before/after snapshots. A PR first
observed as terminal or conflicted fires immediately, so arming the selector
after the state change does not lose an actionable condition.

``github.pr`` does not inspect comment or review bodies. Arm
``github.pr_comment`` and ``github.review`` alongside it to wake for actionable
feedback; none of the three PR event kinds replaces another.

``iris.job`` runs the Iris client's blocking ``Job.wait`` in a daemon worker. Its
state polling and controller retries use the Iris client policy; the selector
interval options apply to the sources the selector polls itself.

``github.pr_comment`` and ``github.review`` skip low-signal chatter by default so the
caller is not woken for nothing. A catalog of rules (``COMMENT_RULES``) names, per bot,
the mundane shapes that bot emits: the in-progress placeholder it posts the moment a PR
opens and edits in place once done, its "no issues found" verdict, and the
automated-review wrapper whose findings arrive as separate inline comments. Only the
automation a rule names is ever suppressed, so a comment from a human — or from a bot the
catalog does not cover — always fires. The catalog also suppresses Loom's exact
``Working on this in loom: <session URL>`` acknowledgement, only when the Loom bot
authored it. It also suppresses Loom access-control replies addressed to a bot. Comments
are keyed on content, so a placeholder a bot later edits into a real finding re-surfaces as
new activity. Pass
``--comment-filter all`` to fire on every new comment instead.

`poll` is the escape hatch for anything without a built-in: compose the predicate
with the shell (``| grep -q``, ``| jq -e``, ``test``). Specs come from argv (one
quoted token each) or stdin (one per line; ``#`` comments):

    uv run scripts/ci/wait_for.py --timeout 12h \\
      'poll loom session poll weaver/foo --quiet | grep -q done' \\
      'github.ci 1234' 'github.pr 1234' \\
      'github.pr_comment 1234' 'github.review 1234'

    uv run scripts/ci/wait_for.py --timeout 12h <<'HERE'
    poll loom session poll weaver/foo --quiet | grep -q done
    github.ci 1234
    github.pr 1234
    github.pr_comment 1234
    github.review 1234
    HERE

Prints one JSON object naming the arm that fired and its payload. Exit ``0`` an arm
fired, ``2`` --timeout elapsed, ``1`` error. Exit ``0`` means an arm fired, not that
CI passed — read ``result.conclusion``.

Many waits often run at once under one GitHub identity. The identity probe reads
the GraphQL viewer, which has its own quota, and a request rejected by a primary
or secondary rate limit is retried after the advertised delay instead of failing
the wait. Each arm also starts at a random point inside the first interval, so a
batch of waits does not poll in lockstep.
"""

import json
import os
import random
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from functools import partial
from threading import Event, Thread
from typing import NamedTuple

import click
from connectrpc.errors import ConnectError
from iris.client.client import IrisClient, Job
from iris.client.workload import JobStatus
from iris.cluster.client.job_info import get_job_info
from iris.cluster.types import JobName
from iris.rpc.errors import format_connect_error
from rigging.timing import ExponentialBackoff

# `gh` calls are quick metadata reads; bound them so a hung call cannot wedge the
# select loop. `poll` commands get their own, larger budget (--poll-timeout).
GH_TIMEOUT = 60.0
# Give a flaky source several backoff rounds before declaring the wait unworkable.
MAX_SOURCE_ERRORS = 5

# `gh pr checks --json` reports one bucket per check, already deduped to the latest
# run (the same view as the UI / `gh pr checks` exit code), so superseded reruns do
# not leak through. We fire the instant anything is failing/cancelled — without
# waiting on the slower checks — so the caller can react to the failure; with nothing
# failing we wait until nothing is pending and report success.
_CI_PENDING_BUCKET = "pending"
_CI_FAILING_BUCKETS = {"fail", "cancel"}
_GH_NO_CHECKS_PREFIX = "no checks reported on the '"

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*$")
_DURATION_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


class GhError(RuntimeError):
    """A `gh` invocation failed (non-zero exit or unparseable output)."""


class GhRateLimited(GhError):
    """GitHub rejected a `gh` request under a primary or secondary rate limit.

    The rejection comes from the shared identity rather than from the query, so
    it is transient: waiting ``retry_after`` and polling again is the recovery.
    """

    def __init__(self, message: str, *, retry_after: float):
        super().__init__(message)
        self.retry_after = retry_after


# Secondary limits arrive as 403 with an explanatory message and often a
# ``Retry-After`` header; a drained core quota reports 403 ``API rate limit
# exceeded`` and a 429 surfaces as ``Too Many Requests``. None of these mean the
# wait is broken, so every one of them is retried instead of counted as a
# source failure.
_RATE_LIMIT_STATUS_RE = re.compile(r"HTTP (?:403|429)\b")
_RATE_LIMIT_PHRASES = ("rate limit", "rate-limit", "secondary limit", "abuse detection", "too many requests")
_RETRY_AFTER_RE = re.compile(r"\bretry-after:\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_RATE_LIMIT_RESET_RE = re.compile(r"\bx-ratelimit-reset:\s*(\d+)", re.IGNORECASE)
_RETRY_HINT_RE = re.compile(
    r"\b(?:retry|try again|wait)\b[^.\n]{0,30}?\b(\d+(?:\.\d+)?)\s*(?:seconds?|secs?)\b", re.IGNORECASE
)
_RATE_LIMIT_DEFAULT_DELAY = 60.0
_RATE_LIMIT_MAX_DELAY = 900.0
_RATE_LIMIT_JITTER = 0.2


def is_rate_limit_rejection(message: str) -> bool:
    """Whether gh's error text reports a GitHub rate-limit rejection."""
    if "HTTP 429" in message:
        return True
    if not _RATE_LIMIT_STATUS_RE.search(message):
        return False
    lowered = message.lower()
    return any(phrase in lowered for phrase in _RATE_LIMIT_PHRASES)


def rate_limit_delay(message: str, *, now: float) -> float:
    """Seconds to wait before retrying a rejected request, as GitHub advertises it.

    Prefer the transport's ``Retry-After``, then the epoch at which the quota
    resets, then a delay stated in the message, and fall back to a conservative
    default — a secondary limit clears within a minute far more often than not.
    """
    if header := _RETRY_AFTER_RE.search(message):
        return _clamp_delay(float(header.group(1)))
    if reset := _RATE_LIMIT_RESET_RE.search(message):
        return _clamp_delay(max(1.0, float(reset.group(1)) - now))
    if hint := _RETRY_HINT_RE.search(message):
        return _clamp_delay(float(hint.group(1)))
    return _RATE_LIMIT_DEFAULT_DELAY


def _clamp_delay(delay: float) -> float:
    """Keep a rate-limit delay inside the window one wait is willing to sleep through."""
    return min(max(delay, 1.0), _RATE_LIMIT_MAX_DELAY)


def _spread(delay: float) -> float:
    """A delay plus a random offset in [0, delay*jitter), so lanes do not retry in lockstep."""
    return delay + random.uniform(0.0, delay * _RATE_LIMIT_JITTER)


def next_rate_limit_delay(previous: float, retry_after: float, *, factor: float) -> float:
    """The next wait after a rejection: the advertised delay, or the previous wait grown by ``factor``."""
    return _clamp_delay(max(retry_after, previous * factor))


def _gh_failure(args: list[str], *, returncode: int, stderr: str) -> GhError:
    """The error a failed `gh` call raises: rate limits are transient, the rest are not."""
    command = f"`gh {' '.join(args)}`"
    if is_rate_limit_rejection(stderr):
        return GhRateLimited(f"{command} rate limited: {stderr}", retry_after=rate_limit_delay(stderr, now=time.time()))
    return GhError(f"{command} failed (exit {returncode}): {stderr}")


class EventKind(StrEnum):
    GITHUB_CI = "github.ci"
    GITHUB_PR = "github.pr"
    GITHUB_PR_COMMENT = "github.pr_comment"
    GITHUB_REVIEW = "github.review"
    IRIS_JOB = "iris.job"
    POLL = "poll"


@dataclass(frozen=True)
class EventSpec:
    kind: EventKind
    arg: str
    raw: str


def parse_duration(text: str) -> float:
    """Parse a duration like ``90``, ``30m``, ``4h`` into seconds (bare number = seconds)."""
    match = _DURATION_RE.match(text)
    if not match:
        raise click.BadParameter(f"invalid duration {text!r}; use e.g. 90, 30m, 4h")
    return float(match.group(1)) * _DURATION_UNITS[match.group(2) or "s"]


def parse_spec(line: str) -> EventSpec:
    """Parse one ``<kind> <arg...>`` spec. The first token is the kind; the rest is the arg."""
    text = line.strip()
    kind_token, _, arg = text.partition(" ")
    arg = arg.strip()
    try:
        kind = EventKind(kind_token)
    except ValueError:
        valid = ", ".join(k.value for k in EventKind)
        raise click.BadParameter(f"unknown event kind {kind_token!r} in {line!r}; valid kinds: {valid}") from None
    if not arg:
        raise click.BadParameter(f"event {kind_token!r} requires an argument: {line!r}")
    return EventSpec(kind=kind, arg=arg, raw=text)


# --------------------------------------------------------------------------- IO


def _gh(args: list[str], *, timeout: float = GH_TIMEOUT) -> str:
    proc = subprocess.run(["gh", *args], capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise _gh_failure(args, returncode=proc.returncode, stderr=proc.stderr.strip())
    return proc.stdout


def gh_json(args: list[str], *, timeout: float = GH_TIMEOUT) -> object:
    out = _gh(args, timeout=timeout)
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        raise GhError(f"`gh {' '.join(args)}` returned unparseable JSON: {exc}") from exc


def gh_pr_checks(pr: str, repo: str) -> list[dict]:
    """Return gh's check rows for the PR head (empty until any check registers)."""
    # `gh pr checks --json` prints the rows and exits 0 even while checks are pending.
    # We read stdout directly instead of via gh_json because a PR with no checks
    # registered yet returns an empty body and exit 1. Populated JSON can also
    # describe failed checks despite a nonzero exit.
    proc = subprocess.run(
        ["gh", "pr", "checks", pr, "--repo", repo, "--json", "name,bucket,state"],
        capture_output=True,
        text=True,
        timeout=GH_TIMEOUT,
    )
    stderr = proc.stderr.strip()
    out = proc.stdout.strip()
    if not out:
        # A nonzero exit with populated rows only reports failing or pending checks;
        # an empty body plus an unexpected message is a failed call.
        if proc.returncode != 0 and not stderr.startswith(_GH_NO_CHECKS_PREFIX):
            raise _gh_failure(["pr", "checks", pr], returncode=proc.returncode, stderr=stderr)
        return []
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        raise GhError(f"`gh pr checks {pr}` returned unparseable JSON: {exc}") from exc


@dataclass(frozen=True)
class PrSnapshot:
    """The GitHub PR state used by the lifecycle selector."""

    state: str
    mergeable: str
    review_decision: str | None
    is_draft: bool
    url: str

    def payload(self) -> dict:
        return {
            "state": self.state,
            "mergeable": self.mergeable,
            "review_decision": self.review_decision,
            "is_draft": self.is_draft,
            "url": self.url,
        }


def gh_pr_snapshot(pr: str, repo: str) -> PrSnapshot:
    """Read the fields observed by ``github.pr``."""
    data = gh_json(["pr", "view", pr, "--repo", repo, "--json", "state,mergeable,reviewDecision,isDraft,url"])
    if not isinstance(data, dict):
        raise GhError(f"`gh pr view {pr}` returned {type(data).__name__}, expected an object")
    return PrSnapshot(
        state=data["state"],
        mergeable=data["mergeable"],
        review_decision=data["reviewDecision"] or None,
        is_draft=data["isDraft"],
        url=data["url"],
    )


@dataclass(frozen=True)
class GhRecord:
    """A comment or review from the GitHub API — the fields the activity sources need."""

    id: int
    author: str
    body: str
    url: str
    state: str | None
    kind: str


_RECORD_JQ = '.[]|{id:.id,author:(.user.login//""),body:(.body//""),url:(.html_url//""),state:(.state//null)}'


def gh_api_list(repo: str, path: str, *, kind: str) -> list[GhRecord]:
    """Return every record in a paginated GitHub collection, tagged with ``kind``."""
    # `gh --paginate` with `--jq` applies the filter per page, so the output is one
    # compact JSON object per element per line (JSONL) across all pages.
    out = _gh(["api", "--paginate", f"repos/{repo}/{path}", "--jq", _RECORD_JQ])
    return [GhRecord(**json.loads(line), kind=kind) for line in out.splitlines() if line.strip()]


def resolve_repo(repo: str | None) -> str:
    if repo:
        return repo
    data = gh_json(["repo", "view", "--json", "nameWithOwner"])
    return data["nameWithOwner"]  # pyrefly: ignore  # gh JSON shape


# The REST ``/user`` endpoint shares the core bucket that every concurrent waiter
# drains, and a drained bucket is indistinguishable from a bad credential. The
# GraphQL viewer query has its own quota.
_VIEWER_QUERY = "query { viewer { login } }"


def authenticated_user() -> str:
    """Return the login behind the current credential."""
    login = _gh(["api", "graphql", "-f", f"query={_VIEWER_QUERY}", "--jq", ".data.viewer.login"]).strip()
    if not login:
        raise GhError("`gh api graphql` returned no viewer login")
    return login


class PollResult(NamedTuple):
    exit_code: int | None  # None on timeout
    stdout: str
    stderr: str


def run_poll(command: str, *, timeout: float) -> PollResult:
    """Run a shell predicate; ``exit_code`` is None on timeout."""
    try:
        proc = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return PollResult(None, "", "")
    return PollResult(proc.returncode, proc.stdout, proc.stderr)


# -------------------------------------------------------------------- pure logic


@dataclass(frozen=True)
class CiOutcome:
    done: bool
    observed: int
    conclusion: str | None
    failing: tuple[str, ...]
    pending: tuple[str, ...]
    checks: tuple[dict, ...]


def evaluate_ci(rows: Iterable[dict]) -> CiOutcome:
    """Decide whether the ``github.ci`` arm should fire from `gh pr checks` rows.

    Fire the moment any check fails so the caller can start addressing the failure
    without waiting for the slower checks to finish; with nothing failing, fire only
    once every check has settled. Empty rows (no checks registered yet) or
    still-pending checks with none failing ⇒ keep waiting.
    """
    rows = list(rows)
    failing = tuple(r["name"] for r in rows if r["bucket"] in _CI_FAILING_BUCKETS)
    pending = tuple(r["name"] for r in rows if r["bucket"] == _CI_PENDING_BUCKET)
    if not rows or (pending and not failing):
        return CiOutcome(done=False, observed=len(rows), conclusion=None, failing=(), pending=pending, checks=())
    checks = tuple({"name": r["name"], "bucket": r["bucket"]} for r in rows)
    return CiOutcome(
        done=True,
        observed=len(rows),
        conclusion="failure" if failing else "success",
        failing=failing,
        pending=pending,
        checks=checks,
    )


def _fingerprint(record: GhRecord) -> str:
    """A content signature for a record, so an edited comment counts as new activity."""
    return f"{record.state or ''}\x00{record.body}"


def select_new(records: list[GhRecord], baseline: dict[int, str], ignore_authors: set[str]) -> list[GhRecord]:
    """Records that are new or edited since the baseline snapshot, excluding ignored authors.

    Keying on content rather than id alone lets a comment that a review bot posts as an
    in-progress placeholder and later edits in place re-surface once its real content lands.
    """
    return [r for r in records if r.author not in ignore_authors and baseline.get(r.id) != _fingerprint(r)]


class Significance(StrEnum):
    """How much a PR comment warrants waking the monitoring agent."""

    CONCERN = "concern"  # raises a real code concern — worth firing on
    PROGRESS = "progress"  # an in-progress placeholder, edited in place once the bot is done
    CLEAN = "clean"  # an explicit "nothing to address" verdict
    WRAPPER = "wrapper"  # an automated-review container; its findings arrive separately
    HANDSHAKE = "handshake"  # an access-control reply between bots


class CommentFilter(StrEnum):
    """Which new comments a PR-activity arm fires on."""

    SIGNIFICANT = "significant"  # only comments classified CONCERN
    ALL = "all"  # every new comment


# Bot logins as the REST API reports them (`.user.login`, which carries the `[bot]` suffix —
# unlike the GraphQL login, which does not).
CLAUDE_BOT = "claude[bot]"
CODEX_BOT = "chatgpt-codex-connector[bot]"
LOOM_BOT = "loom-oa-dev[bot]"
WEAVER_USER = "weaverbot"
_LOOM_SESSION_ENV = "LOOM_SESSION_ID"
_INSTALLATION_TOKEN_USER_ERROR = "Resource not accessible by integration (HTTP 403)"


def authenticated_author(*, in_loom_session: bool) -> str:
    """Resolve the actor whose comments the current credential creates."""
    try:
        return authenticated_user()
    except GhError as exc:
        # Installation tokens cannot query /user. Loom sessions using that
        # credential post comments as the known Loom App bot.
        if in_loom_session and _INSTALLATION_TOKEN_USER_ERROR in str(exc):
            return LOOM_BOT
        raise


# --- body shapes -------------------------------------------------------------------
#
# The review bots announce themselves the moment a PR opens with a placeholder — a heading,
# a task checklist, a spinner image, a link to the job — and then edit it in place into the
# real review. The heading wording tracks whatever prompt the bot is running ("Code review in
# progress", "Reviewing PR #123", "PR Review: <title>"), and the spinner is an opaque
# user-attachments URL, so neither is worth matching on. What holds across every variant is
# the structure: strip the scaffolding and a placeholder has no prose left.
#
# Structure alone is not enough to suppress — a reviewer may legitimately enumerate required
# fixes as an all-unchecked task list — so a placeholder must both look like one (a checklist
# or a "working…" label) and carry no substantive text.
_TASK_ITEM_RE = re.compile(r"^\s*[-*]\s*\[[ xX]\]\s.*$", re.MULTILINE)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s.*$", re.MULTILINE)
_HTML_TAG_RE = re.compile(r"<[^>]*>")
_HRULE_RE = re.compile(r"^\s*(?:-{3,}|={3,}|\*{3,})\s*$", re.MULTILINE)
_JOB_LINK_RE = re.compile(r"\[[^\]]*view (?:job|run)[^\]]*\]\([^)]*\)", re.IGNORECASE)
_WORKING_LABEL = r"working(?:\.\.\.|…)"
_WORKING_RE = re.compile(rf"{_WORKING_LABEL}|⏳|🔄", re.IGNORECASE)
_PLACEHOLDER_FILLER_RE = re.compile(rf"i'?ll analyze this and get back to you\.?|{_WORKING_LABEL}", re.IGNORECASE)
# Whitespace and markdown decoration carry no prose, so they do not count as residue.
_DECORATION_RE = re.compile("[\\s*_`>#~|.\\-\u2014\u2013]+")  # \u2014\u2013: the em/en dashes the bots rule off with
# Across 200 PRs of review-bot comments the two populations are cleanly separated: a
# placeholder leaves at most 50 characters of residue (a progress line such as "Running a
# multi-agent correctness review…"), while the shortest real review leaves 121. Nothing lands
# in between, so the cutoff sits in the empty band.
_PLACEHOLDER_RESIDUE_MAX = 80

# An explicit "nothing to address" verdict. The bots qualify the noun they cleared ("No code
# issues found", "No correctness bugs found", "No blocking issues"), so allow a couple of
# words between the negation and it.
_CLEAN_RE = re.compile(
    r"\bno\s+(?:\w+[\s-]+){0,2}(?:issues?|bugs?|concerns?|problems?|blockers?|findings?)\b"
    r"|\blgtm\b|\blooks good(?: to me)?\b|\bship it\b",
    re.IGNORECASE,
)
_CLEAN_HEAD = 400  # a clean verdict counts only if it leads the comment, not buried below a concern

# A qualified verdict clears one axis, not the review: the bots write "No correctness bugs
# found" and then report a compliance finding ("#### Findings (2 …)", "One hard-rule
# violation …") further down. So a verdict only counts as clean when nothing else in the body
# reports anything.
_FINDING_RE = re.compile(
    r"^\s*#{1,6}\s*findings?\b"
    r"|\b(?:one|two|three|four|five|\d+)\s+(?:finding|issue|bug|problem|violation|concern)s?\b"
    r"|\bviolat(?:es|ion|ions)\b|\bmust (?:be )?fix|\bneeds? fixing\b",
    re.IGNORECASE | re.MULTILINE,
)

# An automated-review summary whose actionable findings are posted as separate inline
# comments (e.g. Codex's top-level review body).
_WRAPPER_RE = re.compile(
    r"automated review suggestions|<summary>[^<]*About Codex|#+\s*💡?\s*Codex Review", re.IGNORECASE
)
_LOOM_PLACEHOLDER_RE = re.compile(r"^Working on this in loom: https://loom\.oa\.dev/s/[A-Za-z0-9_-]+/?$")
_LOOM_ACCESS_HANDSHAKE_RE = re.compile(
    r"^Hi @[A-Za-z0-9-]+\[bot\] — thanks for the ping\. "
    r"You're not on this loom instance's access list yet, so I can't pick this up\. "
    r"Ask an operator to grant you access, then tag me again and I'll jump in\.$"
)


def _placeholder_residue(body: str) -> str:
    """The prose a body carries once in-progress-placeholder scaffolding is stripped."""
    for pattern in (_HTML_TAG_RE, _TASK_ITEM_RE, _HEADING_RE, _HRULE_RE, _JOB_LINK_RE, _PLACEHOLDER_FILLER_RE):
        body = pattern.sub(" ", body)
    return _DECORATION_RE.sub("", body)


def is_progress_placeholder(body: str) -> bool:
    """Whether a body is a bot's in-progress placeholder rather than a report."""
    if not _TASK_ITEM_RE.search(body) and not _WORKING_RE.search(body):
        return False
    return len(_placeholder_residue(body)) <= _PLACEHOLDER_RESIDUE_MAX


def is_clean_verdict(body: str) -> bool:
    """Whether a body leads with a verdict that clears the whole review."""
    # A pass can report no findings while the overall review still needs attention.
    if re.search(r"\bsecurity:\s*(?:blocked|incomplete)\b", body, re.IGNORECASE):
        return False
    if "<!-- marin-holistic-review:" in body:
        return (
            re.findall(r"<!-- marin-review-result:(\S+) -->", body) == ["clean"]
            and re.findall(r"<!-- marin-security-verdict:(\S+) -->", body) == ["clear"]
            and "<!-- marin-holistic-verdict:needs-rework -->" not in body
        )
    verdict = _CLEAN_RE.search(body[:_CLEAN_HEAD])
    if not verdict:
        return False
    # Drop the verdict itself ("no issues") and the checklist scaffolding ("- [x] Validate
    # findings") before asking whether anything left over reports a finding.
    rest = body[: verdict.start()] + body[verdict.end() :]
    return not _FINDING_RE.search(_TASK_ITEM_RE.sub(" ", rest))


def is_review_wrapper(body: str) -> bool:
    return bool(_WRAPPER_RE.search(body))


def is_loom_placeholder(body: str) -> bool:
    return bool(_LOOM_PLACEHOLDER_RE.fullmatch(body))


def is_loom_access_handshake(body: str) -> bool:
    return bool(_LOOM_ACCESS_HANDSHAKE_RE.fullmatch(body))


@dataclass(frozen=True)
class CommentRule:
    """One entry in the noise catalog: whose comments it judges, and which shape it suppresses."""

    author: str
    matches: Callable[[str], bool]
    significance: Significance


# The catalog of mundane comment shapes, keyed on author and body shape. A rule only ever
# applies to the one bot it names, so a comment from anyone else — every human, and every bot
# we have not catalogued — wakes the agent. Extend by adding a rule, not by loosening one:
# suppressing a real review comment costs far more than an extra wake-up.
COMMENT_RULES: tuple[CommentRule, ...] = (
    CommentRule(CLAUDE_BOT, is_progress_placeholder, Significance.PROGRESS),
    CommentRule(CLAUDE_BOT, is_clean_verdict, Significance.CLEAN),
    CommentRule(CODEX_BOT, is_review_wrapper, Significance.WRAPPER),
    CommentRule(LOOM_BOT, is_loom_placeholder, Significance.PROGRESS),
    CommentRule(LOOM_BOT, is_loom_access_handshake, Significance.HANDSHAKE),
    CommentRule(LOOM_BOT, is_clean_verdict, Significance.CLEAN),
    CommentRule(WEAVER_USER, is_clean_verdict, Significance.CLEAN),
)


def classify_significance(body: str, author: str) -> Significance:
    """Classify a comment body as one of the ``Significance`` levels.

    An empty body is a container for inline comments that fire on their own. Otherwise the body
    is judged against the rules naming ``author``; anything left over is a ``CONCERN``, so an
    uncatalogued author always fires.
    """
    text = body.strip()
    if not text:
        return Significance.WRAPPER
    for rule in COMMENT_RULES:
        if author == rule.author and rule.matches(text):
            return rule.significance
    return Significance.CONCERN


# Reviews that decide the merge always fire, regardless of body — the state is the signal.
_DECISIVE_REVIEW_STATES = {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}


class PrEventReason(StrEnum):
    """Why a ``github.pr`` source fired."""

    MERGED = "merged"
    CLOSED = "closed"
    CONFLICTED = "conflicted"
    READY_FOR_REVIEW = "ready_for_review"
    REVIEW_DECISION = "review_decision"


def pr_event_reasons(before: PrSnapshot | None, after: PrSnapshot) -> tuple[PrEventReason, ...]:
    """Return every actionable PR lifecycle change between two snapshots."""
    reasons: list[PrEventReason] = []
    if after.state == "MERGED" and (before is None or before.state != after.state):
        reasons.append(PrEventReason.MERGED)
    elif after.state == "CLOSED" and (before is None or before.state != after.state):
        reasons.append(PrEventReason.CLOSED)
    if after.mergeable == "CONFLICTING" and (before is None or before.mergeable != after.mergeable):
        reasons.append(PrEventReason.CONFLICTED)
    if before is not None:
        if before.is_draft and not after.is_draft:
            reasons.append(PrEventReason.READY_FOR_REVIEW)
        if before.review_decision != after.review_decision:
            reasons.append(PrEventReason.REVIEW_DECISION)
    return tuple(reasons)


# ----------------------------------------------------------------------- sources


class Source:
    """One arm of the select. Subclasses implement ``check`` (return a payload or None)."""

    def __init__(self, spec: EventSpec):
        self.kind = spec.kind.value
        self.arg = spec.arg
        self.label = spec.raw
        self.last_status = "not yet checked"

    def check(self) -> dict | None:
        raise NotImplementedError

    def _attach_wakeup(self, wakeup: Event) -> None:
        del wakeup

    def _ready(self) -> bool:
        return False


def _parse_pr(arg: str) -> str:
    try:
        return str(int(arg))
    except ValueError:
        raise click.BadParameter(f"expected a PR number, got {arg!r}") from None


class CiSource(Source):
    """Fires the moment any check fails, else once every check passes, via gh's deduped view."""

    def __init__(self, spec: EventSpec, repo: str):
        super().__init__(spec)
        self.repo = repo
        self.pr = _parse_pr(spec.arg)

    def check(self) -> dict | None:
        outcome = evaluate_ci(gh_pr_checks(self.pr, self.repo))
        if not outcome.done:
            self.last_status = f"{outcome.observed} checks, none failing, not all done"
            return None
        if outcome.pending:
            self.last_status = f"failing early: {', '.join(outcome.failing)} ({len(outcome.pending)} still pending)"
        else:
            self.last_status = f"done: {outcome.conclusion} ({outcome.observed} checks)"
        return {
            "conclusion": outcome.conclusion,
            "failing": list(outcome.failing),
            "pending": list(outcome.pending),
            "observed_checks": outcome.observed,
            "checks": list(outcome.checks),
        }


class PrSource(Source):
    """Fires on actionable PR lifecycle and review-state changes."""

    def __init__(self, spec: EventSpec, repo: str):
        super().__init__(spec)
        self.repo = repo
        self.pr = _parse_pr(spec.arg)
        self.previous: PrSnapshot | None = None

    def check(self) -> dict | None:
        before = self.previous
        after = gh_pr_snapshot(self.pr, self.repo)
        self.previous = after
        reasons = pr_event_reasons(before, after)
        review_decision = after.review_decision or "NONE"
        self.last_status = (
            f"state={after.state}, mergeable={after.mergeable}, "
            f"review_decision={review_decision}, is_draft={after.is_draft}"
        )
        if not reasons:
            return None
        return {
            "reasons": [reason.value for reason in reasons],
            "before": before.payload() if before is not None else None,
            "after": after.payload(),
        }


class PrActivitySource(Source):
    """Fires on a new comment or review since launch, diffed against a content baseline.

    Subclasses supply the fetch (which endpoints), the significance test (which new
    records are worth firing on), and the fired payload; the baseline-snapshot / diff /
    absorb scaffold is shared.
    """

    noun = "records"

    def __init__(self, spec: EventSpec, repo: str, ignore_authors: set[str], comment_filter: CommentFilter):
        super().__init__(spec)
        self.repo = repo
        self.pr = _parse_pr(spec.arg)
        self.ignore_authors = ignore_authors
        self.comment_filter = comment_filter
        self.baseline: dict[int, str] | None = None

    def _fetch(self) -> list[GhRecord]:
        raise NotImplementedError

    def _is_significant(self, record: GhRecord) -> bool:
        """Whether this new/edited record raises a real concern worth firing on."""
        return classify_significance(record.body, record.author) is Significance.CONCERN

    def _payload(self, new: list[GhRecord]) -> dict:
        raise NotImplementedError

    def check(self) -> dict | None:
        records = self._fetch()
        fingerprints = {r.id: _fingerprint(r) for r in records}
        if self.baseline is None:
            self.baseline = fingerprints
            self.last_status = f"baseline {len(records)} {self.noun}"
            return None
        changed = select_new(records, self.baseline, self.ignore_authors)
        self.baseline.update(fingerprints)  # absorb current content so ignored/noise records never re-fire
        fired = changed if self.comment_filter is CommentFilter.ALL else [r for r in changed if self._is_significant(r)]
        self.last_status = f"{len(records)} {self.noun}" + (
            f"; {len(changed)} new/edited, {len(fired)} significant" if changed else ""
        )
        return self._payload(fired) if fired else None


class CommentSource(PrActivitySource):
    """Fires on a new issue-comment or review-comment."""

    noun = "comments"
    ENDPOINTS = (("issue_comment", "issues/{pr}/comments"), ("review_comment", "pulls/{pr}/comments"))

    def _fetch(self) -> list[GhRecord]:
        out: list[GhRecord] = []
        for kind, path in self.ENDPOINTS:
            out += gh_api_list(self.repo, path.format(pr=self.pr), kind=kind)
        return out

    def _payload(self, new: list[GhRecord]) -> dict:
        return {
            "comments": [
                {
                    "author": r.author,
                    "body": r.body,
                    "url": r.url,
                    "kind": r.kind,
                    "significance": classify_significance(r.body, r.author).value,
                }
                for r in new
            ]
        }


class ReviewSource(PrActivitySource):
    """Fires on a decisive review (approve / changes-requested / dismissed) or one whose body raises a concern."""

    noun = "reviews"

    def _fetch(self) -> list[GhRecord]:
        # PENDING reviews are unsubmitted drafts; they are not events.
        return [r for r in gh_api_list(self.repo, f"pulls/{self.pr}/reviews", kind="review") if r.state != "PENDING"]

    def _is_significant(self, record: GhRecord) -> bool:
        # A merge-deciding state is the signal even with an empty body; a bare COMMENTED
        # review is usually just a wrapper for inline comments that fire on their own.
        return record.state in _DECISIVE_REVIEW_STATES or super()._is_significant(record)

    def _payload(self, new: list[GhRecord]) -> dict:
        return {"reviews": [{"author": r.author, "state": r.state, "url": r.url} for r in new]}


class IrisJobSource(Source):
    """Fires when an Iris job reaches a terminal state."""

    def __init__(self, spec: EventSpec, wait_for_job: Callable[[JobName], JobStatus]):
        super().__init__(spec)
        try:
            self.job_id = JobName.from_wire(spec.arg)
        except ValueError:
            raise click.BadParameter(f"expected an Iris job ID, got {spec.arg!r}") from None
        self._wait_for_job = wait_for_job
        self._result: Future[JobStatus] = Future()
        self._wakeup: Event | None = None
        # The selector is a command-line process and exits after any arm fires.
        # A daemon worker lets that exit proceed without joining an Iris wait
        # that may still be retrying a controller outage or watching a long job.
        Thread(target=self._wait, name=f"iris-job-wait-{self.job_id}", daemon=True).start()

    def _wait(self) -> None:
        try:
            status = self._wait_for_job(self.job_id)
        except Exception as exc:
            self._result.set_exception(exc)
        else:
            self._result.set_result(status)
        if self._wakeup is not None:
            self._wakeup.set()

    def _attach_wakeup(self, wakeup: Event) -> None:
        self._wakeup = wakeup
        if self._result.done():
            wakeup.set()

    def _ready(self) -> bool:
        return self._result.done()

    def check(self) -> dict | None:
        if not self._result.done():
            self.last_status = "waiting"
            return None
        status = self._result.result()
        state_name = status.state.value
        self.last_status = state_name
        return {"state": state_name}


class PollSource(Source):
    def __init__(self, spec: EventSpec, poll_timeout: float):
        super().__init__(spec)
        self.command = spec.arg
        self.poll_timeout = poll_timeout

    def check(self) -> dict | None:
        poll = run_poll(self.command, timeout=self.poll_timeout)
        if poll.exit_code is None:
            self.last_status = f"timed out after {self.poll_timeout:g}s"
            return None
        self.last_status = f"exit {poll.exit_code}"
        if poll.exit_code != 0:
            return None
        return {
            "exit_code": 0,
            "command": self.command,
            "stdout_tail": _tail(poll.stdout),
            "stderr_tail": _tail(poll.stderr),
        }


def build_source(
    spec: EventSpec,
    *,
    repo: str,
    ignore_authors: set[str],
    poll_timeout: float,
    comment_filter: CommentFilter,
    iris_job_waiter: Callable[[JobName], JobStatus] | None,
) -> Source:
    if spec.kind is EventKind.GITHUB_CI:
        return CiSource(spec, repo)
    if spec.kind is EventKind.GITHUB_PR:
        return PrSource(spec, repo)
    if spec.kind is EventKind.GITHUB_PR_COMMENT:
        return CommentSource(spec, repo, ignore_authors, comment_filter)
    if spec.kind is EventKind.GITHUB_REVIEW:
        return ReviewSource(spec, repo, ignore_authors, comment_filter)
    if spec.kind is EventKind.IRIS_JOB:
        assert iris_job_waiter is not None
        return IrisJobSource(spec, iris_job_waiter)
    if spec.kind is EventKind.POLL:
        return PollSource(spec, poll_timeout)
    raise click.BadParameter(f"unsupported event kind {spec.kind!r}")  # pragma: no cover


# --------------------------------------------------------------------- scheduler


@dataclass
class _Armed:
    source: Source
    backoff: ExponentialBackoff
    due_at: float
    errors: int = 0
    rate_limit_delay: float = 0.0


@dataclass(frozen=True)
class BackoffConfig:
    initial: float
    maximum: float
    factor: float
    jitter: float


def _tail(text: str, *, max_lines: int = 40, max_chars: int = 4000) -> str:
    text = text.strip()
    if not text:
        return ""
    return "\n".join(text.splitlines()[-max_lines:])[-max_chars:]


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _timeout_result(sources: list[Source]) -> dict:
    return {
        "event": None,
        "status": "timeout",
        "sources": [{"label": s.label, "last_status": s.last_status} for s in sources],
    }


def _start_offset(initial: float) -> float:
    """A random first-check offset in ``[0, initial)`` so concurrent waits do not poll in lockstep."""
    return random.uniform(0.0, initial)


def select_loop(sources: list[Source], *, deadline: float | None, backoff: BackoffConfig) -> dict:
    """Check each source on its own backoff and honor asynchronous source wakeups."""
    wakeup = Event()
    for source in sources:
        source._attach_wakeup(wakeup)
    now = time.monotonic()
    armed = [
        _Armed(
            s,
            ExponentialBackoff(backoff.initial, backoff.maximum, backoff.factor, backoff.jitter),
            now + _start_offset(backoff.initial),
        )
        for s in sources
    ]
    while True:
        ready_arm = next((arm for arm in armed if arm.source._ready()), None)
        next_arm = ready_arm or min(armed, key=lambda a: a.due_at)
        now = time.monotonic()
        if deadline is not None and now >= deadline:
            return _timeout_result(sources)
        wait = 0.0 if ready_arm is not None else next_arm.due_at - now
        if deadline is not None:
            wait = min(wait, deadline - now)
        if wait > 0:
            wakeup.wait(timeout=wait)
            wakeup.clear()
            continue
        try:
            result = next_arm.source.check()
        except GhRateLimited as exc:
            # Every waiter shares one identity and one quota, so a rejection says
            # nothing about this source. Back off, spread out from the other lanes,
            # and stay armed instead of burning the source-error budget.
            next_arm.rate_limit_delay = next_rate_limit_delay(
                next_arm.rate_limit_delay, exc.retry_after, factor=backoff.factor
            )
            click.echo(
                f"[wait_for] {next_arm.source.label}: rate limited, retrying in {next_arm.rate_limit_delay:.0f}s: {exc}",
                err=True,
            )
            next_arm.due_at = time.monotonic() + _spread(next_arm.rate_limit_delay)
            continue
        except (GhError, OSError, subprocess.SubprocessError) as exc:
            next_arm.errors += 1
            click.echo(
                f"[wait_for] {next_arm.source.label}: {exc} (error {next_arm.errors}/{MAX_SOURCE_ERRORS})", err=True
            )
            if next_arm.errors >= MAX_SOURCE_ERRORS:
                raise
            next_arm.due_at = time.monotonic() + next_arm.backoff.next_interval()
            continue
        next_arm.errors = 0
        next_arm.rate_limit_delay = 0.0
        if result is not None:
            return {
                "event": next_arm.source.kind,
                "arg": next_arm.source.arg,
                "label": next_arm.source.label,
                "fired_at": _now_iso(),
                "result": result,
            }
        next_arm.due_at = time.monotonic() + next_arm.backoff.next_interval()


# ----------------------------------------------------------------------- CLI glue


def read_specs(argv_specs: tuple[str, ...], *, use_stdin: bool | None) -> list[EventSpec]:
    raw = list(argv_specs)
    # Explicit --stdin always merges stdin in; otherwise only auto-read it when no
    # argv specs were given, so the argv form never blocks on or consumes stdin.
    if use_stdin or (use_stdin is None and not raw and not sys.stdin.isatty()):
        raw += [line for line in sys.stdin.read().splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not raw:
        raise click.UsageError("no events given; pass specs as arguments or on stdin")
    return [parse_spec(s) for s in raw]


def retry_rate_limited[T](call: Callable[[], T], *, backoff: BackoffConfig, deadline: float | None) -> T:
    """Run a startup probe, waiting out GitHub rate-limit rejections.

    Every concurrent waiter shares one identity, so a rejection at startup means
    "too many waiters", not "bad credential". Wait as long as the caller's own
    ``--timeout`` budget allows, then surface the rejection.
    """
    delay = 0.0
    while True:
        try:
            return call()
        except GhRateLimited as exc:
            delay = next_rate_limit_delay(delay, exc.retry_after, factor=backoff.factor)
            wait = _spread(delay)
            if deadline is not None and time.monotonic() + wait >= deadline:
                raise
            click.echo(f"[wait_for] rate limited, retrying in {delay:.0f}s: {exc}", err=True)
            time.sleep(wait)


def _wait_for_iris_job(
    controller_address: str,
    bundle_id: str | None,
    job_id: JobName,
) -> JobStatus:
    with IrisClient.in_cluster(controller_address, bundle_id=bundle_id) as client:
        return Job(client, job_id).wait(timeout=float("inf"), raise_on_failure=False)


def _iris_job_waiter_from_job_info() -> Callable[[JobName], JobStatus]:
    info = get_job_info()
    if info is None:
        raise click.ClickException("iris.job requires wait_for.py to run inside an Iris job")
    if not info.controller_address:
        raise click.ClickException("iris.job requires a controller address in the current Iris job metadata")
    return partial(_wait_for_iris_job, info.controller_address, info.bundle_id)


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("specs", nargs=-1)
@click.option(
    "--stdin/--no-stdin",
    "use_stdin",
    default=None,
    help="Read specs from stdin (default: auto when no argv specs and stdin is not a TTY).",
)
@click.option("--timeout", default=None, help="Overall deadline, e.g. 90, 30m, 4h. Default: wait indefinitely.")
@click.option("--poll-timeout", default="120", help="Per-attempt timeout for `poll` commands.")
@click.option(
    "--initial-interval",
    default="10",
    help="First selector-polled source backoff interval; each arm first polls at a random point inside it.",
)
@click.option("--max-interval", default="120", help="Selector-polled source backoff ceiling.")
@click.option("--factor", default=2.0, type=float, help="Selector-polled source backoff growth factor.")
@click.option("--jitter", default=0.1, type=float, help="Selector-polled source backoff jitter fraction in [0, 1).")
@click.option("--repo", default=None, help="OWNER/NAME (default: gh auto-detect from cwd).")
@click.option("--ignore-author", "ignore_authors", multiple=True, help="Comment/review author to ignore (repeatable).")
@click.option("--include-self", is_flag=True, help="Do not ignore the authenticated user's own comments.")
@click.option(
    "--comment-filter",
    type=click.Choice([f.value for f in CommentFilter]),
    default=CommentFilter.SIGNIFICANT.value,
    help="Which new comments fire github.pr_comment/github.review: 'significant' skips catalogued bot progress, "
    "clean verdicts, review wrappers, session acknowledgements, and access handshakes; 'all' fires on every new "
    "comment.",
)
@click.option("--quiet", is_flag=True, help="Print only the fired event kind, not the JSON payload.")
def main(
    specs: tuple[str, ...],
    use_stdin: bool | None,
    timeout: str | None,
    poll_timeout: str,
    initial_interval: str,
    max_interval: str,
    factor: float,
    jitter: float,
    repo: str | None,
    ignore_authors: tuple[str, ...],
    include_self: bool,
    comment_filter: str,
    quiet: bool,
) -> None:
    """Block until the first armed event fires; print which one as JSON.

    github.pr watches lifecycle and review-decision changes only. Arm
    github.pr_comment and github.review separately to watch feedback bodies.
    """
    parsed = read_specs(specs, use_stdin=use_stdin)
    github_kinds = (EventKind.GITHUB_CI, EventKind.GITHUB_PR, EventKind.GITHUB_PR_COMMENT, EventKind.GITHUB_REVIEW)
    needs_github = any(s.kind in github_kinds for s in parsed)
    needs_authors = any(s.kind in (EventKind.GITHUB_PR_COMMENT, EventKind.GITHUB_REVIEW) for s in parsed)
    needs_iris = any(s.kind is EventKind.IRIS_JOB for s in parsed)

    try:
        deadline = None if timeout is None else time.monotonic() + parse_duration(timeout)
        backoff = BackoffConfig(
            initial=parse_duration(initial_interval),
            maximum=parse_duration(max_interval),
            factor=factor,
            jitter=jitter,
        )
        resolved_repo = (
            retry_rate_limited(lambda: resolve_repo(repo), backoff=backoff, deadline=deadline) if needs_github else ""
        )
        ignored = set(ignore_authors)
        if needs_authors and not include_self:
            in_loom_session = bool(os.environ.get(_LOOM_SESSION_ENV))
            ignored.add(
                retry_rate_limited(
                    lambda: authenticated_author(in_loom_session=in_loom_session),
                    backoff=backoff,
                    deadline=deadline,
                )
            )
        iris_job_waiter = _iris_job_waiter_from_job_info() if needs_iris else None
        sources = [
            build_source(
                s,
                repo=resolved_repo,
                ignore_authors=ignored,
                poll_timeout=parse_duration(poll_timeout),
                comment_filter=CommentFilter(comment_filter),
                iris_job_waiter=iris_job_waiter,
            )
            for s in parsed
        ]
        result = select_loop(sources, deadline=deadline, backoff=backoff)
    except GhError as exc:
        raise click.ClickException(str(exc)) from exc
    except ConnectError as exc:
        raise click.ClickException(format_connect_error(exc)) from exc
    except KeyboardInterrupt:
        click.echo("[wait_for] interrupted", err=True)
        raise SystemExit(130) from None

    if result.get("status") == "timeout":
        click.echo("timeout" if quiet else json.dumps(result))
        raise SystemExit(2)
    click.echo(result["event"] if quiet else json.dumps(result))


if __name__ == "__main__":
    main()
