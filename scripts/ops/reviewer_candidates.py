# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the people who recently wrote or reviewed the code that a Marin pull request changes, as JSON."""

import argparse
import json
import re
import subprocess
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import PurePosixPath

from infra.codehealth.github_review_corpus import is_non_human_author
from infra.codehealth.review_tables import DEFAULT_BOT_LOGINS
from scripts.ops.pr_review_reminders import AGENT_MARKER, REPO, has_write_access, records

HISTORY_WINDOW = "180 days ago"
MAX_PRIOR_PULLS = 50
MAX_CANDIDATES = 8
# These people change code across the whole repository, so counts alone would suggest them for most PRs.
FALLBACK_REVIEWERS = frozenset({"dlwh", "rjpower"})
COMMIT_MARK = "\x01"
SQUASH_SUBJECT = re.compile(r"\(#(\d+)\)$")
PRIOR_PULL_FIELDS = """
  number
  author { login __typename }
  reviews(first: 50) {
    nodes { state body author { login __typename } comments(first: 1) { nodes { body } } }
  }
"""


@dataclass(frozen=True)
class Candidate:
    login: str
    authored: list[int]
    """Prior pull requests on the changed paths that this person wrote."""
    reviewed: list[int]
    """Prior pull requests on the changed paths that this person reviewed."""
    open_requests: int
    """Open pull requests that already wait for this person's review."""
    fallback: bool
    """Whether to choose this person only when no other candidate knows the code."""


@dataclass(frozen=True)
class PriorPull:
    number: int
    author: str | None
    """The human author, or None for an agent or deleted account."""
    reviewers: frozenset[str]


def run(*command: str) -> str:
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout


def history_paths(changed: Iterable[str], tracked: set[str]) -> list[str]:
    """Map each file or directory to itself, or to its nearest tracked directory when it is new."""
    directories = {str(parent) for path in tracked for parent in PurePosixPath(path).parents}
    known = tracked | directories
    paths = set()
    for path in changed:
        if path in known:
            paths.add(path)
            continue
        parent = next(str(p) for p in PurePosixPath(path).parents if str(p) in directories)
        # The repository root matches every commit and says nothing about ownership.
        if parent != ".":
            paths.add(parent)
    return sorted(paths)


def prior_pulls(log: str) -> list[int]:
    """Return squash-merged PR numbers from a name-only log, most changed-path overlap first, then newest."""
    overlap: Counter[int] = Counter()
    for commit in log.split(COMMIT_MARK)[1:]:
        subject, *files = commit.strip().splitlines()
        if match := SQUASH_SUBJECT.search(subject):
            overlap[int(match[1])] += sum(bool(file) for file in files)
    # Counter preserves the log's newest-first order for equal overlap.
    return [number for number, _ in overlap.most_common(MAX_PRIOR_PULLS)]


def human_login(account: dict | None) -> str | None:
    if account is None or is_non_human_author(account, DEFAULT_BOT_LOGINS):
        return None
    return account["login"]


def parse_prior_pull(pull: dict) -> PriorPull:
    author = human_login(pull["author"])
    reviewers = set()
    for review in pull["reviews"]["nodes"]:
        bodies = [review["body"], *(comment["body"] for comment in review["comments"]["nodes"])]
        login = human_login(review["author"])
        # Agents also review through people's own accounts and mark what they post.
        if login and not any(body.lstrip().startswith(AGENT_MARKER) for body in bodies):
            reviewers.add(login)
    return PriorPull(pull["number"], author, frozenset(reviewers - {author}))


def rank_candidates(pulls: Iterable[PriorPull], author: str, open_requests: Counter[str]) -> list[Candidate]:
    """Rank people other than `author` by prior pull requests written or reviewed, then by the newest one."""
    authored: dict[str, list[int]] = {}
    reviewed: dict[str, list[int]] = {}
    for pull in pulls:
        if pull.author:
            authored.setdefault(pull.author, []).append(pull.number)
        for login in pull.reviewers:
            reviewed.setdefault(login, []).append(pull.number)
    candidates = [
        Candidate(
            login, authored.get(login, []), reviewed.get(login, []), open_requests[login], login in FALLBACK_REVIEWERS
        )
        for login in authored.keys() | reviewed.keys()
        if login.casefold() != author.casefold()
    ]

    def experience(candidate: Candidate) -> tuple[int, int]:
        numbers = candidate.authored + candidate.reviewed
        return len(numbers), max(numbers)

    return sorted(candidates, key=experience, reverse=True)


def fetch_pulls(numbers: list[int]) -> list[PriorPull]:
    if not numbers:
        return []
    owner, name = REPO.split("/")
    fields = " ".join(f"p{number}: pullRequest(number: {number}) {{ {PRIOR_PULL_FIELDS} }}" for number in numbers)
    query = f'{{ repository(owner: "{owner}", name: "{name}") {{ {fields} }} }}'
    pulls = json.loads(run("gh", "api", "graphql", "-f", f"query={query}"))["data"]["repository"]
    return [parse_prior_pull(pull) for pull in pulls.values()]


def open_review_requests() -> Counter[str]:
    pulls = records("pulls?state=open", "[.requested_reviewers[].login]")
    return Counter(login for reviewers in pulls for login in reviewers)


def candidates_for_paths(paths: list[str], base: str, author: str, open_requests: Counter[str]) -> list[Candidate]:
    if not paths:
        return []
    log = run("git", "log", base, f"--since={HISTORY_WINDOW}", "--name-only", f"--format={COMMIT_MARK}%s", "--", *paths)
    ranked = rank_candidates(fetch_pulls(prior_pulls(log)), author, open_requests)
    regular = (c for c in ranked if not c.fallback and has_write_access(c.login))
    fallbacks = (c for c in ranked if c.fallback and has_write_access(c.login))
    return [*islice(regular, MAX_CANDIDATES), *fallbacks]


def reviewer_candidates(number: int, base: str) -> list[Candidate]:
    """Return candidates for the changed files, or for their directories when only the author knows the files."""
    author = run("gh", "api", f"repos/{REPO}/pulls/{number}", "--jq", ".user.login").strip()
    changed = [file["path"] for file in records(f"pulls/{number}/files", "{path: (.previous_filename // .filename)}")]
    tracked = set(run("git", "ls-tree", "-r", "--name-only", base).splitlines())
    open_requests = open_review_requests()
    paths = history_paths(changed, tracked)
    if candidates := candidates_for_paths(paths, base, author, open_requests):
        return candidates
    directories = {str(PurePosixPath(path).parent) for path in changed} - {"."}
    return candidates_for_paths(history_paths(directories, tracked), base, author, open_requests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, help="Pull request number")
    parser.add_argument("--base", default="origin/main", help="Local Git revision whose history names the candidates")
    args = parser.parse_args()
    print(json.dumps([asdict(candidate) for candidate in reviewer_candidates(args.number, args.base)], indent=2))
