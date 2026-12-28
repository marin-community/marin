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
from pathlib import PurePosixPath

from infra.codehealth.review_tables import DEFAULT_BOT_LOGINS
from scripts.ops.pr_review_reminders import AGENT_MARKER, REPO, has_write_access, records

HISTORY_WINDOW = "180 days ago"
MAX_PRIOR_PULLS = 50
MAX_CANDIDATES = 8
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


def run(*command: str) -> str:
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout


def history_paths(changed: Iterable[str], tracked: set[str]) -> list[str]:
    """Map each changed path to itself, or to its nearest tracked directory when the path is new."""
    directories = {str(parent) for path in tracked for parent in PurePosixPath(path).parents}
    paths = set()
    for path in changed:
        if path in tracked:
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


def is_human(account: dict | None) -> bool:
    # Agent accounts such as weaverbot are ordinary GitHub users.
    return account is not None and account["__typename"] == "User" and account["login"].lower() not in DEFAULT_BOT_LOGINS


def is_human_review(review: dict) -> bool:
    if not is_human(review["author"]):
        return False
    bodies = [review["body"], *(comment["body"] for comment in review["comments"]["nodes"])]
    return not any(body.lstrip().startswith(AGENT_MARKER) for body in bodies)


def rank_candidates(pulls: Iterable[dict], author: str, open_requests: Counter[str]) -> list[Candidate]:
    """Rank people by the number of prior pull requests they wrote or reviewed, excluding `author` and agents."""
    authored: dict[str, list[int]] = {}
    reviewed: dict[str, list[int]] = {}
    for pull in pulls:
        writer = pull["author"]
        if is_human(writer):
            authored.setdefault(writer["login"], []).append(pull["number"])
        reviewers = {review["author"]["login"] for review in pull["reviews"]["nodes"] if is_human_review(review)}
        for login in reviewers - {writer["login"] if writer else None}:
            reviewed.setdefault(login, []).append(pull["number"])
    candidates = [
        Candidate(login, authored.get(login, []), reviewed.get(login, []), open_requests[login])
        for login in authored.keys() | reviewed.keys()
        if login.casefold() != author.casefold()
    ]
    return sorted(candidates, key=lambda c: (-len(c.authored) - len(c.reviewed), c.login.casefold()))


def fetch_pulls(numbers: list[int]) -> list[dict]:
    if not numbers:
        return []
    owner, name = REPO.split("/")
    fields = " ".join(f"p{number}: pullRequest(number: {number}) {{ {PRIOR_PULL_FIELDS} }}" for number in numbers)
    query = f'{{ repository(owner: "{owner}", name: "{name}") {{ {fields} }} }}'
    return list(json.loads(run("gh", "api", "graphql", "-f", f"query={query}"))["data"]["repository"].values())


def open_review_requests() -> Counter[str]:
    pulls = records("pulls?state=open", "[.requested_reviewers[].login]")
    return Counter(login for reviewers in pulls for login in reviewers)


def reviewer_candidates(number: int, base: str) -> list[Candidate]:
    author = run("gh", "api", f"repos/{REPO}/pulls/{number}", "--jq", ".user.login").strip()
    changed = [file["path"] for file in records(f"pulls/{number}/files", "{path: (.previous_filename // .filename)}")]
    paths = history_paths(changed, set(run("git", "ls-tree", "-r", "--name-only", base).splitlines()))
    if not paths:
        return []
    log = run("git", "log", base, f"--since={HISTORY_WINDOW}", "--name-only", f"--format={COMMIT_MARK}%s", "--", *paths)
    candidates = []
    for candidate in rank_candidates(fetch_pulls(prior_pulls(log)), author, open_review_requests()):
        if has_write_access(candidate.login):
            candidates.append(candidate)
        if len(candidates) == MAX_CANDIDATES:
            break
    return candidates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, help="Pull request number")
    parser.add_argument("--base", default="origin/main", help="Local Git revision whose history names the candidates")
    args = parser.parse_args()
    print(json.dumps([asdict(candidate) for candidate in reviewer_candidates(args.number, args.base)], indent=2))
