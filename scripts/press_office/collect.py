# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Collect pinned public repository evidence without running repository code."""

import argparse
import base64
import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlencode

from scripts.press_office.public import REPOS, PublicGitHub, digest, links, sanitize, write_json

MAX_INPUTS = 100
MAX_COMMENTS = 100
MAX_ISSUES = 12
ISSUE_PAGE_SIZE = 100
NOTEBOOK_URL = re.compile(
    r"https://github.com/(marin-community/(?:marin-logbooks|marin))/blob/" r"([0-9a-f]{40})/([\w./-]+\.md)(?:#.*)?"
)


def git(root: Path, *args: str) -> str:
    env = {name: value for name, value in os.environ.items() if name != "LOOM_TOKEN"}
    return subprocess.run(
        ["git", "-C", str(root), *args], env=env, check=True, capture_output=True, text=True, timeout=90
    ).stdout


def verify_origin(root: Path, repo: str) -> None:
    if (
        git(root, "config", "--local", "--get", "remote.origin.url").strip().removesuffix(".git")
        != f"https://github.com/{repo}"
    ):
        raise ValueError("checkout must have the expected public origin")


def checkout(root: Path, revision: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("supply a full pinned commit SHA")
    git(root, "cat-file", "-e", f"{revision}^{{commit}}")


@dataclass(frozen=True)
class IssueWindow:
    start: datetime
    end: datetime

    def numbers(self, client: PublicGitHub) -> list[int]:
        if (
            not self.start.tzinfo
            or not self.end.tzinfo
            or not timedelta(0) < self.end - self.start <= timedelta(days=14)
        ):
            raise ValueError("use a timezone-qualified window of at most 14 days")
        query = urlencode(
            {
                "state": "closed",
                "labels": "experiment",
                "sort": "updated",
                "direction": "asc",
                "since": self.start.isoformat(),
                "per_page": ISSUE_PAGE_SIZE,
            }
        )
        issues = client.get(REPOS[0], f"issues?{query}")
        within = [issue for issue in issues if self.start < datetime.fromisoformat(issue["updated_at"]) <= self.end]
        if len(within) == ISSUE_PAGE_SIZE:
            raise ValueError("possibly truncated issue window; narrow it")
        return [issue["number"] for issue in within if "pull_request" not in issue]


@dataclass(frozen=True)
class Collection:
    logbooks: Path
    logbooks_base: str
    logbooks_head: str
    website: Path
    website_head: str


def changed(root: Path, base: str, head: str, prefix: str) -> list[str]:
    git(root, "merge-base", "--is-ancestor", base, head)
    files = git(root, "diff", "--name-only", "-z", "--diff-filter=AM", base, head, "--", prefix).rstrip("\0").split("\0")
    files = [path for path in files if path]
    if len(files) > MAX_INPUTS:
        raise ValueError("file range exceeds 100 inputs; narrow the range")
    return files


def blob(root: Path, revision: str, path: str) -> str:
    if int(git(root, "cat-file", "-s", f"{revision}:{path}")) > 200_000:
        raise ValueError(f"file too large for shadow intake: {path}")
    return git(root, "show", f"{revision}:{path}")


def issue_source(client: PublicGitHub, repo: str, number: int) -> dict:
    issue = client.get(repo, f"issues/{number}")
    if issue["comments"] > MAX_COMMENTS:
        raise ValueError(f"incomplete issue thread: {repo}#{number}")
    comments = client.get(repo, f"issues/{number}/comments?per_page=100") if issue["comments"] else []
    if len(comments) != issue["comments"]:
        raise ValueError(f"incomplete issue thread: {repo}#{number}")
    text = issue["body"] or ""
    for comment in comments:
        text += f"\n\n[{comment['html_url']}] ({comment['updated_at']})\n{comment['body']}"
    text = re.sub(
        r"(?<![\w/])marin-community/marin-logbooks#(\d+)",
        r"https://github.com/marin-community/marin-logbooks/issues/\1",
        text,
    )
    text = re.sub(r"(?<![\w/])#(\d+)", rf"https://github.com/{repo}/issues/\1", text)
    labels = [label["name"] for label in issue["labels"]]
    return {
        "id": f"{repo}:issue:{number}",
        "kind": "pull" if "pull_request" in issue else "issue",
        "repo": repo,
        "url": issue["html_url"],
        "title": issue["title"],
        "text": sanitize(text),
        "revision": digest([issue["body"], comments, labels, issue["state"], issue.get("state_reason")]),
        "updated_at": issue["updated_at"],
        "closed_at": issue["closed_at"],
        "state": issue["state"],
        "state_reason": issue.get("state_reason"),
        "labels": labels,
        "public": True,
        "links": links(text),
        "agent_signal": "agent-generated" in labels or "🤖" in text,
    }


def index_source(revision: str, path: str, text: str) -> dict:
    return {
        "id": f"logbook:{path}",
        "kind": "index",
        "repo": REPOS[1],
        "path": path,
        "url": f"https://github.com/{REPOS[1]}/blob/{revision}/{quote(path)}",
        "title": next(iter(text.splitlines()), path).lstrip("# "),
        "text": sanitize(text),
        "revision": revision,
        "public": True,
        "links": links(text),
    }


def collect(
    args: Collection, client: PublicGitHub, *, window: IssueWindow | None = None, issue_numbers: tuple[int, ...] = ()
) -> dict:
    for repo in REPOS:
        client.verify(repo)
    verify_origin(args.logbooks, REPOS[1])
    verify_origin(args.website, REPOS[2])
    checkout(args.logbooks, args.logbooks_base)
    checkout(args.logbooks, args.logbooks_head)
    checkout(args.website, args.website_head)

    sources, skipped = [], []
    for path in changed(args.logbooks, args.logbooks_base, args.logbooks_head, "index/"):
        if not path.endswith(".md") or Path(path).name == "INDEX.md":
            continue
        text = blob(args.logbooks, args.logbooks_head, path)
        present = git(args.logbooks, "ls-tree", "--name-only", args.logbooks_base, "--", path).strip()
        before = blob(args.logbooks, args.logbooks_base, path) if present else ""
        if re.sub(r"\s+", "", text) == re.sub(r"\s+", "", before):
            skipped.append({"source": path, "reason": "mechanical index edit"})
            continue
        sources.append(
            {
                **index_source(args.logbooks_head, path, text),
                "previous_text": sanitize(before),
                "previous_links": links(before),
            }
        )

    if issue_numbers:
        numbers = sorted(set(issue_numbers))
        issue_selection = {"mode": "explicit public examples", "issues": numbers}
    else:
        numbers = window.numbers(client) if window else []
        issue_selection = {"since": window.start.isoformat(), "until": window.end.isoformat()} if window else {}
    if len(numbers) > MAX_ISSUES or len(sources) + len(numbers) > MAX_INPUTS:
        raise ValueError("input budget exceeded; narrow the window")
    sources.extend(issue_source(client, REPOS[0], number) for number in numbers)

    evidence = {}
    for source in sources:
        for url in source["links"]:
            match = re.fullmatch(r"https://github.com/marin-community/marin-logbooks/issues/(\d+)", url)
            if match and url not in evidence:
                evidence[url] = issue_source(client, REPOS[1], int(match[1]))
    notebooks = sorted(
        {
            url
            for source in [*sources, *evidence.values()]
            for url in [*source["links"], *source.get("previous_links", [])]
            if NOTEBOOK_URL.fullmatch(url) and any(part in url for part in ("/logbooks/", "/notebook/", "/notebook.md"))
        }
    )
    if len(notebooks) > 12:
        raise ValueError("notebook link budget exceeded; narrow the range")
    for url in notebooks:
        match = NOTEBOOK_URL.fullmatch(url)
        if not match:
            continue
        repo, revision, path = match.groups()
        try:
            record = client.get(repo, f"contents/{quote(path)}?ref={revision}")
        except HTTPError as error:
            if error.code != HTTPStatus.NOT_FOUND:
                raise
            skipped.append({"source": url, "reason": "pinned notebook unavailable"})
            continue
        text = base64.b64decode(record["content"]).decode()
        evidence[url] = {
            "id": f"{repo}:blob:{revision}:{path}",
            "url": url,
            "text": sanitize(text),
            "revision": revision,
            "public": True,
            "links": links(text),
        }

    stories = []
    today = datetime.now(UTC).date().isoformat()
    for directory in ("_research_notes", "_posts"):
        for path in git(args.website, "ls-tree", "-r", "--name-only", args.website_head, "--", directory).splitlines():
            if not path.endswith((".md", ".markdown")):
                continue
            if len(stories) >= 200:
                raise ValueError("website coverage scan exceeds 200 files")
            text = blob(args.website, args.website_head, path)
            slug = Path(path).stem
            canonical_url = f"https://marin.community/research-notes/{slug}/"
            if directory == "_posts":
                match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})-(.+)", slug)
                if not match:
                    raise ValueError(f"unexpected website post path: {path}")
                canonical_url = "https://marin.community/blog/" + "/".join(match.groups()) + "/"
            permalink = re.search(r"^permalink: [\"']?(/[^\s\"']+)", text, re.M)
            if permalink:
                canonical_url = "https://marin.community" + permalink[1]
            frontmatter = text[4:].partition("\n---\n")[0] if text.startswith("---\n") else ""
            date = re.search(r"^date:\s*[\"']?(\d{4}-\d{2}-\d{2})", frontmatter, re.M)
            unpublished = re.search(r"^(draft:\s*true|published:\s*false)\s*$", frontmatter, re.M | re.I)
            published_note = directory == "_research_notes" and date is not None and date[1] <= today and not unpublished
            stories.append(
                {
                    "id": path,
                    "url": canonical_url,
                    "status": "website-source",
                    "published_note": published_note,
                    "source_url": f"https://github.com/{REPOS[2]}/blob/{args.website_head}/{quote(path)}",
                    "text": sanitize(text),
                    "links": links(text),
                }
            )
    return {
        "schema": 1,
        "revision": {
            "logbooks": args.logbooks_head,
            "logbooks_base": args.logbooks_base,
            "website": args.website_head,
        },
        "window": issue_selection,
        "sources": sources,
        "evidence": evidence,
        "stories": stories,
        "collection_skips": skipped,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for repo in ("logbooks", "website"):
        parser.add_argument(f"--{repo}", type=Path, required=True)
        parser.add_argument(f"--{repo}-head", required=True)
    parser.add_argument("--logbooks-base", required=True)
    parser.add_argument("--issue-number", type=int, action="append")
    parser.add_argument("--since")
    parser.add_argument("--until")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.issue_number and not (args.since and args.until):
        parser.error("pass --issue-number or a --since/--until window")
    collection = Collection(args.logbooks, args.logbooks_base, args.logbooks_head, args.website, args.website_head)
    window = (
        None
        if args.issue_number
        else IssueWindow(datetime.fromisoformat(args.since), datetime.fromisoformat(args.until))
    )
    snapshot = collect(collection, PublicGitHub(), window=window, issue_numbers=tuple(args.issue_number or ()))
    write_json(args.output, snapshot)
    print(
        json.dumps(
            {
                "snapshot": str(args.output),
                "sources": len(snapshot["sources"]),
                "resolved_evidence": len(snapshot["evidence"]),
                "revision": snapshot["revision"],
            }
        )
    )


if __name__ == "__main__":
    main()
