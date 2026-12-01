# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Collect pinned public repository evidence without running repository code."""

import argparse
import base64
import json
import re
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote, urlencode

from scripts.press_office.public import PIN_RE, REPOS, PublicGitHub, digest, links, sanitize, write_json

MAX_INPUTS = 100
MAX_COMMENTS = 100


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def checkout(root: Path, repo: str, revision: str):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("supply a full pinned commit SHA")
    if git(root, "remote", "get-url", "origin").strip().removesuffix(".git") != f"https://github.com/{repo}":
        raise ValueError("checkout must have the expected public origin")
    git(root, "cat-file", "-e", f"{revision}^{{commit}}")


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
        "body": sanitize(issue["body"] or ""),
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


def file_source(repo: str, revision: str, path: str, kind: str, text: str) -> dict:
    return {
        "id": f"{'logbook' if kind == 'index' else 'experiment'}:{path}",
        "kind": kind,
        "repo": repo,
        "path": path,
        "url": f"https://github.com/{repo}/blob/{revision}/{quote(path)}",
        "title": next(iter(text.splitlines()), path).lstrip("# ") if kind == "index" else path,
        "text": sanitize(text),
        "revision": revision,
        "public": True,
        "links": links(text),
    }


def collect(args: argparse.Namespace) -> dict:
    client = PublicGitHub()
    for name, repo in zip(("marin", "logbooks", "website"), REPOS, strict=True):
        client.verify(repo)
        checkout(getattr(args, name), repo, getattr(args, f"{name}_head"))
        if name != "website":
            checkout(getattr(args, name), repo, getattr(args, f"{name}_base"))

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
                **file_source(REPOS[1], args.logbooks_head, path, "index", text),
                "previous_text": sanitize(before),
            }
        )
    for path in changed(args.marin, args.marin_base, args.marin_head, "experiments/"):
        text = blob(args.marin, args.marin_head, path)
        sources.append(file_source(REPOS[0], args.marin_head, path, "file", text))

    if args.issue_number:
        numbers = sorted(set(args.issue_number))
        window = {"mode": "explicit public examples", "issues": numbers}
    else:
        start, end = datetime.fromisoformat(args.since), datetime.fromisoformat(args.until)
        if not start.tzinfo or not end.tzinfo or not timedelta(0) < end - start <= timedelta(days=14):
            raise ValueError("use a timezone-qualified window of at most 14 days")
        query = urlencode({"state": "all", "sort": "updated", "direction": "asc", "since": args.since, "per_page": 100})
        issues = client.get(REPOS[0], f"issues?{query}")
        if len(issues) == 100:
            raise ValueError("possibly truncated issue window; narrow it")
        numbers = [issue["number"] for issue in issues if datetime.fromisoformat(issue["updated_at"]) <= end]
        window = {"since": args.since, "until": args.until}
    if len(numbers) > 12 or len(sources) + len(numbers) > MAX_INPUTS:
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
            for url in source["links"]
            if PIN_RE.search(url) and "/logbooks/" in url
        }
    )
    if len(notebooks) > 12:
        raise ValueError("notebook link budget exceeded; narrow the range")
    for url in notebooks:
        match = re.fullmatch(
            r"https://github.com/(marin-community/marin-logbooks)/blob/([0-9a-f]{40})/([^#]+)(?:#.*)?", url
        )
        if not match:
            continue
        repo, revision, path = match.groups()
        record = client.get(repo, f"contents/{path}?ref={revision}")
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
    for directory in ("_research_notes", "_posts"):
        for path in git(args.website, "ls-tree", "-r", "--name-only", args.website_head, "--", directory).splitlines():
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
            stories.append(
                {
                    "id": path,
                    "url": canonical_url,
                    "status": "website-source",
                    "source_url": f"https://github.com/{REPOS[2]}/blob/{args.website_head}/{quote(path)}",
                    "text": sanitize(text),
                    "links": links(text),
                }
            )
    return {
        "schema": 1,
        "revision": {
            "marin": args.marin_head,
            "marin_base": args.marin_base,
            "logbooks": args.logbooks_head,
            "logbooks_base": args.logbooks_base,
            "website": args.website_head,
        },
        "window": window,
        "sources": sources,
        "evidence": evidence,
        "stories": stories,
        "collection_skips": skipped,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for repo in ("marin", "logbooks", "website"):
        parser.add_argument(f"--{repo}", type=Path, required=True)
        parser.add_argument(f"--{repo}-head", required=True)
        if repo != "website":
            parser.add_argument(f"--{repo}-base", required=True)
    parser.add_argument("--issue-number", type=int, action="append")
    parser.add_argument("--since")
    parser.add_argument("--until")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.issue_number and not (args.since and args.until):
        parser.error("pass --issue-number or a --since/--until window")
    snapshot = collect(args)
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
