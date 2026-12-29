# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess

import pytest

from scripts.ops import reviewer_candidates


def person(login, kind="User"):
    return {"login": login, "__typename": kind}


def review(login, *, kind="User", body="", inline=None):
    comments = [{"body": inline}] if inline else []
    return {"state": "COMMENTED", "body": body, "author": person(login, kind), "comments": {"nodes": comments}}


def prior_pull(number, author, *reviews):
    return {"number": number, "author": author, "reviews": {"nodes": list(reviews)}}


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        # The new file adds nobody, because an existing file already has candidates.
        (["lib/a.py", "lib/new/created_here.py"], [("expert", [2], [1], 2), ("rjpower", [], [1], 0)]),
        (["lib/new/created_here.py"], [("neighbor", [], [3], 1), ("rjpower", [], [3], 0)]),
        # Only the author and a fallback know this file, so its directory supplies the candidate.
        (["solo/mine.py"], [("colleague", [5], [], 0), ("rjpower", [], [6], 0)]),
    ],
)
def test_candidates_are_eligible_humans_with_history_near_the_changed_code(tmp_path, monkeypatch, changed, expected):
    monkeypatch.chdir(tmp_path)
    run = subprocess.run

    def git(*args):
        run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], check=True, capture_output=True)

    git("init", "-b", "main")
    for number, path in [
        (1, "lib/a.py"),
        (2, "lib/a.py"),
        (3, "lib/new/b.py"),
        (4, "docs/other.md"),
        (5, "solo/theirs.py"),
        (6, "solo/mine.py"),
    ]:
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(str(number))
        git("add", ".")
        git("commit", "-m", f"Change something (#{number})")

    pulls = {
        1: prior_pull(
            1, person("author"), review("expert"), review("rjpower"), review("expert-agent"), review("app", kind="Bot")
        ),
        2: prior_pull(2, person("expert"), review("outsider"), review("agent-user", inline="🤖 nit")),
        3: prior_pull(3, None, review("neighbor", body="Looks right"), review("rjpower")),
        4: prior_pull(4, person("unrelated")),
        5: prior_pull(5, person("colleague")),
        6: prior_pull(6, person("author"), review("rjpower")),
    }

    def fake_run(command, **kwargs):
        if command[0] == "git":
            return run(command, **kwargs)
        endpoint = command[2]
        if endpoint == "graphql":
            query = command[-1]
            found = {f"p{n}": pull for n, pull in pulls.items() if f"pullRequest(number: {n})" in query}
            output = json.dumps({"data": {"repository": found}})
        elif endpoint.endswith("/permission"):
            output = "read" if "/outsider/" in endpoint else "write"
        elif "/files" in endpoint:
            output = "\n".join(json.dumps({"path": path}) for path in changed)
        elif "state=open" in endpoint:
            output = '["expert", "neighbor"]\n["expert"]\n[]'
        else:
            output = "Author"
        return subprocess.CompletedProcess(command, 0, output)

    monkeypatch.setattr(subprocess, "run", fake_run)

    found = reviewer_candidates.reviewer_candidates(99, "main")
    assert [(c.login, c.authored, c.reviewed, c.open_requests) for c in found] == expected
