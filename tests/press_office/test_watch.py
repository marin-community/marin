# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

from scripts.press_office.public import REPOS
from scripts.press_office.watch import review_round

MARIN_ISSUE = f"https://github.com/{REPOS[0]}/issues/101"
RECORD = "index/101-replay.md"
NOTE = "https://marin.community/research-notes/replay/"
NOTEBOOK = f"https://github.com/{REPOS[1]}/blob/{'a' * 40}/logbooks/101-replay/notebook.md"
START = datetime(2026, 11, 30, tzinfo=UTC)
NOW = datetime(2026, 12, 1, tzinfo=UTC)


def git(root: Path, *arguments: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *arguments], text=True).strip()


def commit(root: Path, path: str, text: str) -> str:
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(text)
    git(root, "add", path)
    git(root, "commit", "-qm", path)
    return git(root, "rev-parse", "HEAD")


def public_mirror(root: Path, repo: str) -> tuple[Path, Path]:
    source = root / "upstream"
    source.mkdir(parents=True)
    git(source, "init", "-q", "--initial-branch=main")
    git(source, "config", "user.email", "fixture@marin.example")
    git(source, "config", "user.name", "Fixture")
    commit(source, "README.md", "Fixture repository\n")
    mirror = root / "mirror.git"
    git(root, "clone", "-q", "--bare", str(source), str(mirror))
    url = f"https://github.com/{repo}"
    git(mirror, "remote", "set-url", "origin", url)
    git(mirror, "config", f"url.{source.as_uri()}.insteadOf", url)
    return source, mirror


class PublicIssues:
    def verify(self, repo: str) -> None:
        assert repo in REPOS

    def get(self, repo: str, path: str) -> dict | list[dict]:
        issue = {
            "number": 101,
            "html_url": MARIN_ISSUE,
            "body": "Replay results were recorded in the task index.",
            "title": "Replay",
            "state": "closed",
            "state_reason": "completed",
            "labels": [{"name": "experiment"}],
            "updated_at": "2026-11-30T12:00:00Z",
            "closed_at": "2026-11-30T12:00:00Z",
            "comments": 0,
        }
        if repo == REPOS[1] and path.startswith("contents/logbooks/101-replay/notebook.md?"):
            raise HTTPError(NOTEBOOK, HTTPStatus.NOT_FOUND, "Not Found", None, None)
        assert repo == REPOS[0]
        if path.startswith("issues?"):
            since = datetime.fromisoformat(parse_qs(urlsplit(path).query)["since"][0])
            return [issue] if since < datetime.fromisoformat(issue["updated_at"]) else []
        assert path == "issues/101"
        return issue


def test_round_advances_after_reporting_invalid_entries_and_valid_proposals(tmp_path):
    logbooks, logbooks_mirror = public_mirror(tmp_path / "logbooks", REPOS[1])
    website, website_mirror = public_mirror(tmp_path / "website", REPOS[2])
    original = f"# Replay\n\n[Experiment]({MARIN_ISSUE}) measured 10 ms. [Notebook]({NOTEBOOK}).\n"
    commit(logbooks, RECORD, original)
    base = commit(logbooks, "index/102-mechanical.md", "# Other result\n")
    commit(logbooks, RECORD, original.replace("10 ms", "9 ms") + "The intervention also used less memory.\n")
    head = commit(logbooks, "index/102-mechanical.md", "# Other  result\n\n")
    commit(
        website,
        "_research_notes/replay.md",
        f"---\ntitle: Replay latency\ndate: 2025-01-01\n---\n[Experiment]({MARIN_ISSUE}) measured 10 ms.\n",
    )
    state = {"logbooks_head": base, "issues_through": START.isoformat()}
    config = {"params": {"logbooks": str(logbooks_mirror), "website": str(website_mirror)}, "state": state}

    def editor(prompt: str) -> str:
        data = json.loads(prompt.rsplit("\n\n", 1)[1])
        assert list(data["tasks"]) == [MARIN_ISSUE]
        task = data["tasks"][MARIN_ISSUE]
        assert {item["kind"] for item in task["evidence"]} == {"issue", "index"}
        record = next(item for item in task["evidence"] if item["kind"] == "index")
        assert "10 ms" in record["previous_text"] and "9 ms" in record["text"]
        assert task["related_posts"][0]["url"] == NOTE
        correction = {
            "task": MARIN_ISSUE,
            "action": "update",
            "title": "Correct latency",
            "summary": "The corrected measurement is 9 ms.",
            "refs": [record["url"]],
            "note_url": NOTE,
        }
        return json.dumps(
            [
                dict(correction, note_url=NOTE.replace("replay", "unknown")),
                correction,
                {
                    "task": MARIN_ISSUE,
                    "action": "draft",
                    "title": "Replay reduced memory",
                    "summary": "A separate memory result warrants review.",
                    "refs": [record["url"]],
                    "note_url": None,
                },
            ]
        )

    def unexpected_judge(_prompt: str) -> str:
        pytest.fail("the round has no new input to judge")

    preview = review_round(config | {"dry_run": True}, NOW, PublicIssues(), unexpected_judge)
    assert "state" not in preview and preview["actions"] == [{"would": "evaluate", "note": MARIN_ISSUE}]
    with pytest.raises(json.JSONDecodeError):
        review_round(config, NOW, PublicIssues(), lambda _prompt: "invalid JSON")
    report = review_round(config, NOW, PublicIssues(), editor)
    update, draft, rejected, followup = report["actions"]
    proposals = [update, draft]
    assert [(action["action"], action["note_url"]) for action in proposals] == [
        ("update", NOTE),
        ("draft", None),
    ]
    assert proposals[0]["title"] in proposals[0]["note"]
    assert (rejected["action"], rejected["entry"]) == ("rejected-recommendation", 1)
    assert rejected["reason"]
    assert followup["action"] == "unavailable-evidence" and followup["note"] == NOTEBOOK
    assert report["state"]["logbooks_head"] == head
    assert report["state"]["issues_through"] == NOW.isoformat()
    assert len(report["state"]["recent_proposals"]) == 2
    repeat = review_round(config | {"state": report["state"]}, NOW, PublicIssues(), unexpected_judge)
    assert repeat["actions"] == []


def test_round_can_surface_completed_issue_without_logbook(tmp_path):
    logbooks, logbooks_mirror = public_mirror(tmp_path / "logbooks", REPOS[1])
    _, website_mirror = public_mirror(tmp_path / "website", REPOS[2])
    config = {
        "params": {"logbooks": str(logbooks_mirror), "website": str(website_mirror)},
        "state": {"logbooks_head": git(logbooks, "rev-parse", "HEAD"), "issues_through": START.isoformat()},
    }

    def editor(prompt: str) -> str:
        tasks = json.loads(prompt.rsplit("\n\n", 1)[1])["tasks"]
        assert [item["url"] for item in tasks[MARIN_ISSUE]["evidence"]] == [MARIN_ISSUE]
        recommendation = {
            "task": MARIN_ISSUE,
            "action": "draft",
            "title": "Replay result",
            "summary": "Review the completed experiment's result.",
            "refs": [MARIN_ISSUE],
            "note_url": None,
        }
        return json.dumps([recommendation])

    report = review_round(config, NOW, PublicIssues(), editor)
    assert [(item["action"], item["refs"]) for item in report["actions"]] == [("draft", [MARIN_ISSUE])]
