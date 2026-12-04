# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Discover and assess new editorial candidates in a scheduled Loom round."""

import argparse
import json
import os
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

from scripts.press_office.collect import Collection, IssueWindow, collect, git, verify_origin
from scripts.press_office.editorial import candidates, prompt_for, recommendations
from scripts.press_office.public import REPOS, PublicGitHub

MAIN = "refs/remotes/origin/main"
MAX_LOGBOOK_COMMITS = 8
MAX_ISSUE_WINDOW_HOURS = 24
INITIAL_LOOKBACK = timedelta(days=1)
RECENT_PROPOSALS = 24


def refresh(root: Path, repo: str) -> str:
    """Fetch a fast-forward public main into a local read-only-source mirror."""
    verify_origin(root, repo)
    git(root, "fetch", "--no-tags", "--no-recurse-submodules", "origin", f"refs/heads/main:{MAIN}")
    return git(root, "rev-parse", MAIN).strip()


def review_round(config: dict, now: datetime, client: PublicGitHub, judge: Callable[[str], str | None]) -> dict:
    """Discover an input batch and advance the cursor after a successful judgment."""
    params, state = config["params"], config.get("state") or {}
    commit_limit = params.get("max_logbook_commits", MAX_LOGBOOK_COMMITS)
    window_hours = params.get("issue_window_hours", MAX_ISSUE_WINDOW_HOURS)
    if not 1 <= commit_limit <= MAX_LOGBOOK_COMMITS or not 1 <= window_hours <= MAX_ISSUE_WINDOW_HOURS:
        raise ValueError("watch batch limits exceed the Press Office input bounds")
    logbooks, website = Path(params["logbooks"]), Path(params["website"])
    logbooks_tip = refresh(logbooks, REPOS[1])
    website_tip = refresh(website, REPOS[2])

    start = datetime.fromisoformat(state["issues_through"]) if "issues_through" in state else now - INITIAL_LOOKBACK
    end = min(start + timedelta(hours=window_hours), now)
    window = IssueWindow(start, end) if start < end else None
    base = state.get("logbooks_head")
    if base is None:
        before = (now - INITIAL_LOOKBACK).isoformat()
        base = git(logbooks, "rev-list", "--first-parent", "-1", f"--before={before}", logbooks_tip).strip()
        if not base:
            base = git(logbooks, "rev-list", "--first-parent", "--max-parents=0", logbooks_tip).strip()
    commits = git(logbooks, "rev-list", "--first-parent", "--reverse", f"{base}..{logbooks_tip}").splitlines()
    head = commits[:commit_limit][-1] if commits else base
    snapshot = collect(Collection(logbooks, base, head, website, website_tip), client, window=window)
    tasks = candidates(snapshot)
    if config.get("dry_run"):
        return {
            "outcome": "noop",
            "summary": f"Tasks found for editorial review ({len(tasks)}).",
            "actions": [{"would": "evaluate", "note": task} for task in tasks],
        }

    recent = state.get("recent_proposals", [])
    proposals = []
    actions = []
    if tasks:
        published = {story["url"] for story in snapshot["stories"] if story["published_note"]}
        output = judge(prompt_for(tasks, snapshot["stories"], recent))
        review = recommendations(output, tasks, published)
        reviewed = [asdict(item) for item in review.proposals]
        proposals = [item for item in reviewed if item not in recent]
        actions.extend({**item, "note": f"{item['title']} — {item['summary']}"} for item in proposals)
        actions.extend(
            {
                "action": "rejected-recommendation",
                "entry": rejection.entry,
                "reason": rejection.reason,
                "note": f"Entry {rejection.entry} — {rejection.reason}",
            }
            for rejection in review.rejected
        )
    actions.extend(
        {"action": "unavailable-evidence", "note": url, "url": url} for url in snapshot["unavailable_evidence"]
    )
    return {
        "outcome": "ok" if actions else "noop",
        "summary": f"Press Office review ({len(tasks)} tasks, {len(proposals)} proposals).",
        "actions": actions,
        "state": {
            "logbooks_head": head,
            "issues_through": (end if window else start).isoformat(),
            "recent_proposals": (recent + proposals)[-RECENT_PROPOSALS:],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Replay a dry-run configuration locally")
    args = parser.parse_args()
    if os.environ.get("WEAVER_WATCH_MODE") == "register":
        print(json.dumps({"on": []}))
        return
    config = json.loads(args.config.read_text() if args.config else os.environ["WEAVER_WATCH"])
    if config.get("mode") == "register":
        print(json.dumps({"on": []}))
        return
    if args.config and not config.get("dry_run"):
        parser.error("local configuration replay requires dry_run")

    def judge(prompt: str) -> str | None:
        # Loom supplies this client only inside a deployed script watch.
        from weaver_loom import Round  # noqa: PLC0415

        watch = Round(config)
        return watch.client.agent(prompt, model=watch.model, effort=watch.effort)

    now = datetime.now(UTC).replace(microsecond=0)
    print(json.dumps(review_round(config, now, PublicGitHub(), judge)))


if __name__ == "__main__":
    main()
