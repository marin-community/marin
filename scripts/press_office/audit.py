# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Report where experiment evidence should live without changing its source."""

import argparse
import json
import re
from pathlib import Path

from scripts.press_office.intake import LOGBOOK_ISSUE
from scripts.press_office.public import REPOS, write_json

EXPLORATION = re.compile(
    r"ablat|sweep|paired seeds|tuning|tuned pilots|adaptive grid|hyperparameter|"
    r"compare.*(?:optimizer|exponent)|alternatives",
    re.I,
)
RECORD = re.compile(r"notebook|attempt \d|trial \d|results dump|scratch branch|rejected alternatives|decision log", re.I)
MAINTAINED = re.compile(
    r"(?:freeze|pinned).*benchmark workload|operator.*launcher|launcher.*(?:driver|flags)|maintained.*recipe",
    re.I | re.S,
)
VALIDATION = re.compile(r"compatibility test|smoke test", re.I)
INCIDENT = re.compile(r"\b(?:incident|outage|regression bug|bug report)\b", re.I)
MARIN_ISSUE = re.compile(r"https://github.com/marin-community/marin/(?:issues|pull)/(\d+)$")


def audit(snapshot: dict) -> dict:
    if snapshot["schema"] != 1 or len(snapshot["sources"]) > 100:
        raise ValueError("unsupported or oversized snapshot")
    rows = []
    marin_sources = [source for source in snapshot["sources"] if source["repo"] == REPOS[0]]
    by_number = {
        source["url"].rsplit("/", 1)[-1]: source for source in marin_sources if source["kind"] in ("issue", "pull")
    }
    for source in marin_sources:
        primary = source.get("body", source["text"].split("\n\n[https://github.com/", 1)[0])
        text = source["title"] + "\n" + primary
        related = [source]
        for url in source.get("links", []):
            match = MARIN_ISSUE.fullmatch(url)
            if match and match[1] in by_number:
                related.append(by_number[match[1]])
        direct = {url for url in source.get("links", []) if LOGBOOK_ISSUE.fullmatch(url)}
        logbooks = sorted(
            direct or {url for record in related for url in record.get("links", []) if LOGBOOK_ISSUE.fullmatch(url)}
        )
        disposition, confidence = "keep", "medium"
        reason = "No strong evidence that this is an iterative research record."
        destination = "Marin: retain the current permalink"
        if logbooks:
            disposition, confidence = "link", "high"
            reason = "Preserve the Marin coordination or contribution record and continue research in Logbooks."
            destination = ", ".join(logbooks)
        elif (
            MAINTAINED.search(text)
            or INCIDENT.search(text)
            or (VALIDATION.search(text) and not EXPLORATION.search(text))
        ):
            confidence = "high"
            reason = "A reusable runner, maintained recipe, one-off validation, or ordinary incident belongs in Marin."
        elif source["kind"] == "pull":
            reason = "Keep the contribution PR and separate maintained code from historical trial records."
            if EXPLORATION.search(text):
                disposition = "link"
                reason = "Keep the code PR and link a Logbooks issue for the exploratory sweep and notebook."
                destination = "marin-community/marin-logbooks: coordinating issue and Marin-derived research branch"
        elif EXPLORATION.search(text) or (source["kind"] == "file" and len(RECORD.findall(text)) >= 2):
            disposition = "route"
            reason = "Review moving iterative comparisons, design alternatives, or dense trial evidence to Logbooks."
            destination = "marin-community/marin-logbooks: task issue, research branch, and notebook"
        rows.append(
            {
                "source_id": source["id"],
                "source": source["url"],
                "revision": source["revision"],
                "disposition": disposition,
                "reason": reason,
                "alternate_destination": destination,
                "confidence": confidence,
                "existing_logbooks": logbooks,
            }
        )
    return {
        "schema": 1,
        "mode": "report-only",
        "input_revision": snapshot["revision"],
        "window": snapshot["window"],
        "recommendations": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(json.loads(args.snapshot.read_text()))
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
