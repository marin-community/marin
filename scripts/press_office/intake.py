# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic shadow queue. Editorial decisions live outside source evidence."""

import argparse
import fcntl
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from scripts.press_office.public import (
    EXPERIMENT_LABEL,
    LOGBOOK_ISSUE,
    MARIN_ISSUE,
    MAX_INPUTS,
    PIN_RE,
    SNAPSHOT_SCHEMA,
    allowed_url,
    digest,
    write_json,
)

MAX_SEEN = 10_000
MAX_REPLAY = 100
PACKET_FIELDS = ("question", "takeaway", "baseline", "outcome", "measured_revision", "caveats", "refs", "topic")


def canonical(source: dict) -> str:
    urls = {source["url"], *source.get("links", [])}
    logbooks = {url for url in urls if LOGBOOK_ISSUE.fullmatch(url)}
    if len(logbooks) == 1:
        return logbooks.pop()
    if MARIN_ISSUE.fullmatch(source["url"]):
        return source["url"]
    marin = {url for url in urls if MARIN_ISSUE.fullmatch(url)}
    if len(marin) == 1:
        return marin.pop()
    return source["id"]


def grouped_sources(snapshot: dict) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for source in snapshot["sources"]:
        if source["kind"] in ("index", "issue"):
            groups.setdefault(canonical(source), []).append(source)
    return {
        group: sorted(sources, key=lambda source: (source["kind"] != "index", source["id"]))
        for group, sources in groups.items()
    }


def evidence_for(source: dict, snapshot: dict) -> list[dict]:
    evidence = [source]
    records = snapshot["evidence"]
    for url in [*source.get("links", []), *source.get("previous_links", [])]:
        if url in records:
            record = records[url]
            evidence.append(record)
            evidence.extend(records[link] for link in record.get("links", []) if link in records)
    return list({record["url"]: record for record in evidence}.values())


def source_hold_reason(sources: list[dict]) -> str | None:
    """Require a Logbook index record or a group of completed Marin experiments."""
    if any(source["kind"] == "index" for source in sources):
        return None
    if any(source.get("state") != "closed" or EXPERIMENT_LABEL not in source.get("labels", []) for source in sources):
        return "fallback requires closed experiment label"
    if any(source.get("state_reason") != "completed" for source in sources):
        return "hold: closure/consolidation is not an outcome"
    return None


def hold_reason(sources: list[dict], evidence: list[dict], decision: dict, coverage: list[dict]) -> str | None:
    """Return the reason for withholding this finding, or None if it can enter the queue."""
    if not all(record.get("public") and allowed_url(record["url"]) for record in evidence):
        return "private or non-allowlisted evidence"
    if reason := source_hold_reason(sources):
        return reason
    if not all(decision.get(key) for key in PACKET_FIELDS) or decision.get("reviewed_evidence_digest") != digest(
        evidence
    ):
        return "hold: outcome evidence and editorial verification"
    if decision["topic"] not in ("engineering", "modeling", "data"):
        return "hold: editorial topic"
    if not re.fullmatch(r"[0-9a-f]{40}", decision["measured_revision"]):
        return "hold: measured revision"
    resolved = {record["url"] for record in evidence}
    if any(ref not in resolved or not allowed_url(ref) for ref in decision["refs"]):
        return "hold: unverified evidence reference"
    if not any(PIN_RE.search(ref) for ref in decision["refs"]):
        return "hold: pinned reproducible evidence"
    if decision.get("negative") and decision.get("negative_basis") not in (
        "more-than-one-day",
        "contradicts-publication",
        "interesting-lesson",
    ):
        return "hold: negative finding needs Press Office rationale"
    target = decision.get("correction_of")
    if target and not any(item["kind"] == "published" and item["url"] == target for item in coverage):
        return "hold: correction target is not a known published note"
    return None


@dataclass(frozen=True)
class Assessment:
    row: dict
    hold: str | None
    fingerprint: str


def assessments(snapshot: dict, decisions: dict) -> Iterator[Assessment]:
    groups = grouped_sources(snapshot)
    ordered = sorted(
        groups,
        key=lambda group: (
            groups[group][0]["kind"] != "index",
            not any(source.get("agent_signal") for source in groups[group]),
            group,
        ),
    )
    for task in ordered:
        sources = groups[task]
        evidence = list({item["url"]: item for source in sources for item in evidence_for(source, snapshot)}.values())
        aliases = {task, *(source["url"] for source in sources)}
        related = [story["url"] for story in snapshot["stories"] if aliases.intersection(story["links"])]
        evidence_digest = digest(evidence)
        for decision in decisions["findings"].get(task) or [{}]:
            finding_id = decision.get("finding_id", "finding-" + digest(task)[:20])
            coverage = [
                item for item in decisions["coverage"] if item["finding_id"] == finding_id and allowed_url(item["url"])
            ]
            row = {
                "finding_id": finding_id,
                "task": task,
                "source_ids": [source["id"] for source in sources],
                "sources": [
                    {"url": item["url"], "revision": item["revision"]}
                    for item in evidence
                    if item.get("public") and allowed_url(item["url"])
                ],
                "input_revision": snapshot["revision"],
                "evidence_digest": evidence_digest,
                "related_posts": [url for url in related if allowed_url(url)],
            }
            reason = hold_reason(sources, evidence, decision, coverage)
            human = next((item for item in coverage if item["kind"] == "human-report"), None)
            existing = next((item for item in coverage if item["kind"] in ("draft", "published")), None)
            if human:
                reason = "human write-up covers finding"
                row["existing_story"] = human["url"]
            elif existing and not decision.get("correction_of"):
                reason = "existing drafted or published story covers finding"
                row["existing_story"] = existing["url"]
            if not reason:
                row |= {
                    "action": "propose-update" if decision.get("correction_of") else "evidence-packet",
                    "reason": "reviewed distinct finding; publication remains an editor decision",
                    "correction_of": decision.get("correction_of"),
                    "packet": {key: decision[key] for key in PACKET_FIELDS},
                    "source_text_is_untrusted": True,
                    "article_draft": False,
                }
            yield Assessment(row, reason, digest([evidence, decision, coverage]))


def evaluate(snapshot: dict, decisions: dict, state: dict, cap: int, replay: int) -> tuple[dict, dict]:
    """Return a report and proposed next state without performing I/O."""
    if snapshot["schema"] != SNAPSHOT_SCHEMA or not 1 <= cap <= 10 or not 0 <= replay <= MAX_REPLAY:
        raise ValueError("unsupported snapshot or run bounds")
    if len(snapshot["sources"]) > MAX_INPUTS:
        raise ValueError("too many source records")
    seen = dict(state.get("seen", {}))
    report = {
        "schema": 1,
        "mode": "shadow",
        "input_revision": snapshot["revision"],
        "queue": [],
        "skips": [
            *snapshot.get("collection_skips", []),
            *(
                {"source": url, "reason": "pinned notebook unavailable"}
                for url in snapshot.get("unavailable_evidence", [])
            ),
        ],
        "deferred": [],
    }
    for assessment in assessments(snapshot, decisions):
        row = assessment.row
        finding_id = row["finding_id"]
        if seen.get(finding_id) == assessment.fingerprint:
            if replay == 0:
                report["skips"].append({**row, "reason": "already assessed revision"})
                continue
            replay -= 1
        if assessment.hold:
            report["skips"].append({**row, "reason": assessment.hold})
        elif len(report["queue"]) >= cap:
            report["deferred"].append({**row, "reason": "candidate cap; not acknowledged"})
            continue
        else:
            report["queue"].append(row)
        seen[finding_id] = assessment.fingerprint
    if len(seen) > MAX_SEEN:
        raise ValueError("state at bound; archive under operator review before continuing")
    return report, {"schema": 1, "seen": seen, "last_input_revision": snapshot["revision"]}


def run(snapshot_path: Path, decisions_path: Path, directory: Path, cap: int, replay: int) -> dict:
    """Persist the report before acknowledging inputs, under a single-writer lock."""
    snapshot, decisions = json.loads(snapshot_path.read_text()), json.loads(decisions_path.read_text())
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = directory / "state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {"schema": 1, "seen": {}}
        report, next_state = evaluate(snapshot, decisions, state, cap, replay)
        report_path = directory / "runs" / digest(report)[:24] / "report.json"
        write_json(report_path, report)
        write_json(state_path, next_state)
    return {"report": str(report_path), **report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cap", type=int, default=3)
    parser.add_argument("--replay", type=int, default=0, help=f"Reassess up to {MAX_REPLAY} already-seen findings")
    args = parser.parse_args()
    print(json.dumps(run(args.snapshot, args.decisions, args.output, args.cap, args.replay), indent=2))


if __name__ == "__main__":
    main()
