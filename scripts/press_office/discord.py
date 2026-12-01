# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Disabled Discord delivery prototype. The CLI can seed and preview only."""

import argparse
import fcntl
import html
import json
import re
import sqlite3
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from scripts.press_office.public import MAX_BYTES, NoRedirect, digest, write_json

FEED_URL = "https://marin.community/research-notes/feed.xml"


class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data):
        self.parts.append(data)


def plain(value: str) -> str:
    parser = Text()
    parser.feed(value)
    return " ".join(html.unescape(" ".join(parser.parts)).split())


@dataclass(frozen=True)
class Note:
    url: str
    title: str
    description: str


def parse_feed(raw: bytes) -> list[Note]:
    """Accept bounded RSS with unique canonical public Research Note GUIDs."""
    if len(raw) > MAX_BYTES or b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        raise ValueError("unsafe or oversized feed")
    root = ET.fromstring(raw)
    if (
        root.tag != "rss"
        or root.get("version") != "2.0"
        or root.findtext("channel/link") != "https://marin.community/research-notes/"
    ):
        raise ValueError("unexpected public feed")
    notes = []
    urls = set()
    for item in root.findall("channel/item"):
        url = item.findtext("link", "")
        parsed = urllib.parse.urlsplit(url)
        if (
            parsed.scheme != "https"
            or parsed.netloc != "marin.community"
            or not re.fullmatch(r"/research-notes/[a-z0-9-]+/", parsed.path)
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("noncanonical note URL")
        if item.findtext("guid") != url or url in urls:
            raise ValueError("missing, duplicate, or unstable GUID")
        urls.add(url)
        notes.append(Note(url, plain(item.findtext("title", "")), plain(item.findtext("description", ""))))
    if not notes or len(notes) > 500:
        raise ValueError("empty or oversized publication set")
    return notes


def fetch_feed() -> list[Note]:
    opener = urllib.request.build_opener(NoRedirect())
    request = urllib.request.Request(FEED_URL, headers={"User-Agent": "Marin-Research-Notes-preview"})
    with opener.open(request, timeout=20) as response:
        if response.headers.get_content_type() not in ("application/rss+xml", "application/xml", "text/xml"):
            raise ValueError("feed not deployed as XML")
        return parse_feed(response.read(MAX_BYTES + 1))


def payload(note: Note, summaries: dict) -> dict:
    summary = summaries.get(note.url, f"This Research Note examines {note.title.rstrip('.?')[:500]}.")
    return {
        "content": f"**{note.title[:250]}**\n{plain(summary)[:1000]}\n{note.url}",
        "allowed_mentions": {"parse": []},
    }


@contextmanager
def database(path: Path) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    db = sqlite3.connect(path)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("CREATE TABLE IF NOT EXISTS channels (channel TEXT PRIMARY KEY, seeded INTEGER NOT NULL)")
        db.execute(
            "CREATE TABLE IF NOT EXISTS receipts (channel TEXT, url TEXT, status TEXT NOT NULL, "
            "payload_hash TEXT, message_id TEXT, retry_at REAL, PRIMARY KEY(channel,url))"
        )
        db.commit()
        path.chmod(0o600)
        with db:
            yield db
    finally:
        db.close()


@contextmanager
def channel_lock(path: Path, channel: str):
    lock_path = path.with_name(path.name + "." + digest(channel)[:16] + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def seed(path: Path, channel: str, notes: list[Note]):
    """Seed current publication URLs once without sending or resetting receipts."""
    with channel_lock(path, channel), database(path) as db:
        if db.execute("SELECT 1 FROM channels WHERE channel=?", (channel,)).fetchone():
            raise ValueError("channel already seeded")
        db.executemany(
            "INSERT INTO receipts(channel,url,status) VALUES (?,?,'seeded')", [(channel, note.url) for note in notes]
        )
        db.execute("INSERT INTO channels VALUES (?,1)", (channel,))


def manifest(path: Path, channel: str, notes: list[Note], summaries: dict, source: str) -> dict:
    with database(path) as db:
        seeded = bool(db.execute("SELECT 1 FROM channels WHERE channel=?", (channel,)).fetchone())
        receipts = dict(db.execute("SELECT url,status FROM receipts WHERE channel=?", (channel,)))
    return {
        "enabled": False,
        "source": source,
        "channel": channel,
        "seeded": seeded,
        "endpoint": "POST https://discord.com/api/webhooks/{id}/{secret}?wait=true",
        "posts": [{"guid": note.url, "payload": payload(note, summaries)} for note in notes if note.url not in receipts],
        "receipts": receipts,
        "warning": "Delivery requires a deployed feed, opted-in channel, secret-store webhook and reviewed transport.",
    }


@dataclass(frozen=True)
class Response:
    status: int
    message_id: str = ""
    retry_after: float = 0


def deliver(
    path: Path, channel: str, notes: list[Note], summaries: dict, send: Callable[[dict], Response], now: float
) -> list[dict]:
    """Exercise receipt transitions with an injected transport. No live transport is provided."""
    outcomes = []
    with channel_lock(path, channel), database(path) as db:
        if not db.execute("SELECT 1 FROM channels WHERE channel=?", (channel,)).fetchone():
            raise ValueError("seed the deployed publication set before delivery")
        db.execute("UPDATE receipts SET status='uncertain' WHERE channel=? AND status='pending'", (channel,))
        db.commit()
        if db.execute(
            "SELECT 1 FROM receipts WHERE channel=? AND status IN ('uncertain','blocked')", (channel,)
        ).fetchone():
            return [{"status": "stopped: reconcile channel receipts"}]
        retry_at = db.execute(
            "SELECT MAX(retry_at) FROM receipts WHERE channel=? AND status='retry'", (channel,)
        ).fetchone()[0]
        if retry_at is not None and retry_at > now:
            return []
        for note in notes:
            old = db.execute("SELECT status FROM receipts WHERE channel=? AND url=?", (channel, note.url)).fetchone()
            if old and old[0] in ("sent", "seeded"):
                continue
            if len(outcomes) >= 10:
                break
            body = payload(note, summaries)
            db.execute(
                "INSERT INTO receipts(channel,url,status,payload_hash) VALUES (?,?,'pending',?) "
                "ON CONFLICT(channel,url) DO UPDATE SET status='pending',payload_hash=excluded.payload_hash",
                (channel, note.url, digest(body)),
            )
            db.commit()
            try:
                response = send(body)
            except OSError:
                response = Response(0)
            retry_at = None
            if 200 <= response.status < 300 and response.message_id:
                status = "sent"
            elif response.status == 429 and response.retry_after > 0:
                status, retry_at = "retry", now + response.retry_after
            elif response.status in (400, 401, 403, 404):
                status = "blocked"
            else:
                status = "uncertain"
            db.execute(
                "UPDATE receipts SET status=?,message_id=?,retry_at=? WHERE channel=? AND url=?",
                (status, response.message_id or None, retry_at, channel, note.url),
            )
            db.commit()
            outcomes.append(
                {
                    "url": note.url,
                    "status": status,
                    "message_id": response.message_id or None,
                    "retry_at": retry_at,
                }
            )
            if status != "sent":
                break
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--feed-file", type=Path)
    source.add_argument("--fetch-public-feed", action="store_true")
    parser.add_argument("--channel", required=True)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--summaries", type=Path)
    parser.add_argument("--seed", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    notes = parse_feed(args.feed_file.read_bytes()) if args.feed_file else fetch_feed()
    summaries = json.loads(args.summaries.read_text()) if args.summaries else {}
    if args.seed:
        seed(args.ledger, args.channel, notes)
    result = manifest(
        args.ledger, args.channel, notes, summaries, "local-build-not-deployed" if args.feed_file else FEED_URL
    )
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
