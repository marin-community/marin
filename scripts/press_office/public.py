# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Bounded public reads and local report persistence."""

import hashlib
import json
import os
import re
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

REPOS = ("marin-community/marin", "marin-community/marin-logbooks", "marin-community/marin-community.github.io")
EXPERIMENT_LABEL = "experiment"
SNAPSHOT_SCHEMA = 1
MAX_INPUTS = 100
URL_RE = re.compile(r"https?://[^\s<>\])\"']+")
PIN_RE = re.compile(r"/blob/[0-9a-f]{40}/")
LOGBOOK_ISSUE = re.compile(r"https://github.com/marin-community/marin-logbooks/issues/(\d+)$")
MARIN_ISSUE = re.compile(r"https://github.com/marin-community/marin/issues/(\d+)$")
MAX_BYTES = 1_500_000


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def allowed_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443):
            return False
    except ValueError:
        return False
    if parsed.query:
        return False
    if parsed.hostname == "marin.community":
        return parsed.path.startswith(("/research-notes/", "/blog/"))
    if parsed.hostname != "github.com":
        return False
    return any(parsed.path.startswith(f"/{repo}/") for repo in REPOS)


def links(text: str) -> list[str]:
    return sorted({url.rstrip(".,;") for url in URL_RE.findall(text) if allowed_url(url.rstrip(".,;"))})


def sanitize(text: str) -> str:
    """Omit restricted pointers without fetching them."""
    text = re.sub(r"(?:s3|gs)://[^\s<>]+", "[nonpublic pointer omitted]", text)
    return URL_RE.sub(
        lambda match: match[0] if allowed_url(match[0].rstrip(".,;")) else "[unverified pointer omitted]", text
    )


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("redirect refused")


class PublicGitHub:
    """Unauthenticated GETs to fixed public repositories, with a per-run budget."""

    def __init__(self, budget: int = 55):
        self.remaining = budget
        self.cache: dict[str, object] = {}
        self.opener = urllib.request.build_opener(NoRedirect())

    def get(self, repo: str, path: str):
        if repo not in REPOS or ".." in path or path.startswith("/"):
            raise ValueError("repository/path outside allowlist")
        url = f"https://api.github.com/repos/{repo}" + (f"/{path}" if path else "")
        if url in self.cache:
            return self.cache[url]
        self.remaining -= 1
        if self.remaining < 0:
            raise ValueError("public API budget exhausted; narrow the window")
        request = urllib.request.Request(
            url, headers={"Accept": "application/vnd.github+json", "User-Agent": "Marin-Press-Office-shadow"}
        )
        with self.opener.open(request, timeout=20) as response:
            raw = response.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("public response exceeds byte budget")
            value = json.loads(raw)
        self.cache[url] = value
        return value

    def verify(self, repo: str):
        metadata = self.get(repo, "")
        if metadata["private"] or metadata["full_name"] != repo:
            raise ValueError("only verified public repositories are accepted")


def write_json(path: Path, value: object):
    """Durably replace a private local JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
