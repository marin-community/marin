# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage one SmolDataEnvs task's data files from its public Hugging Face bucket.

Runs as the task's setup command, before the agent starts, and mirrors the release's own
``pull_bucket.py`` hook: list the row's bucket prefix, then copy every file into
``/home/user/input`` under its bare name, which is the layout the row's instruction names.
"""

import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

TREE_URL = "https://huggingface.co/api/buckets/{bucket}/tree/{prefix}?recursive=true"
RESOLVE_URL = "https://huggingface.co/buckets/{bucket}/resolve/{path}"
DESTINATION = Path("/home/user/input")
CHUNK_BYTES = 1 << 20


def open_url(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "marin-smoldata-setup"})
    return urllib.request.urlopen(request, timeout=180)


def bucket_tree(bucket: str, prefix: str) -> list[dict]:
    entries: list[dict] = []
    cursor = ""
    while True:
        url = TREE_URL.format(bucket=bucket, prefix=urllib.parse.quote(prefix))
        if cursor:
            url += "&cursor=" + urllib.parse.quote(cursor)
        with open_url(url) as response:
            entries.extend(json.load(response))
            link = response.headers.get("Link") or ""
        if 'rel="next"' not in link:
            return entries
        cursor = link.split(";")[0].strip("<>").split("cursor=")[-1]


def download(bucket: str, path: str, target: Path) -> None:
    url = RESOLVE_URL.format(bucket=bucket, path=urllib.parse.quote(path))
    with open_url(url) as response, target.open("wb") as writer:
        while chunk := response.read(CHUNK_BYTES):
            writer.write(chunk)


def main() -> int:
    bucket = os.environ["HF_BUCKET"]
    prefix = os.environ["BUCKET_PREFIX"].rstrip("/") + "/"
    DESTINATION.mkdir(parents=True, exist_ok=True)
    files = [entry for entry in bucket_tree(bucket, prefix) if entry.get("type") == "file"]
    if not files:
        print(f"no files at hf://buckets/{bucket}/{prefix}", file=sys.stderr)
        return 2
    for entry in files:
        name = Path(str(entry["path"])).name
        target = DESTINATION / name
        if target.is_file() and target.stat().st_size == (entry.get("size") or -1):
            continue
        download(bucket, str(entry["path"]), target)
        if target.stat().st_size != (entry.get("size") or target.stat().st_size):
            print(f"{name} downloaded {target.stat().st_size} of {entry.get('size')} bytes", file=sys.stderr)
            return 3
    print(f"staged {len(files)} file(s) from hf://buckets/{bucket}/{prefix} into {DESTINATION}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
