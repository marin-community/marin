#!/usr/bin/env python3
"""Probe a declared URL upstream: what it serves today, and whether that is the pinned object."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request

URL = "https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2-1"
DECLARED_SHA256 = "7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=URL)
    parser.add_argument("--declared-sha256", default=DECLARED_SHA256)
    args = parser.parse_args()

    request = urllib.request.Request(args.url, headers={"User-Agent": "atlas-pending-lineage-73/1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        body = response.read()
        print(f"status={response.status}", flush=True)
        print(f"content_type={response.headers.get('Content-Type')}", flush=True)
        print(f"bytes={len(body)}", flush=True)
    digest = hashlib.sha256(body).hexdigest()
    print(f"sha256={digest}", flush=True)
    print(f"declared_sha256={args.declared_sha256}", flush=True)
    print(f"matches_pin={digest == args.declared_sha256}", flush=True)


if __name__ == "__main__":
    main()
