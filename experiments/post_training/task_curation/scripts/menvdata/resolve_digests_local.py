# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve MEnvData-SWE tag digests from Docker Hub's public tag API.

Docker Hub does not resolve from a Marin in-region pod, so this one metadata pass runs where it
does. It reads the committed cohort's candidate ids, the row-to-image mapping an in-region job
printed, and the existing lock; it asks `hub.docker.com/v2/repositories/<repo>/tags/<tag>` for each
missing manifest digest. It never reads dataset content, never writes object storage and never runs
a container.

A reference the registry does not publish is recorded under `missing`, because the row has no
environment. A reference that stays unreadable after every retry is recorded under `unresolved` and
the pass exits nonzero: a transient failure must not become a permanent exclusion.
"""

import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parents[1]
COHORT = HERE / "datasets" / "menvdata_swe_cohort.json"
LOCK = HERE / "datasets" / "menvdata_swe_images.json"
USER_AGENT = "marin-atlas-menvdata-digest-lock"
REQUESTS_PER_SECOND = 2.5
WORKERS = 4
INSTANCE = re.compile(r"^(?P<owner>.+?)__(?P<name>.+?)-(?P<pr>\d+)$")
_PACE_LOCK = threading.Lock()
_NEXT_ALLOWED = [0.0]


def _pace() -> None:
    with _PACE_LOCK:
        now = time.monotonic()
        if now < _NEXT_ALLOWED[0]:
            time.sleep(_NEXT_ALLOWED[0] - now)
        _NEXT_ALLOWED[0] = max(now, _NEXT_ALLOWED[0]) + 1.0 / REQUESTS_PER_SECOND


def load_names(path: Path) -> dict[str, str]:
    """Instance id to the image reference the pinned row declares."""
    names: dict[str, str] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "IMAGE":
            names[parts[1]] = parts[2] if "/" in parts[2] else f"mcatwj/{parts[2]}"
    return names


def digest(reference: str) -> tuple[str, str]:
    """The manifest digest, or `(status, reference)` saying why it is unavailable."""
    repository, tag = reference.rsplit(":", 1)
    url = f"https://hub.docker.com/v2/repositories/{repository}/tags/{tag}"
    delay = 2.0
    for _ in range(5):
        try:
            response = requests.get(url, timeout=60, headers={"User-Agent": USER_AGENT})
        except requests.RequestException as error:
            print("RETRY", reference, type(error).__name__, flush=True)
            time.sleep(delay)
            delay *= 2
            continue
        if response.status_code == 200:
            value = response.json().get("digest")
            if isinstance(value, str) and value.startswith("sha256:"):
                return value, reference
            print("NO_DIGEST", reference, flush=True)
            return "unresolved", reference
        if response.status_code == 404:
            return "missing", reference
        print("RETRY_STATUS", reference, response.status_code, flush=True)
        time.sleep(delay)
        delay *= 2
    return "unresolved", reference


def main() -> None:
    names = load_names(Path(sys.argv[1]))
    cohort = json.loads(COHORT.read_text())
    lock = json.loads(LOCK.read_text())
    images: dict[str, str] = dict(lock.get("images", {}))
    missing: set[str] = set(lock.get("missing", []))
    unresolved: set[str] = set(lock.get("unresolved", []))
    excluded = set(cohort["banned_instance_ids"]) | set(cohort["overlap_instance_ids"])
    wanted: list[tuple[str, str]] = []
    for ids in cohort["candidate_instance_ids"].values():
        for instance in ids:
            reference = names.get(instance)
            if instance in excluded or reference is None:
                continue
            if reference not in images and reference not in missing:
                wanted.append((instance, reference))
    print("WANTED", len(wanted), "already locked", len(images), flush=True)

    def resolve(item: tuple[str, str]) -> tuple[str, tuple[str, str]]:
        _pace()
        return digest(item[1])[0], item

    def write_lock() -> None:
        LOCK.write_text(
            json.dumps(
                {
                    **lock,
                    "images": dict(sorted(images.items())),
                    "missing": sorted(missing),
                    "unresolved": sorted(unresolved),
                },
                indent=1,
                sort_keys=True,
            )
            + "\n"
        )

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(resolve, item) for item in wanted]
        for done, future in enumerate(as_completed(futures), start=1):
            outcome, (_, reference) = future.result()
            if outcome == "missing":
                missing.add(reference)
            elif outcome == "unresolved":
                unresolved.add(reference)
            else:
                images[reference] = outcome
            if done % 100 == 0:
                print("PROGRESS", done, len(wanted), len(images), flush=True)
                write_lock()
    write_lock()
    print("LOCKED", len(images), "MISSING", len(missing), "UNRESOLVED", len(unresolved), flush=True)
    if unresolved:
        print("UNRESOLVED_REFS", json.dumps(sorted(unresolved)), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    sys.exit(main())
