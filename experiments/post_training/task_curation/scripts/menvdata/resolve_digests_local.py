# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve MEnvData-SWE tag digests from Docker Hub's public tag API.

Docker Hub does not resolve from a Marin in-region pod, so this one metadata pass runs where it does.
It reads only the committed cohort's instance ids, derives each row's image tag, and asks
`hub.docker.com/v2/repositories/<repo>/tags/<tag>` for the manifest digest. It never reads dataset
content, never writes object storage and never runs a container. Re-running it is incremental: refs
already in the lock are kept.
"""

import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
COHORT = HERE.parents[1] / "datasets" / "menvdata_swe_cohort.json"
LOCK = HERE.parents[1] / "datasets" / "menvdata_swe_images.json"
LANGUAGE_SLUGS = {
    "C": "c",
    "C++": "cpp",
    "Go": "go",
    "Java": "java",
    "JavaScript": "javascript",
    "PHP": "php",
    "Python": "python",
    "Ruby": "ruby",
    "Rust": "rust",
    "TypeScript": "typescript",
}
REGISTRY = "registry-1.docker.io"
USER_AGENT = "marin-atlas-menvdata-digest-lock"
REQUESTS_PER_SECOND = 2.5
WORKERS = 4
_PACE_LOCK = threading.Lock()
_NEXT_ALLOWED = [0.0]


def _pace() -> None:
    with _PACE_LOCK:
        now = time.monotonic()
        if now < _NEXT_ALLOWED[0]:
            time.sleep(_NEXT_ALLOWED[0] - now)
        _NEXT_ALLOWED[0] = max(now, _NEXT_ALLOWED[0]) + 1.0 / REQUESTS_PER_SECOND
INSTANCE = re.compile(r"^(?P<owner>.+?)__(?P<name>.+?)-(?P<pr>\d+)$")


def load_names(path: Path) -> dict[str, str]:
    """Instance id to the image name the pinned row itself declares."""
    names: dict[str, str] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "IMAGE":
            names[parts[1]] = parts[2]
    return names


def image_reference(instance: str, language: str, names: dict[str, str]) -> str | None:
    declared = names.get(instance)
    if declared is not None:
        return declared if "/" in declared else f"mcatwj/{declared}"
    match = INSTANCE.match(instance)
    if match is None:
        return None
    tag = f"{match.group('owner')}-{match.group('name')}-pr-{match.group('pr')}".lower()
    return f"mcatwj/swe-images-{LANGUAGE_SLUGS[language]}:{tag}"


def digest(reference: str) -> str | None:
    repository, tag = reference.rsplit(":", 1)
    url = f"https://hub.docker.com/v2/repositories/{repository}/tags/{tag}"
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=60, headers={"User-Agent": USER_AGENT})
            if response.status_code == 200:
                value = response.json().get("digest")
                return value if isinstance(value, str) and value.startswith("sha256:") else None
            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            print("STATUS", reference, response.status_code, flush=True)
            return None
        except requests.RequestException as error:
            print("RETRY", reference, type(error).__name__, flush=True)
            time.sleep(2.0 * (attempt + 1))
    return None


def main() -> None:
    names = load_names(Path(sys.argv[1]))
    cohort = json.loads(COHORT.read_text())
    lock = json.loads(LOCK.read_text())
    images: dict[str, str] = dict(lock["images"])
    excluded = set(cohort["banned_instance_ids"]) | set(cohort["overlap_instance_ids"])
    wanted: list[str] = []
    for language, ids in cohort["candidate_instance_ids"].items():
        for instance in ids:
            if instance in excluded:
                continue
            reference = image_reference(instance, language, names)
            if reference is None:
                print("SKIP_UNPARSEABLE", instance, flush=True)
                continue
            if reference not in images:
                wanted.append(reference)
    print("WANTED", len(wanted), "already locked", len(images), flush=True)
    missing: list[str] = list(lock.get("missing", []))
    def resolve(reference: str) -> tuple[str, str | None]:
        _pace()
        return reference, digest(reference)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(resolve, reference) for reference in wanted]
        for done, future in enumerate(as_completed(futures), start=1):
            reference, value = future.result()
            if value is not None:
                images[reference] = value
            elif reference not in missing:
                missing.append(reference)
            if done % 100 != 0:
                continue
            print("PROGRESS", done, len(wanted), len(images), flush=True)
            LOCK.write_text(
                json.dumps(
                    {**lock, "images": dict(sorted(images.items())), "missing": sorted(missing)}, indent=1, sort_keys=True
                )
                + "\n"
            )
            lock["images"] = images
    LOCK.write_text(
        json.dumps({**lock, "images": dict(sorted(images.items())), "missing": sorted(missing)}, indent=1, sort_keys=True)
        + "\n"
    )
    print("LOCKED", len(images), "MISSING", len(missing), flush=True)


if __name__ == "__main__":
    sys.exit(main())
