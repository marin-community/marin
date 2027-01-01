# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record which SWE-PolyBench instances the release publishes an image for, and at which digest.

The release froze one image per instance at ``ghcr.io/timesler/swe-polybench.eval.x86_64.<instance>``
but only uploaded some of them, so a row is runnable only when the registry serves its image
anonymously. Resolving that once, in-region, keeps conversion offline and gives the declaration a
pinned record of the environments it validated.

Run it inside an Iris CPU task with network access and copy the JSON document it prints into
``swe_polybench_images.json``, then bump the declaration's ``VERSION``.

Usage: ``python -m experiments.post_training.task_curation.datasets.swe_polybench_images``
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.importers.harbor.images import resolve_image_digest
from taskcompendium.pipeline.inputs import ConversionContext

from experiments.post_training.task_curation.datasets.swe_polybench import (
    IMAGE_TAGS,
    LANGUAGE_TAG,
    RELEASE_IMAGE,
    REPO,
    REVISION,
    read_release,
)

MAX_WORKERS = 32
UNPUBLISHED = ("manifest unknown", "DENIED", "not found", "unauthorized", "authentication required")
"""Registry answers for an image the release never published; anything else is a real failure."""


@dataclass(frozen=True)
class Published:
    instance: str
    tag: str
    digest: str
    workdir: str


def _image_workdir(reference: str) -> str:
    """The workdir the published image config declares for its repository checkout."""
    config = subprocess.run(
        ("skopeo", "inspect", "--config", f"docker://{reference}"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    workdir = str(json.loads(config).get("config", {}).get("WorkingDir") or "")
    if not workdir:
        raise RuntimeError(f"Published image {reference!r} declares no WorkingDir")
    return workdir


def resolve(instance_id: str) -> Published | None:
    """The first published tag for ``instance_id``, its manifest digest and image workdir, or ``None``."""
    for tag in IMAGE_TAGS:
        repository = RELEASE_IMAGE.format(instance=instance_id.lower())
        reference = f"{repository}:{tag}"
        try:
            digest = resolve_image_digest(reference)
            return Published(instance_id, tag, digest, _image_workdir(f"{repository}@{digest}"))
        except RuntimeError as error:
            if not any(marker in str(error) for marker in UNPUBLISHED):
                raise
    return None


def main() -> None:
    path = hf_hub_download(repo_id=REPO, filename="test.csv", revision=REVISION, repo_type="dataset")
    rows = [
        row
        for row in read_release(StoragePath(path), ConversionContext({}, None))
        if str(row["language"]) in LANGUAGE_TAG
    ]
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        resolved = [entry for entry in pool.map(resolve, [str(row["instance_id"]) for row in rows]) if entry]

    published = {entry.instance: entry for entry in resolved}
    coverage: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    per_repository: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        instance, language = str(row["instance_id"]), LANGUAGE_TAG[str(row["language"])]
        totals[language] += 1
        coverage[language] += instance in published
        per_repository[str(row["repo"])][1] += 1
        per_repository[str(row["repo"])][0] += instance in published
    print(
        json.dumps({"published": len(published), "rows": len(rows), "coverage": dict(coverage), "totals": dict(totals)})
    )
    for repository, (hit, total) in sorted(per_repository.items()):
        print(f"{repository}: {hit}/{total}")

    document = {
        instance: {"tag": entry.tag, "digest": entry.digest, "workdir": entry.workdir}
        for instance, entry in sorted(published.items())
    }
    print("--- json ---")
    print(json.dumps(document, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
