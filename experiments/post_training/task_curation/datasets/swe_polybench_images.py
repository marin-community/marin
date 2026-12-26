# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record which SWE-PolyBench instances the release publishes an image for, and at which digest.

The release froze one image per instance at ``ghcr.io/timesler/swe-polybench.eval.x86_64.<instance>``
but only uploaded some of them, so a row is runnable only when the registry serves its image
anonymously. Resolving that once, in-region, keeps conversion offline and gives the declaration a
pinned record of the environments it validated.

Run it inside an Iris CPU task with network access and paste its ``instance<TAB>tag<TAB>digest`` lines
into ``swe_polybench_images.json`` (``{"<instance>": {"tag": ..., "digest": ...}}``), which the
declaration reads. Bump the declaration's ``VERSION`` whenever the file changes.

Usage: ``python -m experiments.post_training.task_curation.datasets.swe_polybench_images``
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import pyarrow.csv as pacsv
from huggingface_hub import hf_hub_download
from taskcompendium.importers.harbor.images import resolve_image_digest

REPO = "AmazonScience/SWE-PolyBench"
REVISION = "d56445f9940eae4e9d2974ec66820c2f1d7754e6"
LANGUAGES = ("JavaScript", "TypeScript")
TAGS = ("v1.1", "v1.0", "latest")
"""The tags the release published, newest first."""
MAX_WORKERS = 32


def image_reference(instance_id: str, tag: str) -> str:
    return f"ghcr.io/timesler/swe-polybench.eval.x86_64.{instance_id.lower()}:{tag}"


def resolve(instance_id: str) -> tuple[str, str, str] | None:
    """The first published tag for ``instance_id`` and its manifest digest, or ``None``."""
    for tag in TAGS:
        try:
            return instance_id, tag, resolve_image_digest(image_reference(instance_id, tag))
        except RuntimeError:
            continue
    return None


def main() -> None:
    path = hf_hub_download(repo_id=REPO, filename="test.csv", revision=REVISION, repo_type="dataset")
    table = pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=1 << 25),
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
    )
    rows = [row for row in table.to_pylist() if row["language"] in LANGUAGES]
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        resolved = list(pool.map(resolve, [str(row["instance_id"]) for row in rows]))

    published = {
        instance: (tag, digest) for entry in resolved if entry is not None for instance, tag, digest in (entry,)
    }
    language_of = {str(row["instance_id"]): str(row["language"]) for row in rows}
    repository_of = {str(row["instance_id"]): str(row["repo"]) for row in rows}
    coverage: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    for instance, language in language_of.items():
        totals[language] += 1
        coverage[language] += instance in published
    print(
        json.dumps({"published": len(published), "rows": len(rows), "coverage": dict(coverage), "totals": dict(totals)})
    )
    per_repository: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
    for instance, repository in repository_of.items():
        per_repository[repository][1] += 1
        per_repository[repository][0] += instance in published
    for repository, (hit, total) in sorted(per_repository.items()):
        print(f"{repository}: {hit}/{total}")

    print("--- images ---")
    for instance in sorted(published):
        tag, digest = published[instance]
        print(f"{instance}\t{tag}\t{digest}")


if __name__ == "__main__":
    main()
