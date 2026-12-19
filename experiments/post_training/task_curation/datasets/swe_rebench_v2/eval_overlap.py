# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the SWE-rebench repository holdouts with `python -m` on this module."""

import json
import re
from collections import defaultdict
from functools import cache
from pathlib import Path
from typing import NamedTuple

import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256

from experiments.datakit.decontam.pinned_references import reference_catalog

HOLDOUT_FILE = Path(__file__).with_name("eval_holdouts.json")
REQUEST_TIMEOUT = 30
REPOSITORY = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)
PR_PACKAGE = re.compile(r"(?P<owner>[\w.-]+)__(?P<repo>[\w.-]+)-\d+", re.ASCII)
PRO_PACKAGE = re.compile(r"instance_(?P<owner>[\w.-]+)__(?P<repo>[\w.-]+)-[0-9a-f]{40}(?:-v(?:nan|[0-9a-f]{40}))?")


class PackageInventory(NamedTuple):
    benchmark: str
    repo: str
    revision: str
    directory: str
    count: int
    pattern: re.Pattern[str]


# Match the complete package inventories pinned by the agentic evaluation catalog, including the
# parent benchmarks of the SWE-bench Pro HARD and SWE-bench Multilingual 100 subsets.
PACKAGE_INVENTORIES = (
    PackageInventory(
        "swe-bench-verified-harbor",
        "laude-institute/harbor-datasets",
        "86723674f04e4209ac479d0fb75d9d9f44b4377e",
        "datasets/swebench-verified",
        500,
        PR_PACKAGE,
    ),
    PackageInventory(
        "swe-bench-multilingual",
        "laude-institute/harbor-datasets",
        "19fb29e2b4d1e24615f620541b1a91461c00f5c5",
        "datasets/swebench_multilingual",
        300,
        PR_PACKAGE,
    ),
    PackageInventory(
        "swe-bench-pro",
        "scaleapi/SWE-bench_Pro-os",
        "66f92766bba642462d4bbe5479e83f91f9211862",
        "v2/tasks",
        642,
        PRO_PACKAGE,
    ),
)
SCIENCE_MANIFEST = (
    "https://huggingface.co/datasets/OpenMOSS-Team/SWE-bench-Science/resolve/"
    "997408298e8e4d09978b1120b95c4540d1a71bcb/manifests/tasks.jsonl"
)


@cache
def benchmarks_by_repository() -> dict[str, tuple[str, ...]]:
    """Read the frozen evaluation inventory without contacting the upstream benchmarks."""
    benchmarks = defaultdict(list)
    for name, inventory in json.loads(HOLDOUT_FILE.read_text()).items():
        for repo in inventory["repositories"]:
            benchmarks[repo].append(name)
    return {repo: tuple(names) for repo, names in benchmarks.items()}


def _inventory(source: str, repositories: list[str], count: int) -> dict:
    if len(repositories) != count or any(REPOSITORY.fullmatch(repo) is None for repo in repositories):
        raise ValueError(f"Unexpected evaluation repository inventory at {source}")
    return {"source": source, "rows": count, "repositories": sorted(set(repo.lower() for repo in repositories))}


def _package_repositories(inventory: PackageInventory) -> dict:
    url = f"https://api.github.com/repos/{inventory.repo}/contents/{inventory.directory}?ref={inventory.revision}"
    response = requests.get(url, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    repositories = []
    for entry in response.json():
        if entry["type"] == "dir":
            match = inventory.pattern.fullmatch(entry["name"])
            if match is None:
                raise ValueError(f"Unrecognized SWE-bench package name: {entry['name']}")
            repositories.append(f"{match['owner']}/{match['repo']}")
    return _inventory(url, repositories, inventory.count)


def main() -> None:
    """Regenerate the checked-in audit from the pinned evaluation inventories."""
    audit = {inventory.benchmark: _package_repositories(inventory) for inventory in PACKAGE_INVENTORIES}
    response = requests.get(SCIENCE_MANIFEST, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    science = []
    for line in response.text.splitlines():
        url = json.loads(line)["repository_url"]
        if not url.startswith("https://github.com/"):
            raise ValueError(f"Unexpected Science repository URL: {url}")
        science.append(url.removeprefix("https://github.com/").rstrip("/").removesuffix(".git"))
    audit["swe-bench-science"] = _inventory(SCIENCE_MANIFEST, science, 119)
    for source in reference_catalog():
        if source.name not in {"swe-bench", "swe-bench-lite", "swe-bench-verified"}:
            continue
        path = hf_hub_download(
            source.repository, source.file.path, revision=source.revision, repo_type="dataset", token=False
        )
        if file_sha256(StoragePath(path)) != source.file.sha256:
            raise ValueError(f"Unexpected SWE-bench evaluation shard: {source.name}")
        repositories = pq.read_table(path, columns=["repo"])["repo"].to_pylist()
        url = f"https://huggingface.co/datasets/{source.repository}/blob/{source.revision}/{source.file.path}"
        audit[source.name] = _inventory(url, repositories, source.expected_records)
    HOLDOUT_FILE.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
