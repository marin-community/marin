# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the SWE-rebench repository holdouts with `python -m` on this module."""

import json
import re
from collections import defaultdict
from functools import cache
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download
from pydantic import BaseModel
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256

from experiments.datakit.decontam.pinned_references import reference_catalog
from experiments.evaluation.benchmarks import swebench_science
from experiments.evaluation.benchmarks.agentic import SWEBENCH_MULTILINGUAL, SWEBENCH_VERIFIED_MINI_SWE
from experiments.evaluation.benchmarks.harbor import HarborDataset
from experiments.evaluation.benchmarks.swebench_pro import SWEBENCH_PRO
from experiments.post_training.task_curation.datasets.swe_rebench_v2.checkout import github_repository
from experiments.post_training.task_curation.pipeline import HarborArchiveSource

HOLDOUT_FILE = Path(__file__).with_name("eval_holdouts.json")
REQUEST_TIMEOUT = 30
REPOSITORY = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)
PR_PACKAGE = re.compile(r"(?P<owner>[\w.-]+)__(?P<repo>[\w.-]+)-\d+", re.ASCII)
PRO_PACKAGE = re.compile(r"instance_(?P<owner>[\w.-]+)__(?P<repo>[\w.-]+)-[0-9a-f]{40}(?:-v(?:nan|[0-9a-f]{40}))?")


class PackageInventory(NamedTuple):
    benchmark: str
    dataset: HarborDataset
    count: int
    pattern: re.Pattern[str]


class EvaluationInventory(BaseModel):
    source: str
    rows: int
    repositories: tuple[str, ...]


# Match the complete package inventories pinned by the agentic evaluation catalog, including the
# parent benchmarks of the SWE-bench Pro HARD and SWE-bench Multilingual 100 subsets.
PACKAGE_INVENTORIES = (
    PackageInventory("swe-bench-verified-harbor", SWEBENCH_VERIFIED_MINI_SWE, 500, PR_PACKAGE),
    PackageInventory("swe-bench-multilingual", SWEBENCH_MULTILINGUAL, 300, PR_PACKAGE),
    PackageInventory("swe-bench-pro", SWEBENCH_PRO, 642, PRO_PACKAGE),
)
SCIENCE_MANIFEST = (
    f"https://huggingface.co/datasets/{swebench_science.DATASET}/resolve/"
    f"{swebench_science.REVISION}/manifests/tasks.jsonl"
)


@cache
def benchmarks_by_repository() -> dict[str, tuple[str, ...]]:
    """Read the frozen evaluation inventory without contacting the upstream benchmarks."""
    benchmarks = defaultdict(list)
    for name, record in json.loads(HOLDOUT_FILE.read_text()).items():
        inventory = EvaluationInventory.model_validate(record)
        for repo in inventory.repositories:
            benchmarks[repo].append(name)
    return {repo: tuple(names) for repo, names in benchmarks.items()}


def _inventory(source: str, repositories: list[str], count: int) -> EvaluationInventory:
    if len(repositories) != count or any(REPOSITORY.fullmatch(repo) is None for repo in repositories):
        raise ValueError(f"Unexpected evaluation repository inventory at {source}")
    return EvaluationInventory(
        source=source, rows=count, repositories=tuple(sorted({repo.lower() for repo in repositories}))
    )


def _package_repositories(inventory: PackageInventory) -> EvaluationInventory:
    source = inventory.dataset.source
    if not isinstance(source, HarborArchiveSource):
        raise ValueError(f"Expected a pinned GitHub archive for {inventory.benchmark}")
    archive = urlsplit(source.url)
    owner, repository, archive_kind, revision = archive.path.strip("/").split("/")
    if archive.netloc != "codeload.github.com" or archive_kind != "tar.gz":
        raise ValueError(f"Expected a GitHub commit archive: {source.url}")
    url = f"https://api.github.com/repos/{owner}/{repository}/contents/{source.root}?ref={revision}"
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
    science = [github_repository(json.loads(line)["repository_url"]) for line in response.text.splitlines()]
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
    HOLDOUT_FILE.write_text(
        json.dumps({name: record.model_dump() for name, record in audit.items()}, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
