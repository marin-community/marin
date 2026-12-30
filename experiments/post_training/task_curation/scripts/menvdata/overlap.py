# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Find MEnvData-SWE rows that duplicate tasks other declared SWE sources already hold.

Runs inside an Iris CPU job on the marin cluster. Reads only the `instance_id` column of each
comparison dataset's parquet files over HTTP range reads, parses `owner__repo-<pr>` identities, and
intersects them with the pinned MEnvData rows. A comparison file that cannot be read makes the run
fail rather than quietly shrinking the duplicate set, and rows without a parseable identity are
counted in the report.
"""

import io
import json
import re
import sys
from collections import Counter

import fsspec
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_url
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.datasets.menvdata_swe import REPO, REVISION

DATA_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/swe-images.jsonl"
OUT_ROOT = "s3://marin-us-east-02a/marin/atlas/menvdata-swe/2026.12.30.1"
COMPARISONS = (
    "princeton-nlp/SWE-bench",
    "SWE-bench/SWE-bench_Verified",
    "SWE-bench/SWE-bench_Lite",
    "SWE-bench/SWE-bench_Multilingual",
    "SWE-bench/SWE-smith",
    "nebius/SWE-rebench",
    "SWE-bench-Live/SWE-bench-Live",
    "SWE-bench-Live/MultiLang",
    "SWE-Gym/SWE-Gym",
)
INSTANCE = re.compile(r"^(?P<owner>[^_].*?)__(?P<name>.+?)-(?P<pr>\d+)$")


def parse(instance_id: str) -> tuple[str, int] | None:
    match = INSTANCE.match(instance_id.strip())
    if not match:
        return None
    return f"{match.group('owner')}/{match.group('name')}".lower(), int(match.group("pr"))


def identity_counts(repo: str, revision: str) -> tuple[Counter, int]:
    """`(repository, pull_number)` identities in one dataset, read column-only over HTTP ranges."""
    files = [
        path
        for path in HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
        if path.endswith(".parquet")
    ]
    identities: Counter = Counter()
    unparseable = 0
    filesystem = fsspec.filesystem("http", block_size=2**20)
    for path in files:
        url = hf_hub_url(repo, path, repo_type="dataset", revision=revision)
        with filesystem.open(url) as handle:
            parquet = pq.ParquetFile(handle)
            if "instance_id" not in parquet.schema_arrow.names:
                continue
            rows = 0
            for batch in parquet.iter_batches(columns=["instance_id"], batch_size=8192):
                for instance in batch.column(0).to_pylist():
                    rows += 1
                    parsed = parse(str(instance))
                    if parsed is None:
                        unparseable += 1
                    else:
                        identities[parsed] += 1
        print("READ", repo, path, rows, flush=True)
    return identities, unparseable


def main() -> None:
    configure_coreweave_s3()
    response = requests.get(DATA_URL, timeout=600)
    response.raise_for_status()
    owned: dict[tuple[str, int], list[str]] = {}
    unpinned = 0
    with io.BytesIO(response.content) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            repo = str(row.get("repo") or "").lower()
            try:
                pull_number = int(row.get("pull_number"))
            except (TypeError, ValueError):
                unpinned += 1
                continue
            owned.setdefault((repo, pull_number), []).append(str(row.get("instance_id")))

    api = HfApi()
    report: dict = {"revision": REVISION, "comparisons": {}, "excluded_instance_ids": {}, "own_duplicates": {}}
    for repo in COMPARISONS:
        revision = api.dataset_info(repo).sha
        identities, unparseable = identity_counts(repo, revision)
        hits = sorted(set(identities) & set(owned))
        excluded = sorted(instance for identity in hits for instance in owned[identity])
        report["comparisons"][repo] = {
            "revision": revision,
            "identities": len(identities),
            "unparseable_ids": unparseable,
            "overlapping_identities": len(hits),
            "excluded_instances": len(excluded),
        }
        report["excluded_instance_ids"][repo] = excluded
        print("COMPARISON", repo, revision, len(identities), "overlap", len(hits), "rows", len(excluded), flush=True)

    duplicates = {f"{repo}#{pull}": sorted(ids) for (repo, pull), ids in owned.items() if len(ids) > 1}
    report["own_duplicates"] = duplicates
    report["unpinned_rows"] = unpinned
    StoragePath(f"{OUT_ROOT}/overlap/overlap.json").write_bytes(json.dumps(report, indent=2, sort_keys=True).encode())
    print("OWN_DUPLICATES", len(duplicates), "UNPINNED_ROWS", unpinned, flush=True)
    for repo in COMPARISONS:
        print("EXCLUDED", repo, json.dumps(report["excluded_instance_ids"][repo]))


if __name__ == "__main__":
    sys.exit(main())
