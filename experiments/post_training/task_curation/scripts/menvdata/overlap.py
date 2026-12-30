# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Find MEnvData-SWE rows that duplicate tasks already declared by other SWE sources.

Runs inside an Iris CPU job on the marin cluster. Reads only the `instance_id` column of each
comparison dataset's parquet files over HTTP range reads, parses `owner__repo-<pr>` identities, and
intersects them with the pinned MEnvData rows. Writes the excluded instance ids and the pinned
revisions it compared against.
"""

import io
import json
import re
from collections import Counter

import fsspec
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_url

MEnvDATA_REPO = "ernie-research/MEnvData-SWE"
MEnvDATA_REVISION = "edfaa7bf15ada849c3bd63f55a5e3ab9e85359c2"
MEnvDATA_URL = f"https://huggingface.co/datasets/{MEnvDATA_REPO}/resolve/{MEnvDATA_REVISION}/swe-images.jsonl"
OUT_ROOT = "s3://marin-us-east-02a/marin/atlas/menvdata-swe/2026.12.30.1/overlap"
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


def identity_columns(repo: str, revision: str) -> Counter:
    """(repo, pull_number) identities in one dataset, read column-only over HTTP range requests."""
    api = HfApi()
    files = [
        path for path in api.list_repo_files(repo, repo_type="dataset", revision=revision) if path.endswith(".parquet")
    ]
    identities: Counter = Counter()
    filesystem = fsspec.filesystem("http", block_size=2**20)
    for path in files:
        url = hf_hub_url(repo, path, repo_type="dataset", revision=revision)
        try:
            with filesystem.open(url) as handle:
                parquet = pq.ParquetFile(handle)
                if "instance_id" not in parquet.schema_arrow.names:
                    continue
                for batch in parquet.iter_batches(columns=["instance_id"], batch_size=8192):
                    for instance in batch.column(0).to_pylist():
                        parsed = parse(str(instance))
                        if parsed is not None:
                            identities[parsed] += 1
                print("READ", repo, path, parquet.metadata.num_rows, flush=True)
        except Exception as error:
            print("SKIP", repo, path, repr(error), flush=True)
    return identities


def main() -> None:
    from rigging.filesystem.s3_compat import configure_coreweave_s3
    from rigging.filesystem.storage_path import StoragePath

    configure_coreweave_s3()
    response = requests.get(MEnvDATA_URL, timeout=600)
    response.raise_for_status()
    rows: list[dict] = []
    with io.BytesIO(response.content) as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    owned: dict[tuple[str, int], list[str]] = {}
    for row in rows:
        repo = str(row.get("repo") or "").lower()
        try:
            pr = int(row.get("pull_number"))
        except (TypeError, ValueError):
            continue
        owned.setdefault((repo, pr), []).append(str(row.get("instance_id")))

    api = HfApi()
    report: dict = {"revision": MEnvDATA_REVISION, "comparisons": {}, "excluded_instance_ids": {}, "own_duplicates": {}}
    for repo in COMPARISONS:
        try:
            revision = api.dataset_info(repo).sha
            identities = identity_columns(repo, revision)
        except Exception as error:
            report["comparisons"][repo] = {"error": repr(error)}
            print("FAILED", repo, repr(error), flush=True)
            continue
        hits = sorted(set(identities) & set(owned))
        excluded = sorted(instance for identity in hits for instance in owned[identity])
        report["comparisons"][repo] = {
            "revision": revision,
            "identities": len(identities),
            "overlapping_identities": len(hits),
            "excluded_instances": len(excluded),
        }
        report["excluded_instance_ids"][repo] = excluded
        print("COMPARISON", repo, revision, len(identities), "overlap", len(hits), "rows", len(excluded), flush=True)

    duplicates = {f"{repo}#{pr}": sorted(instances) for (repo, pr), instances in owned.items() if len(instances) > 1}
    report["own_duplicates"] = duplicates
    StoragePath(f"{OUT_ROOT}/overlap.json").write_bytes(json.dumps(report, indent=2, sort_keys=True).encode())
    print("OWN_DUPLICATES", len(duplicates), flush=True)
    print(
        "ALL_EXCLUDED",
        sorted({instance for ids in report["excluded_instance_ids"].values() for instance in ids}),
        flush=True,
    )


if __name__ == "__main__":
    main()
