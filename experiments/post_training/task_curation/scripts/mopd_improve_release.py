# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the Cascade-2 MOPD ruled-row-exclusion candidate release for #12714.

The coordinator's #12714 ruling drops the ill-posed and contaminated reference rows the audit
flagged. This script loads the served retained release, matches the flagged upstream texts to
served task ids, verifies the row hashes, writes the candidate ``tasks.parquet`` (served bytes
minus the excluded rows) and its ``improvement-lineage.json``, uploads the exclusion evidence
under the Atlas improve prefix, and creates the private candidate release repo.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.license_publication import publish_licensed_population

SOURCE_ID = "Nemotron:Nemotron-Cascade-2-RL-data/MOPD"
PARENT_REPO = "open-athena/nemotron-nemotron-cascade-2-rl-data-mopd-d9411399-retained-20261116-b-v1"
CANDIDATE_REPO = "open-athena/nemotron-nemotron-cascade-2-rl-data-mopd-d9411399-improved-20261202-v1"
EVIDENCE_PREFIX = "s3://marin-us-east-02a/marin/rl-data/atlas/improve/cascade2-mopd"

FLAGGED = {
    "unbounded_minimum_arithmetic": "11 - 2n",
    "artifact_prefix": "10,11 |",
    "mangled_expression": "x_{99} 999999",
}
"""The three census-flagged rows (#12714 corrected census: 3/6171 upstream rows, one earlier
pipe-artifact hit was the $\\|k\\|$ notation itself and was removed after re-inspection)."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="/tmp/mopd-improve", help="Local scratch for the release build")
    parser.add_argument("--upload", action="store_true", help="Create the candidate repo and upload evidence")
    args = parser.parse_args()

    api = HfApi()
    parent_revision = api.repo_info(PARENT_REPO, repo_type="dataset").sha

    local_parquet = hf_hub_download(PARENT_REPO, "tasks.parquet", repo_type="dataset", revision=parent_revision)
    frame = pd.read_parquet(local_parquet)
    served = len(frame)

    excluded = []
    for reason, needle in FLAGGED.items():
        hits = frame.index[frame["task_spec"].str.contains(needle, regex=False)].tolist()
        if len(hits) != 1:
            raise SystemExit(f"flag {reason} matched {len(hits)} rows, expected exactly 1")
        position = hits[0]
        excluded.append(
            {
                "reason": reason,
                "task_id": frame.at[position, "id"],
                "task_sha256": frame.at[position, "task_sha256"],
                "evidence": needle,
            }
        )
    excluded_ids = {entry["task_id"] for entry in excluded}
    candidate = frame[~frame["id"].isin(excluded_ids)].reset_index(drop=True)

    # Verify every candidate row's content hash still matches its recorded digest.
    for _, row in candidate.iterrows():
        digest = hashlib.sha256(row["task_spec"].encode()).hexdigest()
        if digest != row["task_sha256"]:
            raise SystemExit(f"row {row['id']} differs from its recorded content hash")

    root = os.path.join(args.output_root, "release")
    os.makedirs(root, exist_ok=True)
    candidate_path = os.path.join(root, "tasks.parquet")
    candidate.to_parquet(candidate_path)

    counts = {"served": served, "ruled_dropped": len(excluded), "candidate": len(candidate)}
    lineage = {
        "parent": {"repo": PARENT_REPO, "revision": parent_revision},
        "ruling": (
            "Coordinator #12714 drop-filter ruling (2026-12-02): the audit's ill-posed and "
            "contaminated reference rows are excluded; every surviving row keeps its served bytes."
        ),
        "receipts": [],
        "counts": counts,
        "excluded": excluded,
    }
    lineage_path = os.path.join(root, "improvement-lineage.json")
    with open(lineage_path, "w") as stream:
        json.dump(lineage, stream, indent=1)
    print(json.dumps({"counts": counts, "excluded": [e["task_id"][:80] for e in excluded]}, indent=1))

    if not args.upload:
        print(f"built {candidate_path} and {lineage_path}; pass --upload to publish")
        return

    evidence = {"census": None, "exclusions": excluded, "counts": counts}

    configure_coreweave_s3()
    census_uri = f"{EVIDENCE_PREFIX}/exclusion-census-v1/exclusions.json"
    StoragePath(census_uri).mkdirs(exist_ok=True)
    StoragePath(census_uri).write_text(json.dumps(evidence, indent=1))
    recorded = hashlib.sha256(StoragePath(census_uri).read_bytes()).hexdigest()
    lineage["receipts"] = [{"uri": census_uri, "sha256": recorded}]
    with open(lineage_path, "w") as stream:
        json.dump(lineage, stream, indent=1)

    published = publish_licensed_population(
        SOURCE_ID,
        CANDIDATE_REPO,
        Path(root),
        ("tasks.parquet", "improvement-lineage.json"),
        body="# Cascade-2 MOPD\n\n" + lineage["ruling"] + "\n",
        pretty_name="Cascade-2 MOPD ruled-row-exclusion candidate",
        use="train",
    )
    print("candidate revision:", published.revision)


if __name__ == "__main__":
    main()
