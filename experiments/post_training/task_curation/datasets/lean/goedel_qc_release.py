# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the QC-repaired Goedel-Prover-V3 cohort and verify it against its published pin.

The release at ``open-athena/goedel-prover-v3-train-iter12-qc-repair-20261215-v1`` is the
dedup cohort with the repairs and exclusions in ``goedel_qc_repair`` applied. Rebuilding it
from those inputs must reproduce the published bytes, so a registry or contract drift fails
here instead of silently publishing a different release.

The contracts the repair was validated against live at ``CONTRACTS_URI``; the source cohort is
the published dedup release. Both are inputs to the rebuild, not outputs.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.datasets.lean.goedel_qc_repair import (
    GOEDEL_QC_RELEASE_ROWS,
    GOEDEL_QC_RELEASE_SHA256,
    ActionKind,
    repair_release_rows,
)

SOURCE_REPO = "open-athena/goedel-prover-v3-train-iter12-dedup-20261207-v1"
SOURCE_REVISION = "141193515e14c82faed88f3d30583ded85869209"
CONTRACTS_URI = (
    "s3://marin-us-east-02a/marin/users/benfeuer/qc-goedel-launch27-20261215-v1/qualify-v1/repaired-contracts.json"
)
RECEIPT_NAME = "rebuilt-actions.json"
"""Per-task repair and exclusion receipt written beside the rebuilt cohort."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rebuild_release(destination: Path, contracts_uri: str = CONTRACTS_URI) -> dict:
    """Write the rebuilt cohort and its receipt, refusing to write a release that does not match the pin."""
    configure_coreweave_s3()
    source = Path(
        hf_hub_download(repo_id=SOURCE_REPO, repo_type="dataset", filename="tasks.parquet", revision=SOURCE_REVISION)
    )
    table = pq.read_table(source)
    rebuilt, actions = repair_release_rows(table.to_pylist(), json.loads(StoragePath(contracts_uri).read_text()))
    if len(rebuilt) != GOEDEL_QC_RELEASE_ROWS:
        raise ValueError(f"The rebuilt cohort has {len(rebuilt)} rows, expected {GOEDEL_QC_RELEASE_ROWS}")
    pq.write_table(pa.Table.from_pylist(rebuilt, schema=table.schema), destination)
    digest = file_sha256(destination)
    if digest != GOEDEL_QC_RELEASE_SHA256:
        raise ValueError(
            f"The rebuilt cohort does not reproduce the published release: {digest} != {GOEDEL_QC_RELEASE_SHA256}"
        )
    receipt = {
        "source": f"{SOURCE_REPO}@{SOURCE_REVISION}",
        "actions": {
            task_id: action.receipt()
            for task_id, action in sorted(actions.items())
            if action.kind is not ActionKind.UNCHANGED
        },
    }
    (destination.parent / RECEIPT_NAME).write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Output path for the rebuilt tasks.parquet")
    parser.add_argument("--contracts", default=CONTRACTS_URI, help="URI of the validated repaired contracts")
    args = parser.parse_args()
    rebuild_release(args.destination, args.contracts)


if __name__ == "__main__":
    main()
