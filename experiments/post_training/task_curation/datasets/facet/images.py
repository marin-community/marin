# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FACET's pinned upstream and preserved-image index bindings.

The SIF-to-OCI preservation build lives with the unmerged ``shellbox.sif`` tooling; this
module keeps the pin and the pure index validation the FACET converter reads.
"""

import hashlib
import json

from rigging.filesystem.storage_path import StoragePath

DATASET = "FWeindel/validated-tasks"
TASK_REVISION = "317659ac88c8b706d318020c5fc3813a931fb6ec"
IMAGE_REVISION = "815988416b9a982932b5531eee9853d4c0e3b55a"
EXPECTED_IMAGES = 747
EXPECTED_TASKS = {"facet_v2": 780, "facet_v3": 728}


def pinned_json(uri: str, sha256: str) -> dict:
    raw = StoragePath(uri).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"Pinned FACET manifest changed: {uri}")
    return json.loads(raw)


def image_files(index: dict) -> dict[str, dict]:
    """Return image bindings only after both independent task maps are accounted for."""
    if (index["repo"], index["revision"]) != (DATASET, IMAGE_REVISION):
        raise ValueError("FACET image index has a different upstream pin")
    if {folder: len(rows) for folder, rows in index["tasks"].items()} != EXPECTED_TASKS:
        raise ValueError("FACET image index does not cover both kept populations")
    files = {item["bundle_id"]: {**item, "path": path} for path, item in index["files"].items()}
    if len(files) != len(index["files"]) or len(files) != EXPECTED_IMAGES:
        raise ValueError("FACET image file bindings are repeated or incomplete")
    requested = {
        env["bundle"] for rows in index["tasks"].values() for row in rows.values() for env in row["environments"]
    }
    if requested != files.keys() or requested != index["bundles"].keys():
        raise ValueError("FACET task and image bundle maps differ")
    for bundle, item in files.items():
        source = index["bundles"][bundle]
        if item["path"] != source["prefix"] + "/" + item["filename"]:
            raise ValueError("FACET SIF directory/file binding differs")
        if source["files"][item["filename"]] != {"bytes": item["bytes"], "sha256": item["sha256"]}:
            raise ValueError("FACET SIF checksum binding differs")
    return files
