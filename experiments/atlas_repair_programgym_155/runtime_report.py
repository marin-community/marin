# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the ProgramGym shard's run status and its Stage 6 runtime report in region."""

import json

import fsspec

BASE = "s3://marin-us-east-02a/marin/scratch/atlas-manager/repair-programgym-155"
RUN = "run11-shard"
STORAGE = "storage-shard"


def read(uri: str) -> bytes:
    fs, path = fsspec.core.url_to_fs(uri, skip_instance_cache=True)
    with fs.open(path, "rb") as handle:
        return handle.read()


status = json.loads(read(f"{BASE}/{RUN}/status.json"))
print("STATUS", json.dumps(status, indent=1, sort_keys=True, default=str)[:5000], flush=True)

fs, path = fsspec.core.url_to_fs(f"{BASE}/{STORAGE}/runtime", skip_instance_cache=True)
entries = sorted(str(entry) for entry in fs.find(path))
print("RUNTIME_FILES", entries, flush=True)
for entry in entries:
    if entry.endswith(".json"):
        report = json.loads(read(f"s3://{entry}"))
        print("REPORT", entry, json.dumps(report, indent=1, default=str)[:6000], flush=True)
