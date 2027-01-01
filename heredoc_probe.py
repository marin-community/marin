# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Show the heredoc shape of the ProgramGym Dockerfiles the Harbor parser cannot terminate."""

import io
import json
import sys
import tarfile

sys.path.insert(0, ".")

import fsspec

from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store

BASE = "s3://marin-us-east-02a/marin/scratch/atlas-manager/repair-programgym-155"
STORAGE = f"{BASE}/storage4"
REVISION = "f5316a06083461745124f8e12b290b4733356402"
MANIFEST = f"{STORAGE}/raw/programgym-programgym-1648/{REVISION}/manifest-868b8e7a7aab.json"


def main() -> None:
    fs, path = fsspec.core.url_to_fs(MANIFEST, skip_instance_cache=True)
    with fs.open(path, "rb") as handle:
        manifest = json.load(handle)
    entries = sorted(manifest["files"], key=lambda entry: entry["relpath"])
    store = open_object_store(STORAGE)
    shown = 0
    scanned = 0
    for entry in entries:
        archive = store.read_bytes_verified(entry["s3_uri"], expected_sha256=entry["sha256"])
        scanned += 1
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            member = tar.extractfile("environment/Dockerfile")
            if member is None:
                continue
            text = member.read().decode("utf-8", errors="replace")
        if "<<" not in text:
            if scanned > 200:
                break
            continue
        lines = text.splitlines()
        for index, line in enumerate(lines):
            if "<<" in line:
                print(f"=== {entry['relpath']} line {index}", flush=True)
                for following in lines[index : index + 10]:
                    print(f"LINE {following!r}", flush=True)
                shown += 1
                break
        if shown >= 3:
            break
    print(f"SCANNED {scanned} SHOWN {shown}", flush=True)


if __name__ == "__main__":
    main()
