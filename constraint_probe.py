# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Show how the sampled ProgramGym packages create /etc/pip-constraint.txt and pin their packages."""

import io
import json
import os
import sys
import tarfile

sys.path.insert(0, ".")

import fsspec

from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store

BASE = "s3://marin-us-east-02a/marin/scratch/atlas-manager/repair-programgym-155"
STORAGE = f"{BASE}/storage4"
REVISION = "f5316a06083461745124f8e12b290b4733356402"
MANIFEST = f"{STORAGE}/raw/programgym-programgym-1648/{REVISION}/manifest-868b8e7a7aab.json"
INDICES = [int(value) for value in os.environ.get("INDICES", "40,125,196").split(",")]
NEEDLES = ("pip-constraint", "ca-certificates", "dpkg", "constraint")


def main() -> None:
    fs, path = fsspec.core.url_to_fs(MANIFEST, skip_instance_cache=True)
    with fs.open(path, "rb") as handle:
        manifest = json.load(handle)
    entries = sorted(manifest["files"], key=lambda entry: entry["relpath"])
    store = open_object_store(STORAGE)
    for index in INDICES:
        entry = entries[index]
        archive = store.read_bytes_verified(entry["s3_uri"], expected_sha256=entry["sha256"])
        print(f"=== ID {index} {entry['relpath']}", flush=True)
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            for name in tar.getnames():
                if not name.endswith((".sh", "Dockerfile", ".toml")):
                    continue
                member = tar.extractfile(name)
                if member is None:
                    continue
                text = member.read().decode("utf-8", errors="replace")
                if name == "tests/Dockerfile":
                    for number, line in enumerate(text.splitlines(), start=1):
                        print(f"{name}:{number}: {line[:240]}", flush=True)
                else:
                    for line in text.splitlines():
                        if any(needle in line for needle in NEEDLES):
                            print(f"{name}: {line[:300]}", flush=True)


if __name__ == "__main__":
    main()
