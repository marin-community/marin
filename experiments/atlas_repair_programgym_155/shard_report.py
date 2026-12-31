# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report a ProgramGym shard's converted row size and the published fixture blobs."""

import json

import fsspec

BASE = "s3://marin-us-east-02a/marin/scratch/atlas-manager/repair-programgym-155"
RUN = "run12-shard"
STORAGE = "storage-shard"


def read(uri: str) -> bytes:
    fs, path = fsspec.core.url_to_fs(uri, skip_instance_cache=True)
    with fs.open(path, "rb") as handle:
        return handle.read()


status = json.loads(read(f"{BASE}/{RUN}/status.json"))
receipts = (status.get("done") or {}).get("receipts") or {}
for stage, receipt in sorted(receipts.items()):
    print(f"STAGE {stage} {receipt.get('disposition')}", flush=True)
converted = (receipts.get("convert") or {}).get("output_ref", {}).get("converted_uri")
if converted:
    fs, path = fsspec.core.url_to_fs(converted, skip_instance_cache=True)
    print(f"CONVERTED_URI {converted}", flush=True)
    print(f"CONVERTED_BYTES {fs.info(path)['size']}", flush=True)

fs, path = fsspec.core.url_to_fs(f"{BASE}/{STORAGE}/resources", skip_instance_cache=True)
blobs = fs.find(path) if fs.exists(path) else []
sizes = [fs.info(blob)["size"] for blob in blobs]
print(f"BLOBS {len(blobs)} BYTES {sum(sizes)}", flush=True)
for blob, size in list(zip(blobs, sizes))[:10]:
    print(f"BLOB {blob} {size}", flush=True)
