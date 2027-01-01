# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report what the pinned ProgramGym release contains and whether one blob can be fetched in region."""

import os
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

REPO = "ProgramGym/programgym-1648"
REVISION = "f5316a06083461745124f8e12b290b4733356402"

api = HfApi()
entries = [
    entry
    for entry in api.list_repo_tree(REPO, repo_type="dataset", revision=REVISION, recursive=True)
    if getattr(entry, "size", None) is not None
]
total = sum(entry.size or 0 for entry in entries)
print(f"FILES {len(entries)} BYTES {total}", flush=True)

groups: dict[str, list[int]] = {}
for entry in entries:
    parts = entry.path.split("/")
    key = "/".join(parts[1:3]) if len(parts) > 2 else "/".join(parts[1:])
    group = groups.setdefault(key, [0, 0])
    group[0] += 1
    group[1] += entry.size or 0
for name, (count, size) in sorted(groups.items(), key=lambda item: -item[1][1])[:15]:
    print(f"GROUP {name} files={count} bytes={size}", flush=True)

for entry in sorted(entries, key=lambda item: -(item.size or 0))[:10]:
    print(f"BIG {entry.path} bytes={entry.size}", flush=True)

probe = next(entry for entry in sorted(entries, key=lambda item: -(item.size or 0)) if 1_000_000 < (entry.size or 0) < 50_000_000)
started = time.time()
path = hf_hub_download(REPO, probe.path, repo_type="dataset", revision=REVISION, local_dir="/tmp/tree-probe")
print(f"FETCHED {probe.path} bytes={probe.size} in {round(time.time() - started)}s -> {path}", flush=True)
